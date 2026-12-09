"""Dual-module MATD3 hybrid on the existing 15-USV environment.

The paper's speed/yaw-rate commands are represented here by normalized thrust and
torque, which are the controls accepted by usv_env.USVEnv. A saved baseline
controller can anchor the policy while MG and CA learn residual corrections.
The existing collision shield remains in the simulator; its interventions are
reported separately.
"""
from __future__ import annotations

import random
import time
from collections import deque

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from usv_env import (ACT_DIM, BASE_OBS_DIM, ENV_VERSION,
                     HAZARD_DISTANCE_SCALE_M, HAZARD_FEATURES,
                     HAZARD_RADIUS_SCALE_M, N_NEAREST_HAZARDS,
                     N_USV, OBS_DIM, SAFETY_MARGIN_M,
                     USV_RADIUS_M,
                     USVEnv)

MG_DIM = BASE_OBS_DIM
CA_DIM = 6 + N_NEAREST_HAZARDS * HAZARD_FEATURES
HIDDEN = 64
GAMMA = 0.95
TAU = 0.005
POLICY_NOISE = 0.2
NOISE_CLIP = 0.5
POLICY_DELAY = 2
CHECKPOINT_VERSION = 4
RESIDUAL_SCALE = 0.05
ANCHOR_LOSS_WEIGHT = 0.03


def split_observation(obs):
    """MG sees own/goal/sea state; CA sees motion, goal bearing and hazards."""
    # The environment's detour bearing is an existing navigation state. It is
    # essential in this 20-obstacle setting and remains visible to both tasks.
    mg = np.asarray(obs[..., :BASE_OBS_DIM], dtype=np.float32)
    ca = np.concatenate((obs[..., [4, 5, 8, 9, 10, 1]],
                         obs[..., BASE_OBS_DIM:]), axis=-1).astype(np.float32)
    return mg, ca


def risk_weight(obs):
    """Smooth action-blending coefficient from the nearest surface clearance."""
    hazards = np.asarray(obs[..., BASE_OBS_DIM:]).reshape(
        *obs.shape[:-1], N_NEAREST_HAZARDS, HAZARD_FEATURES)
    center_distance = np.linalg.norm(hazards[..., :2] * HAZARD_DISTANCE_SCALE_M, axis=-1)
    # The radius feature includes the 2 m safety margin. Subtract that margin
    # to recover the physical hull-to-object surface clearance.
    clearance = center_distance - hazards[..., 4] * HAZARD_RADIUS_SCALE_M + SAFETY_MARGIN_M
    nearest = np.min(clearance, axis=-1)
    # Start avoiding before the 2 m shield boundary; 3 m is too late for the
    # existing 1 s control cycle and 3 m/s speed cap.
    rho = np.clip((12.0 - nearest) / (12.0 - 2.0), 0.0, 1.0)
    alpha = 1.0 / (1.0 + np.exp(-8.0 * (rho - 0.5)))
    return alpha.astype(np.float32)[..., None]


def module_rewards(env, before, action, old_arrived, energy_before, shield_before):
    """PFM-inspired goal/repulsion rewards plus adaptive energy consumption."""
    distance = np.linalg.norm(env.goals - env.pos, axis=1)
    active = ~old_arrived
    progress = (before - distance) / 10.0
    # The literal exp(-distance in metres) is nearly zero on 50-120 m routes.
    # Scale by 25 m to keep the paper's attraction shape useful here.
    attraction = 0.55 * np.exp(-distance / 25.0)
    arrived = (env.arrived & active).astype(np.float32)
    current, wind, wave_force, _ = env._sea_disturbance()
    heading = np.stack((np.cos(env.heading), np.sin(env.heading)), axis=1)
    current_head = np.maximum(0.0, -np.sum(current * heading, axis=1))
    wind_head = np.maximum(0.0, -np.sum(wind * heading, axis=1))
    resistance = 1.0 + current_head / 2.0 + wind_head / 20.0 + np.abs(wave_force) / 20.0
    # Paper AECR: actual normalized control effort / environment-dependent baseline.
    actual = action[:, 0] ** 2 + 0.4 * action[:, 1] ** 2
    energy_reward = 1.0 - actual / np.maximum(0.5 * resistance, 1e-6)
    energy_delta_j = env.energy_j - energy_before
    mg = progress + attraction + 10.0 * arrived - 0.02 + 0.08 * energy_reward
    mg -= 0.00005 * energy_delta_j

    static_clear = np.linalg.norm(env.pos[:, None] - env.static_centers, axis=2)
    static_clear -= env.static_radii + USV_RADIUS_M
    dynamic_clear = np.linalg.norm(env.pos[:, None] - env.dynamic_pos, axis=2)
    dynamic_clear -= env.dynamic_radii + USV_RADIUS_M
    pair_clear = np.linalg.norm(env.pos[:, None] - env.pos[None, :], axis=2) - 2 * USV_RADIUS_M
    np.fill_diagonal(pair_clear, np.inf)
    # Bounded reciprocal potential avoids a singular gradient at contact.
    obstacle_clear = np.minimum(static_clear.min(axis=1), dynamic_clear.min(axis=1))
    def repulsion(clearance):
        d = np.maximum(clearance, 0.1)
        return np.where(clearance < 8.0, -0.45 * (1.0 / d - 1.0 / 8.0) ** 2, 0.0)
    ca = repulsion(obstacle_clear) + repulsion(pair_clear.min(axis=1))
    ca -= 0.8 * (env.shield_interventions - shield_before)
    ca -= 10.0 * (obstacle_clear < 0.0)
    ca -= 10.0 * (pair_clear.min(axis=1) < 0.0)
    ca += 0.05 * progress + 0.2 * arrived
    mg[~active] = 0.0
    ca[~active] = 0.0
    return mg.astype(np.float32), ca.astype(np.float32)


class FeatureNet(nn.Module):
    def __init__(self, input_dim, output_dim, injected=False):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(input_dim, HIDDEN)] +
                                    [nn.Linear(HIDDEN, HIDDEN) for _ in range(4)])
        self.injections = nn.ModuleList([nn.Linear(HIDDEN, HIDDEN, bias=False)
                                         for _ in range(5)]) if injected else None
        self.output = nn.Linear(HIDDEN, output_dim)

    def forward(self, x, direction=None):
        for layer_idx, layer in enumerate(self.layers):
            x = layer(x)
            if self.injections is not None:
                x = x + self.injections[layer_idx](direction.detach())
            x = F.relu(x)
        return self.output(x), x


class Actor(nn.Module):
    def __init__(self, input_dim, injected=False):
        super().__init__()
        self.net = FeatureNet(input_dim, ACT_DIM, injected)
        nn.init.zeros_(self.net.output.weight)
        nn.init.zeros_(self.net.output.bias)

    def forward(self, obs, direction=None):
        action, feature = self.net(obs, direction)
        return torch.tanh(action), feature


class TwinCritic(nn.Module):
    def __init__(self, input_dim, injected=False):
        super().__init__()
        self.q1 = FeatureNet(input_dim, 1, injected)
        self.q2 = FeatureNet(input_dim, 1, injected)

    def forward(self, state, action, direction=None):
        # Shared centralized critic: each USV sees its state/action and the
        # mean joint context. This keeps coordination without 15 Q networks.
        local = torch.cat((state, action), dim=-1)
        context = local.mean(dim=1, keepdim=True).expand_as(local)
        x = torch.cat((local, context), dim=-1)
        q1, feature = self.q1(x, direction)
        q2, _ = self.q2(x, direction)
        return q1, q2, feature


class OUExploration:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros((2, N_USV, ACT_DIM), dtype=np.float32)

    def reset(self):
        self.state.fill(0.0)

    def apply(self, actions, epsilon):
        self.state += 0.15 * (-self.state) + 0.2 * self.rng.standard_normal(self.state.shape)
        mask = self.rng.random(self.state.shape[:2]) < epsilon
        return np.clip(actions + self.state * mask[..., None], -1.0, 1.0)


class Replay:
    def __init__(self, capacity, batch_size):
        self.data = deque(maxlen=capacity)
        self.batch_size = batch_size

    def add(self, *row):
        self.data.append(tuple(np.array(item, copy=True) for item in row))

    def sample(self):
        fields = zip(*random.sample(self.data, self.batch_size))
        return [torch.as_tensor(np.stack(field), dtype=torch.float32) for field in fields]

    def __len__(self):
        return len(self.data)


class DMLMATD3:
    def __init__(self, learning_rate=2e-4):
        self.residual_scale = RESIDUAL_SCALE
        self.mg_actor = Actor(MG_DIM)
        self.ca_actor = Actor(CA_DIM, injected=True)
        self.mg_critic = TwinCritic(2 * (MG_DIM + ACT_DIM))
        self.ca_critic = TwinCritic(2 * (CA_DIM + ACT_DIM), injected=True)
        self.mg_actor_target = Actor(MG_DIM)
        self.ca_actor_target = Actor(CA_DIM, injected=True)
        self.mg_critic_target = TwinCritic(2 * (MG_DIM + ACT_DIM))
        self.ca_critic_target = TwinCritic(2 * (CA_DIM + ACT_DIM), injected=True)
        for source, target in self.network_pairs():
            target.load_state_dict(source.state_dict())
        self.actor_optimizers = [torch.optim.Adam(self.mg_actor.parameters(), lr=learning_rate),
                                 torch.optim.Adam(self.ca_actor.parameters(), lr=learning_rate)]
        self.critic_optimizers = [torch.optim.Adam(self.mg_critic.parameters(), lr=learning_rate),
                                  torch.optim.Adam(self.ca_critic.parameters(), lr=learning_rate)]
        self.updates = 0
        self.teacher_actors = None
        self.teacher_mode = "analytic"

    def set_teacher(self, checkpoint):
        from matd3.train import Actor as BaselineActor
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state.get("env_version") != ENV_VERSION or len(state.get("actors", [])) != N_USV:
            raise ValueError(f"Baseline checkpoint is incompatible: {checkpoint}")
        self.teacher_actors = [BaselineActor().eval() for _ in range(N_USV)]
        for actor, weights in zip(self.teacher_actors, state["actors"]):
            actor.load_state_dict(weights)
        self.teacher_mode = "checkpoint"

    def disable_teacher(self):
        self.teacher_actors = None
        self.teacher_mode = "none"

    @torch.no_grad()
    def _teacher_action(self, obs):
        if self.teacher_mode == "none":
            return None
        if self.teacher_mode == "analytic":
            from matd3.train import guidance_action
            return guidance_action(obs)
        return torch.stack([actor(obs[:, i]) for i, actor in enumerate(self.teacher_actors)], dim=1)

    def network_pairs(self):
        return ((self.mg_actor, self.mg_actor_target),
                (self.ca_actor, self.ca_actor_target),
                (self.mg_critic, self.mg_critic_target),
                (self.ca_critic, self.ca_critic_target))

    @staticmethod
    def _blend(mg_action, ca_action, alpha):
        return (1.0 - alpha) * mg_action + alpha * ca_action

    def _proposals(self, mg, ca, base=None, targets=False):
        mg_actor = self.mg_actor_target if targets else self.mg_actor
        ca_actor = self.ca_actor_target if targets else self.ca_actor
        mg_action, direction = mg_actor(mg)
        ca_action, _ = ca_actor(ca, direction)
        if base is not None:
            mg_action = (base + self.residual_scale * mg_action).clamp(-1.0, 1.0)
            ca_action = (base + self.residual_scale * ca_action).clamp(-1.0, 1.0)
        return mg_action, ca_action

    @torch.no_grad()
    def act(self, obs, exploration=None, epsilon=0.0):
        mg, ca = split_observation(obs)
        tensor_obs = torch.from_numpy(np.asarray(obs, dtype=np.float32))[None]
        base = self._teacher_action(tensor_obs)
        mg_actions, ca_actions = self._proposals(torch.from_numpy(mg)[None],
                                                 torch.from_numpy(ca)[None], base)
        proposals = np.stack((mg_actions[0].numpy(), ca_actions[0].numpy()))
        if exploration is not None:
            if base is not None:
                proposals = proposals + 0.25 * (exploration.apply(proposals, epsilon) - proposals)
            else:
                proposals = exploration.apply(proposals, epsilon)
        alpha = risk_weight(obs)
        executed = self._blend(proposals[0], proposals[1], alpha).astype(np.float32)
        return executed, alpha

    @staticmethod
    def _soft_update(source, target):
        for parameter, target_parameter in zip(source.parameters(), target.parameters()):
            target_parameter.data.lerp_(parameter.data, TAU)

    def update(self, replay):
        obs, action, reward_mg, reward_ca, next_obs, done, arrived = replay.sample()
        mg, ca = split_observation(obs.numpy())
        next_mg, next_ca = split_observation(next_obs.numpy())
        mg, ca = torch.from_numpy(mg), torch.from_numpy(ca)
        next_mg, next_ca = torch.from_numpy(next_mg), torch.from_numpy(next_ca)
        alpha = torch.from_numpy(risk_weight(obs.numpy()))
        next_alpha = torch.from_numpy(risk_weight(next_obs.numpy()))
        with torch.no_grad():
            base = self._teacher_action(obs)
            next_base = self._teacher_action(next_obs)
            next_mg_actions, next_ca_actions = self._proposals(next_mg, next_ca, next_base, targets=True)
            next_action = self._blend(next_mg_actions, next_ca_actions, next_alpha)
            smoothing = (torch.randn_like(next_action) * POLICY_NOISE).clamp(-NOISE_CLIP, NOISE_CLIP)
            next_action = (next_action + smoothing).clamp(-1.0, 1.0)
        with torch.no_grad():
            target_mg_q1, target_mg_q2, target_direction = self.mg_critic_target(
                next_mg, next_action)
            target_ca_q1, target_ca_q2, _ = self.ca_critic_target(
                next_ca, next_action, target_direction)
            alive = (1.0 - done[:, None, :]) * (1.0 - arrived[..., None])
            mg_target = reward_mg[..., None] + GAMMA * alive * torch.minimum(target_mg_q1, target_mg_q2)
            ca_target = reward_ca[..., None] + GAMMA * alive * torch.minimum(target_ca_q1, target_ca_q2)
        mg_q1, mg_q2, direction = self.mg_critic(mg, action)
        ca_q1, ca_q2, _ = self.ca_critic(ca, action, direction)
        for optimizer, q1, q2, target in (
            (self.critic_optimizers[0], mg_q1, mg_q2, mg_target),
            (self.critic_optimizers[1], ca_q1, ca_q2, ca_target),
        ):
            optimizer.zero_grad()
            (F.mse_loss(q1, target) + F.mse_loss(q2, target)).backward()
            optimizer.step()
        self.updates += 1
        if self.updates % POLICY_DELAY:
            return
        self.mg_critic.requires_grad_(False)
        self.ca_critic.requires_grad_(False)
        with torch.no_grad():
            _, fixed_ca = self._proposals(mg, ca, base)
        mg_residual, _ = self.mg_actor(mg)
        mg_action = mg_residual
        if base is not None:
            mg_action = (base + self.residual_scale * mg_action).clamp(-1.0, 1.0)
        candidate = self._blend(mg_action, fixed_ca, alpha)
        mg_loss = -self.mg_critic(mg, candidate)[0].mean()
        if base is not None:
            mg_loss = mg_loss + ANCHOR_LOSS_WEIGHT * mg_residual.square().mean()
        self.actor_optimizers[0].zero_grad()
        mg_loss.backward()
        self.actor_optimizers[0].step()
        with torch.no_grad():
            fixed_mg, mg_direction = self.mg_actor(mg)
            if base is not None:
                fixed_mg = (base + self.residual_scale * fixed_mg).clamp(-1.0, 1.0)
            critic_direction = self.mg_critic(mg, action)[2]
        ca_residual, _ = self.ca_actor(ca, mg_direction)
        ca_action = ca_residual
        if base is not None:
            ca_action = (base + self.residual_scale * ca_action).clamp(-1.0, 1.0)
        candidate = self._blend(fixed_mg, ca_action, alpha)
        ca_loss = -self.ca_critic(ca, candidate, critic_direction)[0].mean()
        if base is not None:
            ca_loss = ca_loss + ANCHOR_LOSS_WEIGHT * ca_residual.square().mean()
        self.actor_optimizers[1].zero_grad()
        ca_loss.backward()
        self.actor_optimizers[1].step()
        self.mg_critic.requires_grad_(True)
        self.ca_critic.requires_grad_(True)
        for source, target in self.network_pairs():
            self._soft_update(source, target)

    def save(self, path, sea_state):
        torch.save({"version": CHECKPOINT_VERSION, "env_version": ENV_VERSION,
                    "n_usv": N_USV, "obs_dim": OBS_DIM, "sea_state": sea_state,
                    "mg_actor": self.mg_actor.state_dict(),
                    "ca_actor": self.ca_actor.state_dict(),
                    "residual_scale": self.residual_scale,
                    "teacher_mode": self.teacher_mode,
                    "teacher_actors": ([net.state_dict() for net in self.teacher_actors]
                                       if self.teacher_actors is not None else None)}, path)

    def load(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        if (state["version"] != CHECKPOINT_VERSION or state["env_version"] != ENV_VERSION
                or state["n_usv"] != N_USV or state["obs_dim"] != OBS_DIM):
            raise ValueError("Checkpoint is incompatible with this environment")
        for net, name in ((self.mg_actor, "mg_actor"), (self.ca_actor, "ca_actor")):
            net.load_state_dict(state[name])
            net.eval()
        self.residual_scale = state.get("residual_scale", 0.15)
        self.teacher_mode = state["teacher_mode"]
        if self.teacher_mode == "checkpoint":
            from matd3.train import Actor as BaselineActor
            self.teacher_actors = [BaselineActor().eval() for _ in range(N_USV)]
            for actor, weights in zip(self.teacher_actors, state["teacher_actors"]):
                actor.load_state_dict(weights)
        return state["sea_state"]


def rollout(agent, seed, sea_state, max_steps, exploration=None, epsilon=0.0,
            replay=None, update_every=5, record=False):
    env = USVEnv(seed=seed, sea_state=sea_state)
    obs = env.observe()  # USVEnv.__init__ already calls reset().
    if record:
        positions = [env.pos.copy()]
        dynamic_positions = [env.dynamic_pos.copy()]
        starts = env.starts.copy()
        goals = env.goals.copy()
        static_centers = env.static_centers.copy()
        static_radii = env.static_radii.copy()
        dynamic_radii = env.dynamic_radii.copy()
    returns = np.zeros(2, dtype=np.float64)
    decision_times = []
    for step in range(max_steps):
        started = time.perf_counter()
        action, alpha = agent.act(obs, exploration, epsilon)
        decision_times.append(time.perf_counter() - started)
        before = np.linalg.norm(env.goals - env.pos, axis=1)
        old_arrived = env.arrived.copy()
        energy_before = env.energy_j.copy()
        shield_before = env.shield_interventions.copy()
        next_obs, _, done = env.step(action)
        mg_reward, ca_reward = module_rewards(env, before, action, old_arrived,
                                               energy_before, shield_before)
        returns += [mg_reward.sum(), ca_reward.sum()]
        if replay is not None:
            replay.add(obs, action, mg_reward, ca_reward, next_obs,
                       np.array([done], dtype=np.float32), env.arrived.astype(np.float32))
            if len(replay) >= replay.batch_size and step % update_every == 0:
                agent.update(replay)
        obs = next_obs
        if record:
            positions.append(env.pos.copy())
            dynamic_positions.append(env.dynamic_pos.copy())
        if done:
            break
    result = {"seed": seed, "steps": step + 1, "arrived": int(env.arrived.sum()),
            "success": int(env.arrived.all()), "mg_return": float(returns[0]),
            "ca_return": float(returns[1]),
            "path_length_m": float(env.travel_distance_m.sum()),
            "task_time_s": float(env.sim_time_s),
            "min_clearance_m": float(env.min_clearance_m),
            "energy_j": float(env.energy_j.sum()),
            "decision_time_ms": float(np.mean(decision_times) * 1000),
            "shield_interventions": int(env.shield_interventions.sum()),
            "collisions": int(sum(env.collision_events.values()))}
    if record:
        result["visual"] = {
            "positions": np.asarray(positions),
            "dynamic_positions": np.asarray(dynamic_positions),
            "starts": starts, "goals": goals,
            "static_centers": static_centers, "static_radii": static_radii,
            "dynamic_radii": dynamic_radii,
        }
    return result


