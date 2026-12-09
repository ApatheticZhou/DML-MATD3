"""Train the guided MATD3 baseline in the shared 15-USV environment.

Run from the repository root: python -m matd3.train --episodes 40
"""
import argparse
import csv
import random
import sys
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from usv_env import (ACT_DIM, OBS_DIM, N_USV, ENV_VERSION, SIDE_M, MAX_SPEED_MPS,
                     MAX_YAW_RATE_RADPS, MAX_THRUST_N, MAX_TORQUE_NM,
                     MASS_KG, YAW_INERTIA_KGM2, SURGE_LINEAR_DRAG,
                     SURGE_QUADRATIC_DRAG, YAW_DRAG, USVEnv, MAX_STEPS,
                     OUTPUT_ROOT, SEA_STATES, SEA_STATE_SLUGS, DEFAULT_SEA_STATE,
                     BASE_OBS_DIM, N_NEAREST_HAZARDS,
                     HAZARD_FEATURES, HAZARD_DISTANCE_SCALE_M,
                     HAZARD_RADIUS_SCALE_M, N_STATIC_OBSTACLES,
                     N_DYNAMIC_OBSTACLES)

# ===== MATD3 训练参数：修改动作／观测／奖励后应重新训练 =====
EPISODES = 100                    # 总训练局数
TRAIN_SEA_STATE = DEFAULT_SEA_STATE  # 可选“平静”“轻微”“中等”“剧烈”
SEED = 42                        # 训练随机种子，保证可复现
BATCH_SIZE = 128                 # 每次更新抽取的经验条数
REPLAY_CAPACITY = 100_000        # 经验回放池最大容量
ACTOR_LR = 5e-5                  # 策略网络学习率
CRITIC_LR = 3e-4                 # 双 Q 价值网络学习率
GUIDANCE_LOSS_WEIGHT = 5.0       # 解析避障基准动作的约束强度
RESIDUAL_ACTION_SCALE = 0.15     # MATD3 对基准推力／转矩的最大修正比例
GAMMA = 0.99                     # 折扣因子
TAU = 0.005                      # 目标网络软更新系数
POLICY_DELAY = 2                 # Critic 每更新几次才更新一次 Actor
TARGET_NOISE = 0.20              # TD3 目标动作平滑噪声标准差
TARGET_NOISE_CLIP = 0.5          # 目标噪声截断范围
EXPLORATION_START = 0.03         # 训练初期探索噪声
EXPLORATION_END = 0.01           # 训练末期探索噪声
UPDATE_EVERY_ENV_STEPS = 5       # 每局中隔多少环境步更新网络
VALIDATE_EVERY_EPISODES = 10     # 每隔多少局进行无噪声验证
VALIDATION_SCENES = 20           # 每次验证使用的固定随机场景数
OUTPUT_DIR = None                # None：按北京时间生成带日期时间的模型目录
# ===========================================================


def mlp(in_dim, out_dim):
    return nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, 64),
                         nn.ReLU(), nn.Linear(64, out_dim))


def guidance_action(obs):
    """解析基准动作：PD 推力／转矩控制与最近接近点避障。"""
    distance = obs[..., 0] * SIDE_M
    error = torch.atan2(obs[..., 10], obs[..., 9])
    hazards = obs[..., BASE_OBS_DIM:].reshape(*obs.shape[:-1], N_NEAREST_HAZARDS,
                                               HAZARD_FEATURES)
    relative_pos = hazards[..., :2] * HAZARD_DISTANCE_SCALE_M
    relative_vel = hazards[..., 2:4] * MAX_SPEED_MPS
    safety_radius = hazards[..., 4] * HAZARD_RADIUS_SCALE_M
    time_to_closest = (-(relative_pos * relative_vel).sum(-1) /
                       (relative_vel.square().sum(-1) + 1.0)).clamp(0.0, 12.0)
    closest = relative_pos + relative_vel * time_to_closest.unsqueeze(-1)
    clearance = torch.linalg.vector_norm(closest, dim=-1) - safety_radius
    risk = ((8.0 - clearance) / 8.0).clamp(0.0, 1.0)
    risk = risk * ((12.0 - time_to_closest) / 12.0).clamp(0.0, 1.0)
    # 侧后方障碍物与已在目标之后的障碍物不应反复触发绕行。
    goal_error = torch.atan2(obs[..., 3], obs[..., 2])
    goal_forward = (relative_pos[..., 0] * goal_error.cos().unsqueeze(-1)
                    + relative_pos[..., 1] * goal_error.sin().unsqueeze(-1))
    goal_lateral = (-relative_pos[..., 0] * goal_error.sin().unsqueeze(-1)
                    + relative_pos[..., 1] * goal_error.cos().unsqueeze(-1))
    closing = (relative_pos * relative_vel).sum(-1) < -0.2
    on_route = ((goal_forward > -0.5) & (goal_forward < distance.unsqueeze(-1) + 1.0))
    blocking_corridor = on_route & (goal_lateral.abs() < safety_radius + 2.0)
    imminent = (time_to_closest < 2.0) & (clearance < 2.0) & closing
    risk = risk * ((relative_pos[..., 0] > 0.0)
                   & (blocking_corridor | imminent)).float()
    side = torch.where(closest[..., 1] >= 0, -1.0, 1.0)
    strongest = risk.argmax(-1, keepdim=True)
    escape_side = side.gather(-1, strongest).squeeze(-1)
    avoid_angle = escape_side * risk.max(-1).values * 1.15
    guided_error = torch.atan2(torch.sin(error + avoid_angle), torch.cos(error + avoid_angle))
    speed = obs[..., 4] * MAX_SPEED_MPS
    yaw_rate = obs[..., 5] * MAX_YAW_RATE_RADPS
    panic = (risk.max(-1).values > 0.80) & (speed < 0.3) & (distance > 2.5)
    guided_error = torch.where(panic, escape_side * 1.3, guided_error)
    desired_speed = (0.5 * (distance - 1.0).clamp(min=0)).clamp(max=MAX_SPEED_MPS)
    desired_speed = desired_speed * guided_error.cos().clamp(min=0)
    desired_speed = desired_speed * (1.0 - 0.65 * risk.max(-1).values)
    current_forward = obs[..., 11] * MAX_SPEED_MPS
    current_lateral = obs[..., 12] * MAX_SPEED_MPS
    wind_forward = obs[..., 13] * MAX_THRUST_N
    wind_lateral = obs[..., 14] * MAX_THRUST_N
    wave_torque = obs[..., 16] * MAX_TORQUE_NM
    guided_error = guided_error + torch.asin(
        (-current_lateral / desired_speed.clamp(min=0.8)).clamp(-0.5, 0.5))
    desired_speed = (desired_speed - current_forward).clamp(0, MAX_SPEED_MPS)
    drag = SURGE_LINEAR_DRAG * speed + SURGE_QUADRATIC_DRAG * speed**2
    thrust = (MASS_KG * (desired_speed - speed) / 1.0 + drag - wind_forward) / MAX_THRUST_N
    # 偏航阻尼用于减少直航段左右交替打舵。
    torque = (22.0 * guided_error - 80.0 * yaw_rate
              - 0.2 * wind_lateral - wave_torque) / MAX_TORQUE_NM
    return torch.stack((thrust.clamp(-1, 1), torque.clamp(-1, 1)), dim=-1)

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(OBS_DIM, ACT_DIM)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs):
        return (guidance_action(obs) + RESIDUAL_ACTION_SCALE * torch.tanh(self.net(obs))).clamp(-1, 1)


class TwinCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.q1 = mlp(N_USV * (OBS_DIM + ACT_DIM), 1)
        self.q2 = mlp(N_USV * (OBS_DIM + ACT_DIM), 1)

    def forward(self, obs, action):
        joint = torch.cat((obs.flatten(1), action.flatten(1)), dim=1)
        return self.q1(joint), self.q2(joint)


class Replay:
    def __init__(self):
        self.data = deque(maxlen=REPLAY_CAPACITY)

    def add(self, *transition):
        self.data.append(transition)

    def sample(self):
        fields = zip(*random.sample(self.data, BATCH_SIZE))
        return [torch.as_tensor(np.stack(field), dtype=torch.float32) for field in fields]

    def __len__(self):
        return len(self.data)


class MATD3:
    def __init__(self):
        self.actors = [Actor() for _ in range(N_USV)]
        self.actor_targets = [Actor() for _ in range(N_USV)]
        self.critics = [TwinCritic() for _ in range(N_USV)]
        self.critic_targets = [TwinCritic() for _ in range(N_USV)]
        self.actor_opts = [torch.optim.Adam(a.parameters(), lr=ACTOR_LR) for a in self.actors]
        self.critic_opts = [torch.optim.Adam(c.parameters(), lr=CRITIC_LR) for c in self.critics]
        for source, target in zip(self.actors, self.actor_targets):
            target.load_state_dict(source.state_dict())
        for source, target in zip(self.critics, self.critic_targets):
            target.load_state_dict(source.state_dict())
        self.updates = 0

    @torch.no_grad()
    def act(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32)
        return np.stack([actor(x[i]).numpy() for i, actor in enumerate(self.actors)])

    @staticmethod
    def soft_update(source, target):
        for p, tp in zip(source.parameters(), target.parameters()):
            tp.data.lerp_(p.data, TAU)

    def update(self, replay):
        obs, actions, rewards, next_obs, done = replay.sample()
        with torch.no_grad():
            next_actions = torch.stack([actor(next_obs[:, i]) for i, actor in
                                        enumerate(self.actor_targets)], dim=1)
            scale = TARGET_NOISE * next_obs[:, :, 1:2].clamp(0.1, 1.0)
            smooth = (torch.randn_like(next_actions) * scale).clamp(-TARGET_NOISE_CLIP,
                                                                  TARGET_NOISE_CLIP)
            next_actions = (next_actions + smooth).clamp(-1.0, 1.0)
        critic_losses, actor_losses = [], []
        for i in range(N_USV):
            with torch.no_grad():
                q1_target, q2_target = self.critic_targets[i](next_obs, next_actions)
                alive = (1.0 - done) * (1.0 - next_obs[:, i, 8:9])
                bellman = rewards[:, i:i+1] + GAMMA * alive * torch.minimum(q1_target, q2_target)
            q1, q2 = self.critics[i](obs, actions)
            loss = F.mse_loss(q1, bellman) + F.mse_loss(q2, bellman)
            self.critic_opts[i].zero_grad()
            loss.backward()
            self.critic_opts[i].step()
            critic_losses.append(loss.item())
        self.updates += 1
        if self.updates % POLICY_DELAY == 0:
            for i in range(N_USV):
                joint = actions.detach().clone()
                predicted = self.actors[i](obs[:, i])
                joint[:, i] = predicted
                for p in self.critics[i].parameters():
                    p.requires_grad_(False)
                guidance = guidance_action(obs[:, i])
                loss = (-self.critics[i](obs, joint)[0].mean()
                        + GUIDANCE_LOSS_WEIGHT * F.mse_loss(predicted, guidance))
                self.actor_opts[i].zero_grad()
                loss.backward()
                self.actor_opts[i].step()
                for p in self.critics[i].parameters():
                    p.requires_grad_(True)
                actor_losses.append(loss.item())
                self.soft_update(self.actors[i], self.actor_targets[i])
                self.soft_update(self.critics[i], self.critic_targets[i])
        return float(np.mean(critic_losses)), float(np.mean(actor_losses)) if actor_losses else np.nan


def warm_start(agent):
    """残差网络初始输出为零，策略从解析避障控制器起步。"""
    for source, target in zip(agent.actors, agent.actor_targets):
        target.load_state_dict(source.state_dict())


def evaluate(agent, seeds, sea_state, max_steps=MAX_STEPS):
    all_success, final_error, steps, arrivals, collisions = [], [], [], [], []
    for seed in seeds:
        env = USVEnv(seed=seed, sea_state=sea_state)
        obs = env.reset()
        for t in range(max_steps):
            obs, _, done = env.step(agent.act(obs))
            if done:
                break
        all_success.append(int(env.arrived.all()))
        arrivals.append(int(env.arrived.sum()))
        collisions.append(sum(env.collision_events.values()))
        final_error.append(float(np.mean(np.linalg.norm(env.goals - env.pos, axis=1))))
        steps.append(t + 1)
    return (float(np.mean(all_success)), float(np.mean(final_error)),
            float(np.mean(steps)), float(np.mean(arrivals)), int(sum(collisions)))


def save_actor(agent, path, episode, sea_state):
    torch.save({"actors": [actor.state_dict() for actor in agent.actors],
                "episode": episode, "n_usv": N_USV,
                "n_static": N_STATIC_OBSTACLES, "n_dynamic": N_DYNAMIC_OBSTACLES,
                "obs_dim": OBS_DIM, "act_dim": ACT_DIM,
                "sea_state": sea_state, "env_version": ENV_VERSION}, path)


def plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    x = [row["episode"] for row in history]
    axes[0].plot(x, [row["team_return"] for row in history], alpha=.35)
    axes[0].set(xlabel="Episode", ylabel="Team return", title="Training with exploration")
    axes[1].plot(x, [row["arrived"] / N_USV for row in history], alpha=.35)
    axes[1].set(xlabel="Episode", ylabel=f"Arrived / {N_USV}", ylim=(-.05, 1.05), title="Training success")
    for ax in axes:
        ax.grid(alpha=.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--validation-scenes", type=int, default=VALIDATION_SCENES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--sea-state", choices=tuple(SEA_STATES), default=TRAIN_SEA_STATE)
    args = parser.parse_args()
    if min(args.episodes, args.max_steps, args.validation_scenes) < 1:
        parser.error("episodes, max-steps and validation-scenes must be positive")
    if args.output is None:
        beijing = timezone(timedelta(hours=8))
        stamp = datetime.now(beijing).strftime("%Y%m%d_%H%M%S")
        args.output = OUTPUT_ROOT / f"matd3_{N_USV}usv_{SEA_STATE_SLUGS[args.sea_state]}_{stamp}"
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    env = USVEnv(seed=args.seed, sea_state=args.sea_state)
    agent = MATD3()
    warm_start(agent)
    replay = Replay()
    history = []
    best_score = (-float("inf"), -1.0, -1.0, -float("inf"), -float("inf"))
    validation_seeds = range(100_000, 100_000 + args.validation_scenes)
    progress = tqdm(range(1, args.episodes + 1), desc="训练进度", unit="局",
                    dynamic_ncols=True, file=sys.stdout)
    for episode in progress:
        obs = env.reset()  # new positions, goals, headings every training episode
        team_return = 0.0
        critic_loss = actor_loss = np.nan
        for t in range(args.max_steps):
            action = agent.act(obs)
            noise = EXPLORATION_START + (EXPLORATION_END - EXPLORATION_START) * episode / args.episodes
            noise *= np.maximum(obs[:, 1:2], 0.1)
            action = np.clip(action + np.random.normal(size=action.shape) * noise, -1, 1).astype(np.float32)
            next_obs, reward, done = env.step(action)
            replay.add(obs, action, reward, next_obs, np.array([float(done)], np.float32))
            obs = next_obs
            team_return += float(reward.sum())
            if len(replay) >= BATCH_SIZE and t % UPDATE_EVERY_ENV_STEPS == 0:
                critic_loss, actor_loss = agent.update(replay)
            if done:
                break
        history.append({"episode": episode, "team_return": team_return,
                        "arrived": int(env.arrived.sum()), "steps": t + 1,
                        "collisions": sum(env.collision_events.values()),
                        "shield_interventions": int(env.shield_interventions.sum()),
                        "critic_loss": critic_loss, "actor_loss": actor_loss})
        message = (f"第 {episode}/{args.episodes} 局 | 奖励 {team_return:.2f} | "
                   f"到达 {env.arrived.sum()}/{N_USV} | 步数 {t + 1} | "
                   f"碰撞 {sum(env.collision_events.values())}")
        if episode % VALIDATE_EVERY_EPISODES == 0 or episode == args.episodes:
            success, error, mean_steps, mean_arrivals, collisions = evaluate(
                agent, validation_seeds, args.sea_state, args.max_steps)
            score = (-collisions, success, mean_arrivals, -error, -mean_steps)
            if score > best_score:
                best_score = score
                save_actor(agent, args.output / "best_actor.pt", episode, args.sea_state)
            message += (f" | 验证整局成功率 {success:.1%} | 平均到达 {mean_arrivals:.1f}/{N_USV}"
                        f" | 验证碰撞 {collisions} | 平均终点误差 {error:.2f} m")
        tqdm.write(message)
    save_actor(agent, args.output / "last_actor.pt", args.episodes, args.sea_state)
    with (args.output / "training.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    plot_history(history, args.output / "training.png")
    print(f"模型、CSV 和训练曲线已保存到：{args.output.resolve()}")


if __name__ == "__main__":
    main()
