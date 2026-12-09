"""Evaluate the guided MATD3 baseline in random 15-USV scenes.

Run from the repository root: python -m matd3.test --episodes 5 --no-gui
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from .train import Actor
from usv_env import (USVEnv, N_USV, ENV_VERSION, OBS_DIM, ACT_DIM, MAX_STEPS, SIDE_M, GOAL_RADIUS_M,
                     MAX_THRUST_N, MAX_TORQUE_NM, OUTPUT_ROOT, SEA_STATES, SEA_STATE_SLUGS,
                     N_STATIC_OBSTACLES, N_DYNAMIC_OBSTACLES, SAFETY_MARGIN_M, sea_field_at)

# ===== 测试参数：可直接在此修改，也可使用命令行覆盖 =====
VISUALIZE = True                    # True：弹窗逐帧展示；False：只测试并保存 CSV
TEST_EPISODES = 5                   # 独立随机测试的局数
TEST_SEED = 200_000                 # 测试随机种子，与训练／验证种子分开
FRAME_INTERVAL_MS = 80              # 可视化帧间隔，毫秒；越小播放越快
END_PAUSE_FRAMES = 12               # 每局结束后停留的帧数
SEA_FIELD_REFRESH_STEPS = 5         # 每隔多少仿真步重绘风浪流等值图
SEA_CONTOUR_GRID_SIZE = 25          # 海况等值图每个坐标方向的采样点数
SEA_ARROW_GRID_SIZE = 6            # 风向、流向箭头每个坐标方向的个数
SEA_ARROW_SCALE = 14               # 箭头显示比例；越小箭头越长
CHECKPOINT = None                   # None：自动选取最新的15艇模型
TEST_OUTPUT_DIR = None              # None：保存到选中模型目录下的 test 子目录
TEST_SEA_STATE = None               # None：使用权重中的训练海况；也可指定其他等级
USV_METRICS_FILENAME = "usv_metrics.csv"       # 每局每艇指标，保存在模型目录
# =====================================================


def parse_bool(value):
    """命令行接受 --visualize True 或 --visualize False。"""
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("--visualize 只能填写 True 或 False")


def latest_checkpoint():
    candidates = [path for path in OUTPUT_ROOT.rglob("best_actor.pt")
                  if path.parent.name.startswith(f"matd3_{N_USV}usv_")]
    if not candidates:
        raise FileNotFoundError("No compatible MATD3 checkpoint; run python -m matd3.train first")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_actors(checkpoint):
    state = torch.load(checkpoint, map_location="cpu")
    if (state.get("env_version") != ENV_VERSION
            or state.get("n_usv", len(state["actors"])) != N_USV
            or len(state["actors"]) != N_USV
            or state.get("n_static") != N_STATIC_OBSTACLES
            or state.get("n_dynamic") != N_DYNAMIC_OBSTACLES
            or state.get("obs_dim") != OBS_DIM
            or state.get("act_dim") != ACT_DIM):
        raise ValueError("MATD3 checkpoint is incompatible with the current environment")
    actors = [Actor() for _ in range(N_USV)]
    for actor, weights in zip(actors, state["actors"]):
        actor.load_state_dict(weights)
        actor.eval()
    print(f"已加载模型：{checkpoint}（训练到第 {state['episode']} 局）")
    return actors


@torch.no_grad()
def policy(actors, obs):
    x = torch.as_tensor(obs, dtype=torch.float32)
    return np.stack([actor(x[i]).numpy() for i, actor in enumerate(actors)])


def run_episode(actors, seed, sea_state):
    env = USVEnv(seed=seed, sea_state=sea_state)
    obs = env.reset()  # new random positions, goals and headings
    positions = [env.pos.copy()]
    speeds = [env.speed.copy()]
    yaw_rates = [env.yaw_rate.copy()]
    moving_obstacles = [env.dynamic_pos.copy()]
    times = [env.sim_time_s]
    actions = []
    for _ in range(MAX_STEPS):
        action = policy(actors, obs)
        obs, _, done = env.step(action)
        actions.append(action)
        positions.append(env.pos.copy())
        speeds.append(env.speed.copy())
        yaw_rates.append(env.yaw_rate.copy())
        moving_obstacles.append(env.dynamic_pos.copy())
        times.append(env.sim_time_s)
        if done:
            break
    return {"seed": seed, "sea_state": sea_state,
            "starts": env.starts.copy(), "goals": env.goals.copy(),
            "static_centers": env.static_centers.copy(), "static_radii": env.static_radii.copy(),
            "dynamic_radii": env.dynamic_radii.copy(),
            "dynamic_centers": env.dynamic_centers.copy(),
            "dynamic_directions": env.dynamic_directions.copy(),
            "dynamic_half_lengths": env.dynamic_half_lengths.copy(),
            "current_base": env.current_base.copy(), "wind_vector": env.wind_vector.copy(),
            "times": np.asarray(times),
            "paths": np.asarray(positions), "actions": np.asarray(actions),
            "speeds": np.asarray(speeds), "yaw_rates": np.asarray(yaw_rates),
            "dynamic_paths": np.asarray(moving_obstacles),
            "arrived": env.arrived.copy(),
            "errors": np.linalg.norm(env.goals - env.pos, axis=1),
            "collisions": env.collision_events.copy(),
            "min_clearance_m": env.min_clearance_m,
            "min_clearance_by_usv_m": env.min_clearance_by_usv_m.copy(),
            "travel_distance_m": env.travel_distance_m.copy(),
            "travel_time_s": env.travel_time_s.copy(),
            "energy_j": env.energy_j.copy(),
            "shield_by_usv": env.shield_interventions.copy(),
            "shield_interventions": int(env.shield_interventions.sum())}


def save_trajectory_plot(run, path):
    """保存完整航迹，便于定位长时间绕障和终点附近振荡。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
    colors = plt.get_cmap("tab20", N_USV)
    for center, radius in zip(run["static_centers"], run["static_radii"]):
        ax.add_patch(Circle(center, radius + SAFETY_MARGIN_M + 0.6,
                            facecolor="0.8", edgecolor="0.35", alpha=0.5))
    for j, radius in enumerate(run["dynamic_radii"]):
        ax.plot(run["dynamic_paths"][:, j, 0], run["dynamic_paths"][:, j, 1],
                color="crimson", alpha=0.35, linewidth=1)
        ax.add_patch(Circle(run["dynamic_paths"][0, j], radius,
                            facecolor="crimson", alpha=0.45))
    for i in range(N_USV):
        color = colors(i)
        path_i = run["paths"][:, i]
        ax.plot(path_i[:, 0], path_i[:, 1], color=color, linewidth=1.4,
                label=f"USV {i + 1}" + ("" if run["arrived"][i] else " (miss)"))
        ax.plot(*run["starts"][i], marker="s", color=color, markersize=5)
        ax.plot(*run["goals"][i], marker="*", color=color, markersize=9)
    ax.set(xlim=(0, SIDE_M), ylim=(0, SIDE_M), xlabel="x (m)", ylabel="y (m)",
           title=f"Full trajectories | seed {run['seed']} | {int(run['arrived'].sum())}/{N_USV} arrived")
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_results(rollouts, output):
    output.mkdir(parents=True, exist_ok=True)
    metrics = []
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["episode", "seed", "sea_state", "all_arrived", "steps", "mean_path_efficiency",
                         "mean_yaw_reversals", "usv_usv_collisions", "usv_static_collisions",
                         "usv_dynamic_collisions", "min_clearance_m", "shield_interventions"] +
                        [f"error_{i + 1}_m" for i in range(N_USV)])
        for ep, run in enumerate(rollouts, 1):
            length = np.linalg.norm(np.diff(run["paths"], axis=0), axis=2).sum(axis=0)
            direct = np.linalg.norm(run["goals"] - run["starts"], axis=1)
            efficiency = float(np.mean(np.minimum(direct / np.maximum(length, 1e-6), 1.0)))
            reversals = []
            for i in range(N_USV):
                rate = run["yaw_rates"][:, i]
                active_rate = rate[(np.abs(rate) > 0.025) & (run["speeds"][:, i] > 1.0)]
                reversals.append(int(np.sum(np.sign(active_rate[1:]) != np.sign(active_rate[:-1]))))
            metrics.append((efficiency, float(np.mean(reversals))))
            writer.writerow([ep, run["seed"], run["sea_state"], int(run["arrived"].all()), len(run["paths"]) - 1,
                             round(efficiency, 4), round(float(np.mean(reversals)), 2),
                             run["collisions"]["usv_usv"], run["collisions"]["usv_static"],
                             run["collisions"]["usv_dynamic"],
                             round(float(run["min_clearance_m"]), 3), run["shield_interventions"],
                             *[round(float(e), 3) for e in run["errors"]]])
    with (output / "trajectories.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["episode", "step", "usv", "x_m", "y_m", "start_x_m", "start_y_m",
                         "goal_x_m", "goal_y_m", "commanded_thrust_N", "commanded_torque_Nm",
                         "actual_speed_mps", "actual_yaw_rate_radps"])
        for ep, run in enumerate(rollouts, 1):
            for step, positions in enumerate(run["paths"]):
                for i in range(N_USV):
                    action = run["actions"][step - 1, i] if step else np.zeros(2)
                    thrust = float(action[0]) * MAX_THRUST_N
                    torque = float(action[1]) * MAX_TORQUE_NM
                    writer.writerow([ep, step, i + 1, *positions[i], *run["starts"][i],
                                     *run["goals"][i], thrust, torque,
                                     run["speeds"][step, i], run["yaw_rates"][step, i]])
    with (output / "dynamic_obstacles.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["episode", "step", "obstacle", "x_m", "y_m", "radius_m"])
        for ep, run in enumerate(rollouts, 1):
            for step, positions in enumerate(run["dynamic_paths"]):
                for j in range(N_DYNAMIC_OBSTACLES):
                    writer.writerow([ep, step, j + 1, *positions[j], run["dynamic_radii"][j]])
    with (output / "static_obstacles.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["episode", "obstacle", "x_m", "y_m", "radius_m"])
        for ep, run in enumerate(rollouts, 1):
            for j in range(N_STATIC_OBSTACLES):
                writer.writerow([ep, j + 1, *run["static_centers"][j], run["static_radii"][j]])
    return np.asarray(metrics)


def save_usv_metrics(rollouts, model_dir):
    """测试全部结束后，每局每艇写一行；目录与模型权重相同。"""
    model_dir.mkdir(parents=True, exist_ok=True)
    csv_path = model_dir / USV_METRICS_FILENAME
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["轮次", "随机种子", "海况等级", "无人艇编号", "是否到达", "运行距离_m",
                         "运行时间_s", "耗能_J", "最小安全净距_m", "航路效率",
                         "终点误差_m", "安全层介入次数"])
        for episode, run in enumerate(rollouts, 1):
            straight = np.linalg.norm(run["goals"] - run["starts"], axis=1)
            for i in range(N_USV):
                traveled = float(run["travel_distance_m"][i])
                writer.writerow([episode, run["seed"], run["sea_state"], i + 1, int(run["arrived"][i]),
                                 round(traveled, 3),
                                 round(float(run["travel_time_s"][i]), 3),
                                 round(float(run["energy_j"][i]), 3),
                                 round(float(run["min_clearance_by_usv_m"][i]), 3),
                                 round(float(min(straight[i] / max(traveled, 1e-9), 1.0)), 4),
                                 round(float(run["errors"][i]), 3),
                                 int(run["shield_by_usv"][i])])
    return csv_path


def animate(rollouts, interval_ms, backend="TkAgg", preview_path=None):
    import matplotlib
    matplotlib.use(backend)
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.colors import Normalize

    show_sea = any(run["sea_state"] != "平静" for run in rollouts)
    fig, ax = plt.subplots(figsize=(12, 9) if show_sea else (10, 7.5))
    fig.subplots_adjust(left=.07, right=.69, top=.95, bottom=.30) if show_sea else fig.subplots_adjust(right=.78, bottom=.12)
    palette = plt.get_cmap("tab10" if N_USV <= 10 else "tab20", N_USV)
    colors = [palette(i) for i in range(N_USV)]
    ax.set(xlim=(0, SIDE_M), ylim=(0, SIDE_M), xlabel="x (m)", ylabel="y (m)")
    ax.set_aspect("equal")
    ax.grid(alpha=.25)
    lines = [ax.plot([], [], color=colors[i], linewidth=2, label=f"USV {i+1}")[0]
             for i in range(N_USV)]
    boats = [ax.plot([], [], "o", color=colors[i], markersize=7)[0]
             for i in range(N_USV)]
    starts = [ax.plot([], [], "s", color=colors[i], markersize=6)[0]
              for i in range(N_USV)]
    goals = [ax.plot([], [], "*", color=colors[i], markersize=12)[0]
             for i in range(N_USV)]
    circles = [plt.Circle((0, 0), GOAL_RADIUS_M, fill=False,
                          edgecolor=colors[i], linestyle="--") for i in range(N_USV)]
    static_patches = [plt.Circle((0, 0), 1.0,
                                 facecolor="0.45", edgecolor="0.2", alpha=.8)
                      for j in range(N_STATIC_OBSTACLES)]
    dynamic_patches = [plt.Circle((0, 0), 1.0, facecolor="crimson",
                                  edgecolor="darkred", alpha=.7)
                       for j in range(N_DYNAMIC_OBSTACLES)]
    dynamic_trails = [ax.plot([], [], "--", color="crimson", linewidth=1, alpha=.45)[0]
                      for _ in range(N_DYNAMIC_OBSTACLES)]
    for patch in static_patches + dynamic_patches:
        ax.add_patch(patch)
    for circle in circles:
        ax.add_patch(circle)
    if show_sea:
        fig.legend(lines, [f"USV {i + 1}" for i in range(N_USV)],
                   loc="lower center", bbox_to_anchor=(.38, .015), ncol=5, fontsize=8)
        status = fig.text(.38, .20, "", ha="center", fontsize=9)
        sea_axes = [fig.add_axes([.75, y, .20, .22]) for y in (.71, .43, .15)]
        grid = np.linspace(0, SIDE_M, SEA_CONTOUR_GRID_SIZE)
        grid_x, grid_y = np.meshgrid(grid, grid)
        grid_points = np.stack((grid_x, grid_y), axis=-1)
        arrow_grid = np.linspace(12, SIDE_M - 12, SEA_ARROW_GRID_SIZE)
        arrow_x, arrow_y = np.meshgrid(arrow_grid, arrow_grid)
        arrow_points = np.stack((arrow_x, arrow_y), axis=-1)
        sea_contours = [None, None, None]
        sea_arrows = [None, None]
        last_sea_key = [None]
        for sea_ax, title in zip(sea_axes, ("Current (m/s)", "Wind (N)", "Wave force (N)")):
            sea_ax.set(xlim=(0, SIDE_M), ylim=(0, SIDE_M), title=title)
            sea_ax.set_aspect("equal")
            sea_ax.tick_params(labelsize=7)
        sea = SEA_STATES[next(run["sea_state"] for run in rollouts if run["sea_state"] != "平静")]
        for j, maximum in enumerate((sea["current"] * 1.26, sea["wind"] * 1.31,
                                     sea["wave_force"] * 1.01)):
            color_scale = plt.cm.ScalarMappable(
                norm=Normalize(0, maximum), cmap=("Blues", "Oranges", "Purples")[j])
            fig.colorbar(color_scale, ax=sea_axes[j], fraction=.046, pad=.02)
    else:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0,
                  title=f"{N_USV} USVs")
        status = fig.text(.5, .02, "", ha="center")

    def frames():
        for episode, run in enumerate(rollouts, 1):
            for step in range(len(run["paths"]) + END_PAUSE_FRAMES):
                yield episode, run, min(step, len(run["paths"]) - 1)

    def update(frame):
        episode, run, step = frame
        if show_sea:
            sea_key = (episode, step // SEA_FIELD_REFRESH_STEPS)
            if run["sea_state"] == "平静":
                for sea_ax in sea_axes:
                    sea_ax.set_visible(False)
            elif sea_key != last_sea_key[0]:
                for sea_ax in sea_axes:
                    sea_ax.set_visible(True)
                sea = SEA_STATES[run["sea_state"]]
                time_s = float(run["times"][step])
                current, wind, wave = sea_field_at(
                    grid_points, time_s, run["current_base"], run["wind_vector"], sea)
                arrow_current, arrow_wind, _ = sea_field_at(
                    arrow_points, time_s, run["current_base"], run["wind_vector"], sea)
                magnitudes = (np.linalg.norm(current, axis=-1),
                              np.linalg.norm(wind, axis=-1), wave)
                maximums = (sea["current"] * 1.26, sea["wind"] * 1.31,
                            sea["wave_force"] * 1.01)
                for j, sea_ax in enumerate(sea_axes):
                    if sea_contours[j] is not None:
                        for contour in sea_contours[j]:
                            for artist in contour.collections:
                                artist.remove()
                    levels = np.linspace(0, max(maximums[j], 1e-6), 9)
                    fill = sea_ax.contourf(grid_x, grid_y, magnitudes[j],
                                           levels=levels, cmap=("Blues", "Oranges", "Purples")[j],
                                           extend="max")
                    lines_at = sea_ax.contour(grid_x, grid_y, magnitudes[j],
                                              levels=levels[2::2], colors="black",
                                              linewidths=.35, alpha=.5)
                    sea_contours[j] = (fill, lines_at)
                    sea_ax.set_title(("Current (m/s)", "Wind (N)", "Wave force (N)")[j], fontsize=9)
                for j, vectors in enumerate((arrow_current, arrow_wind)):
                    size = np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-9)
                    unit = vectors / size
                    if sea_arrows[j] is None:
                        sea_arrows[j] = sea_axes[j].quiver(
                            arrow_x, arrow_y, unit[..., 0], unit[..., 1],
                            color="black", pivot="mid", scale=SEA_ARROW_SCALE, width=.006)
                    else:
                        sea_arrows[j].set_UVC(unit[..., 0], unit[..., 1])
                last_sea_key[0] = sea_key
        for i in range(N_USV):
            path = run["paths"][:step + 1, i]
            lines[i].set_data(path[:, 0], path[:, 1])
            boats[i].set_data([path[-1, 0]], [path[-1, 1]])
            starts[i].set_data([run["starts"][i, 0]], [run["starts"][i, 1]])
            goals[i].set_data([run["goals"][i, 0]], [run["goals"][i, 1]])
            circles[i].center = run["goals"][i]
        for j, patch in enumerate(dynamic_patches):
            patch.center = run["dynamic_paths"][step, j]
            patch.set_radius(float(run["dynamic_radii"][j]))
            trail = run["dynamic_paths"][:step + 1, j]
            dynamic_trails[j].set_data(trail[:, 0], trail[:, 1])
        for j, patch in enumerate(static_patches):
            patch.center = run["static_centers"][j]
            patch.set_radius(float(run["static_radii"][j]))
        ax.set_title(f"{SEA_STATE_SLUGS[run['sea_state']]} | scene {episode}/{len(rollouts)} | "
                     f"step {step}/{len(run['paths']) - 1}")
        if step == len(run["paths"]) - 1:
            status.set_text(f"Reached: {int(run['arrived'].sum())}/{N_USV}   "
                            f"Collisions: {sum(run['collisions'].values())}   "
                            f"Min clearance: {run['min_clearance_m']:.1f} m")
        else:
            status.set_text("Squares: starts   Stars: goals   Gray: static   Red: dynamic obstacles")
        return lines + boats + starts + goals + dynamic_trails + dynamic_patches + [status]

    if preview_path is not None:  # 供无图形界面的绘图检查使用
        update((1, rollouts[0], min(10, len(rollouts[0]["paths"]) - 1)))
        fig.savefig(preview_path, dpi=120)
        plt.close(fig)
        return None
    animation = FuncAnimation(fig, update, frames=frames, interval=interval_ms,
                              repeat=False, cache_frame_data=False)
    plt.show(block=True)
    return animation  # retain the reference until the window closes


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=TEST_EPISODES)
    parser.add_argument("--seed", type=int, default=TEST_SEED)
    parser.add_argument("--interval-ms", type=int, default=FRAME_INTERVAL_MS)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=TEST_OUTPUT_DIR)
    parser.add_argument("--sea-state", choices=tuple(SEA_STATES), default=TEST_SEA_STATE)
    parser.add_argument("--visualize", type=parse_bool, default=VISUALIZE,
                        help="True 弹窗展示，False 不展示；默认取文件开头的 VISUALIZE")
    parser.add_argument("--no-gui", dest="visualize", action="store_false",
                        help=argparse.SUPPRESS)  # 兼容旧命令
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    args.checkpoint = args.checkpoint or latest_checkpoint()
    args.output = args.output or args.checkpoint.parent / "test"
    checkpoint_state = torch.load(args.checkpoint, map_location="cpu")
    sea_state = args.sea_state or checkpoint_state.get("sea_state", "轻微")
    torch.set_num_threads(1)
    actors = load_actors(args.checkpoint)
    rollouts = []
    for episode in range(1, args.episodes + 1):
        run = run_episode(actors, args.seed + episode - 1, sea_state)
        rollouts.append(run)
        failed_ids = (np.flatnonzero(~run["arrived"]) + 1).tolist()
        failed_text = "无" if not failed_ids else "、".join(map(str, failed_ids))
        print(f"第 {episode}/{args.episodes} 局：成功 {int(run['arrived'].sum())}/{N_USV} 艘，"
              f"失败 USV 编号：{failed_text}；运行 {len(run['paths']) - 1} 步", flush=True)
    metrics = save_results(rollouts, args.output)
    save_trajectory_plot(rollouts[0], args.output / "trajectories.png")
    metrics_csv = save_usv_metrics(rollouts, args.checkpoint.parent)
    wins = sum(bool(run["arrived"].all()) for run in rollouts)
    arrived_total = sum(int(run["arrived"].sum()) for run in rollouts)
    collisions = {key: sum(run["collisions"][key] for run in rollouts)
                  for key in ("usv_usv", "usv_static", "usv_dynamic")}
    minimum_clearance = min(run["min_clearance_m"] for run in rollouts)
    print(f"整局成功率：{wins}/{args.episodes} = {wins / args.episodes:.1%}；"
          f"单艇到达率：{arrived_total}/{args.episodes * N_USV} = "
          f"{arrived_total / (args.episodes * N_USV):.1%}")
    print(f"碰撞次数：艇艇 {collisions['usv_usv']}，艇与静态障碍物 {collisions['usv_static']}，"
          f"艇与动态障碍物 {collisions['usv_dynamic']}；最小表面净距 "
          f"{minimum_clearance:.2f} m（要求 ≥ {SAFETY_MARGIN_M:.1f} m）")
    if minimum_clearance < SAFETY_MARGIN_M - 1e-4:
        raise RuntimeError("Safety distance violated; inspect summary.csv")
    print(f"平均航路效率：{metrics[:, 0].mean():.3f}；"
          f"每艇平均偏航反向次数：{metrics[:, 1].mean():.2f}")
    print(f"测试 CSV 已保存到：{args.output.resolve()}")
    print(f"每局每艇指标：{metrics_csv.resolve()}")
    if args.visualize:
        animate(rollouts, args.interval_ms)


if __name__ == "__main__":
    main()
