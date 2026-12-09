"""Evaluate a saved dual-module MATD3 policy without exploration noise."""
import argparse
import csv
from pathlib import Path

import torch

from .algorithm import CHECKPOINT_VERSION, DMLMATD3, rollout
from usv_env import MAX_STEPS, N_USV, SEA_STATES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = PROJECT_ROOT / "output"


def latest_checkpoint():
    candidates = sorted(OUTPUT_ROOT.glob("dml_matd3_15usv_*/best_actor.pt"),
                        key=lambda path: path.stat().st_mtime, reverse=True)
    candidates += sorted(OUTPUT_ROOT.glob("dml_matd3_15usv_*/last_actor.pt"),
                         key=lambda path: path.stat().st_mtime, reverse=True)
    for path in candidates:
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state.get("version") == CHECKPOINT_VERSION:
            return path
    raise FileNotFoundError("No compatible DML-MATD3 checkpoint; run python -m dml_matd3.train first")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="默认自动加载最新的兼容权重")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sea-state", choices=tuple(SEA_STATES))
    parser.add_argument("--residual-scale", type=float,
                        help="Override the saved dual-module correction strength")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-gui", action="store_true", help="只保存轨迹图，不弹出动画窗口")
    parser.add_argument("--save-gif", action="store_true", help="将每局动画分别另存为 GIF")
    parser.add_argument("--interval-ms", type=int, default=80)
    args = parser.parse_args()
    if min(args.episodes, args.max_steps, args.interval_ms) < 1:
        parser.error("episodes, max-steps and interval-ms must be positive")
    torch.set_num_threads(1)
    args.checkpoint = args.checkpoint or latest_checkpoint()
    if not args.checkpoint.is_absolute() and not args.checkpoint.exists():
        args.checkpoint = PROJECT_ROOT / args.checkpoint
    print(f"Loading checkpoint: {args.checkpoint}", flush=True)
    agent = DMLMATD3()
    trained_sea_state = agent.load(args.checkpoint)
    if args.residual_scale is not None:
        if not 0.0 <= args.residual_scale <= 1.0:
            parser.error("--residual-scale must be in [0, 1]")
        agent.residual_scale = args.residual_scale
    sea_state = args.sea_state or trained_sea_state
    output = args.output or args.checkpoint.parent / "test"
    output.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg" if args.no_gui else "TkAgg")
    from .visualization import save_trajectory, show_animation
    rows = []
    visuals = []
    for episode in range(args.episodes):
        row = rollout(agent, args.seed + 200_000 + episode, sea_state,
                      args.max_steps, record=True)
        visual = row.pop("visual")
        save_trajectory(visual, output / f"trajectory_{episode + 1:03d}.png",
                        f"DML-MATD3 episode {episode + 1}: {row['arrived']}/{N_USV} arrived")
        if not args.no_gui or args.save_gif:
            visuals.append(visual)
        row.update(episode=episode + 1, epsilon=0.0)
        rows.append(row)
        print(f"test {episode+1}/{args.episodes}: arrived={row['arrived']}/{N_USV}, "
              f"collisions={row['collisions']}, shield={row['shield_interventions']}", flush=True)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved to {output.resolve()}")
    if not args.no_gui or args.save_gif:
        for episode, visual in enumerate(visuals, start=1):
            gif_path = output / f"trajectory_{episode:03d}.gif" if args.save_gif else None
            if not args.no_gui:
                print(f"Playing episode {episode}/{args.episodes}", flush=True)
            show_animation(visual, f"DML-MATD3 episode {episode}",
                           args.interval_ms, gif_path=gif_path, show=not args.no_gui)


if __name__ == "__main__":
    main()
