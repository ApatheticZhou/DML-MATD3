"""Train the dual-module MATD3 policy in the existing 15-USV environment."""
import argparse
import csv
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

from .algorithm import DMLMATD3, OUExploration, Replay, rollout
from usv_env import MAX_STEPS, N_USV, SEA_STATES, SEA_STATE_SLUGS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = PROJECT_ROOT / "output"


def find_teacher(sea_state):
    """Pick the existing baseline with the best recorded test completion rate."""
    slug = SEA_STATE_SLUGS[sea_state]
    candidates = list(OUTPUT_ROOT.glob(f"matd3_15usv_{slug}*/best_actor.pt"))
    if not candidates:
        return None
    def score(path):
        summary = path.parent / "test" / "summary.csv"
        if not summary.exists():
            return (-1.0, -float("inf"), path.stat().st_mtime)
        with summary.open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        if not rows:
            return (-1.0, -float("inf"), path.stat().st_mtime)
        success = np.mean([float(row.get("all_arrived", 0)) for row in rows])
        shield = np.mean([float(row.get("shield_interventions", 0)) for row in rows])
        return (success, -shield, path.stat().st_mtime)
    return max(candidates, key=score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--update-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sea-state", choices=tuple(SEA_STATES), default="平静")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--residual-scale", type=float, default=0.05,
                        help="Maximum learned correction to the baseline action")
    parser.add_argument("--teacher-checkpoint", type=Path, help="Existing MATD3 baseline for residual guidance")
    parser.add_argument("--validate-every", type=int, default=10)
    parser.add_argument("--validation-scenes", type=int, default=3)
    parser.add_argument("--no-teacher", action="store_true", help="Train from random initialization")
    args = parser.parse_args()
    if min(args.episodes, args.max_steps, args.batch_size, args.update_every,
           args.validate_every, args.validation_scenes) < 1:
        parser.error("episodes, max-steps, batch-size and update-every must be positive")
    if not 0.0 <= args.residual_scale <= 1.0:
        parser.error("--residual-scale must be in [0, 1]")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    agent = DMLMATD3()
    agent.residual_scale = args.residual_scale
    teacher = None if args.no_teacher else args.teacher_checkpoint or find_teacher(args.sea_state)
    if teacher is not None:
        print(f"Baseline controller: {teacher}", flush=True)
        agent.set_teacher(teacher)
    elif args.no_teacher:
        agent.disable_teacher()
        print("Training without navigation guidance", flush=True)
    else:
        print("No saved MATD3 baseline found; using built-in analytic navigation guidance", flush=True)
    output = args.output or OUTPUT_ROOT / f"dml_matd3_{N_USV}usv_{stamp}"
    output.mkdir(parents=True, exist_ok=True)
    replay = Replay(100_000, args.batch_size)
    exploration = OUExploration(args.seed)
    rows = []
    initial_validation = [rollout(agent, args.seed + 100_000 + j, args.sea_state,
                                  args.max_steps) for j in range(args.validation_scenes)]
    best_score = (sum(v["success"] for v in initial_validation),
                  sum(v["arrived"] for v in initial_validation) / len(initial_validation),
                  -sum(v["shield_interventions"] for v in initial_validation),
                  -sum(v["steps"] for v in initial_validation))
    agent.save(output / "best_actor.pt", args.sea_state)
    print(f"initial validation: success={best_score[0]}/{args.validation_scenes}, "
          f"arrivals={best_score[1]:.1f}/{N_USV}, shield={-best_score[2]}", flush=True)
    for episode in range(args.episodes):
        exploration.reset()
        epsilon = max(0.0, 1.0 - episode / max(1, args.episodes - 1))
        row = rollout(agent, args.seed + episode, args.sea_state, args.max_steps,
                      exploration, epsilon, replay, args.update_every)
        row.update(episode=episode + 1, epsilon=epsilon)
        rows.append(row)
        print(f"train {episode+1}/{args.episodes}: arrived={row['arrived']}/{N_USV}, "
              f"collisions={row['collisions']}, shield={row['shield_interventions']}", flush=True)
        if (episode + 1) % args.validate_every == 0 or episode == args.episodes - 1:
            validation = [rollout(agent, args.seed + 100_000 + j, args.sea_state,
                                  args.max_steps) for j in range(args.validation_scenes)]
            score = (sum(v["success"] for v in validation),
                     sum(v["arrived"] for v in validation) / len(validation),
                     -sum(v["shield_interventions"] for v in validation),
                     -sum(v["steps"] for v in validation))
            if score > best_score:
                best_score = score
                agent.save(output / "best_actor.pt", args.sea_state)
            print(f"validation: success={score[0]}/{args.validation_scenes}, arrivals={score[1]:.1f}/{N_USV}, "
                  f"shield={-score[2]}", flush=True)
    with (output / "training.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    agent.save(output / "last_actor.pt", args.sea_state)
    print(f"Saved to {output.resolve()}")


if __name__ == "__main__":
    main()
