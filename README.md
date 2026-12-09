# USV Swarm Path Planning: DML-MATD3 and MATD3

Research code for **Autonomous Path Planning for USV Swarm Based on Dual-Module Learning MATD3**. The repository provides two separate training and evaluation pipelines on a shared 15-USV simulation environment.

## Repository layout

| Path | Purpose |
| --- | --- |
| `usv_env.py` | Shared USV dynamics, obstacles, disturbances, observations, rewards, and collision shield |
| `dml_matd3/algorithm.py` | Motion-generation (MG) and collision-avoidance (CA) modules, action fusion, module rewards, OU exploration, and TD3 updates |
| `dml_matd3/train.py` | Train DML-MATD3 |
| `dml_matd3/test.py` | Test DML-MATD3; save trajectories and play every test episode |
| `dml_matd3/visualization.py` | Trajectory plots and animation |
| `matd3/train.py` | Train the guided MATD3 baseline |
| `matd3/test.py` | Test the guided MATD3 baseline |

The earlier standalone three-USV demonstration is excluded from this release. Checkpoints and generated results are also excluded.

## Setup

Use Python 3.9 or newer. From the repository root:

```bash
python -m venv .venv
```

Activate the virtual environment according to your shell, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Install the PyTorch build appropriate for your CPU or CUDA setup if the default package is unsuitable.

## Run MATD3

```bash
python -m matd3.train --episodes 100 --sea-state 平静
python -m matd3.test --episodes 5 --no-gui
```

The MATD3 baseline uses independent actors, centralized twin critics, delayed policy updates, and an analytic navigation controller with learned residual actions. It is a **guided MATD3 baseline**, not an unassisted MATD3 implementation. Training writes `best_actor.pt`, `last_actor.pt`, and `training.csv` under `output/matd3_15usv_*`. Testing automatically selects the latest compatible MATD3 checkpoint unless `--checkpoint` is given.

## Run DML-MATD3

```bash
python -m dml_matd3.train --episodes 30 --sea-state 平静
python -m dml_matd3.test --episodes 5
```

DML-MATD3 uses separate MG and CA actors and twin critics. MG processes own state, goal, and sea conditions; CA processes motion and nearby hazards. MG features enter CA layers, and the two proposed actions are blended according to the nearest surface clearance. The implementation includes PFM-inspired module rewards, an environment-normalized energy term, OU exploration, target-policy smoothing, and delayed updates.

If a compatible MATD3 checkpoint exists in `output`, DML training can use it as a base controller. Otherwise it uses the built-in analytic guidance action. The MG and CA networks then learn bounded residual corrections. Use `--teacher-checkpoint PATH` to select a checkpoint or `--no-teacher` to disable guidance. `best_actor.pt` is selected by validation and can represent the initial guided controller when later updates do not improve it; `last_actor.pt` always contains the final trained networks.

The DML test command automatically loads the latest compatible DML checkpoint. It saves `summary.csv` and one `trajectory_XXX.png` per episode under the checkpoint's `test` directory. With a desktop display, it plays **all** test episodes in sequence; each animation window closes after playback. For a headless run or GIF export:

```bash
python -m dml_matd3.test --episodes 5 --no-gui
python -m dml_matd3.test --episodes 5 --no-gui --save-gif
```

Use `--checkpoint PATH` to choose a model, `--seed N` for a different set of scenes, and `--sea-state` to override the checkpoint's sea state. Both algorithms write only to `output/` by default.

## Relationship to the paper

This code implements the main dual-module functions but is **not an exact reproduction of the paper's experiment**. The current environment has 15 USVs, 12 static obstacles, 8 dynamic obstacles, a 1.5 m target radius, a 1 s action interval, and a 250-step limit. The manuscript's principal scenario uses 6 static and 4 dynamic obstacles, a 2 m target radius, a 0.1 s interval, and up to 1,000 steps. Here the policy controls normalized thrust and torque, while the manuscript describes surge velocity and yaw rate actions. The code shares MG/CA parameters across the 15 USVs and uses mean team context in the critics; the manuscript describes per-USV networks. An existing collision shield can also prevent collisions independently of the learned policies. Report `shield_interventions` alongside collision counts when evaluating safety.

Results depend on the environment settings, random seeds, training duration, and whether guidance is enabled. Do not compare the output CSVs directly with the paper's tables without matching those settings.
