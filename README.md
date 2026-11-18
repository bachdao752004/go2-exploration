# Go2 large-scale RL exploration

A Unitree Go2 explores unknown indoor spaces with three learned layers, simulation first:

```
 exploration/                 deployment/interface/                 navigation/
┌──────────────────┐  /way_point  ┌──────────────────┐ /navigation_goal ┌─────────────────────────┐
│ ARiADNE+ explorer│ ───────────▶ │ sub-goal splitter│ ───────────────▶ │ REASAN nav → safety     │
│ graph attention  │              │ A* on occupancy  │                  │ filter → locomotion     │──▶ Go2
│ + SAC            │ ◀─────────── │ outcome monitor  │ ◀─────────────── │ (Isaac Lab RL policies) │
└──────────────────┘ /waypoint_   └──────────────────┘   /nav_outcome   └─────────────────────────┘
   masks failed edges, outcome      reached / blocked / timeout / fell
   replans immediately
```

- **Global (exploration):** [ARiADNE+](https://github.com/marmotlab/large-scale-DRL-exploration)
  picks the next waypoint on a sparse graph of the known map. It is fine-tuned in a 2D simulator
  where navigation can **fail**, with failure probabilities measured from the real navigator.
- **Interface:** the waypoint (up to ~12 m) is cut into sub-goals the navigator can reliably reach;
  failures are reported back so the explorer masks that edge and replans.
- **Local (navigation):** REASAN Go2 policies trained in Isaac Lab —
  ray-based navigation, a learned safety filter and locomotion.

## Repository layout

| Folder | Contents |
|---|---|
| [`exploration/`](exploration/) | ARiADNE+ explorer: 2D simulator (`env.py`), navigator outcome model (`nav_outcome.py`), SAC training (`driver.py`, configs in `configs/`), evaluation vs frontier baselines (`eval_driver.py`, `baselines.py`), tests |
| [`navigation/`](navigation/) | REASAN for Go2 on Isaac Lab 2.3.2: tasks/terrain (`go2_lidar/`), `rsl_rl/` fork, trained policies (`logs/rsl_rl/go2_lidar/{loco_1,filter_1,nav_1}`), measurement scripts (`scripts/loco_check.py`, `nav_eval.py`, `fit_outcome_model.py`) |
| [`deployment/`](deployment/) | Running the full stack: `interface/` (ROS 2: splitter, monitor, run logger), `exploration_planner/` (ARiADNE ROS 2 planner with navigator feedback, `exploration.launch.py`), `vm_isaac_go2/` (Go2 controller + REASAN nodes for the Isaac Sim framework vm_isaac, which is not included) |
| [`datasets/`](datasets/) | 2D exploration maps (from the CogniPlan dataset): `maps_train/` (6000) and held-out `maps_eval/` (150) |
| [`docs/`](docs/) | Step-by-step guide (Vietnamese) [`HUONG_DAN_TRIEN_KHAI.md`](docs/HUONG_DAN_TRIEN_KHAI.md), draw.io diagrams, figures |
| [`reference/`](reference/) | Earlier code kept for reference only (not used by the pipeline) |
| `run.sh` | One entry point for the whole pipeline |

## Quick start

Requirements: NVIDIA GPU, an Isaac Lab 2.3.2 conda env, an Isaac Sim 5.1 env, ROS 2 Humble with
`ros-humble-octomap-server`, the Isaac Sim framework `vm_isaac` (internal, not in this repo — see
[`deployment/vm_isaac_go2`](deployment/vm_isaac_go2/)), and the files git does not carry (trained checkpoints):

```bash
./run.sh pack                    # on a machine that has them -> ../1_project_untracked.tar
tar -xf 1_project_untracked.tar  # on the GPU machine, inside the clone
```

Then:

```bash
cp run.env.example run.env       # conda env names, paths, scene, durations
./run.sh                         # setup → loco → nav → fit → finetune → eval2d → deploy
./run.sh status                  # what is done
./run.sh <stage>                 # one stage; FORCE=1 to redo it
./run.sh test                    # CPU unit tests, no Isaac needed
```

| Stage | What | Output (`results/`) |
|---|---|---|
| `setup` | conda env `env_p1`, Python/ROS deps, colcon build | `deployment/ros_ws/` |
| `loco` | how well loco_1 tracks velocity commands | `loco_limits.yaml` |
| `nav` | nav_1 driving to thousands of goals on walls built from the exploration maps | `nav_runs.csv` |
| `fit` | outcome model P(reached \| length, clearance, turn) and the reliable range; **stops if the navigator is not reliable at 3–5 m** | `outcome_model.json`, `outcome_fit.png` |
| `finetune` | ARiADNE+ SAC fine-tune with the outcome model (8000 episodes) | `exploration/model/finetune_navaware/` |
| `eval2d` | original vs fine-tuned vs frontier baselines, 150 eval maps | `navaware_*_summary.csv` |
| `deploy` | Go2 in Isaac Sim explores a floor with each explorer checkpoint | `deploy/*_summary.json` |

Stages whose outputs exist are skipped, so `./run.sh` can be restarted. Logs go to `results/logs/`.

## Results so far

2D exploration on the 150 held-out exploration maps, ideal navigation (every waypoint is reached):

| Waypoint choice | Completed | Travel (m) | to 90 % coverage (m) | to 99 % (m) |
|---|---|---|---|---|
| ARiADNE+ (argmax) | 97.3 % | 362 | 260 | 308 |
| **ARiADNE+ + loop guard** | 100 % | **322** | 261 | 310 |
| nearest frontier | 100 % | 358 | 271 | 330 |
| utility frontier | 100 % | 352 | **245** | **305** |

![coverage vs distance](docs/figures/explorer_baseline_coverage.png)

The plain policy can oscillate between two nodes when the remaining frontiers are beyond its
~40 m view; a loop guard (as in the ARiADNE ROS planner) fixes it, so it is enabled at deployment.

## Status

- Done and tested on CPU: 2D baseline, outcome-model environment, interface (closed loop against a
  fake 2D world: `deployment/interface/test/fake_world.py`), fine-tuning pipeline.
- Written, **not yet run in Isaac**: loco/nav measurements, the Go2 controller in `vm_isaac`,
  `sim_reasan --robot=go2`, the deploy stage.

## Provenance

| Folder | Source |
|---|---|
| `exploration/` | [marmotlab/large-scale-DRL-exploration](https://github.com/marmotlab/large-scale-DRL-exploration) @ `94c7f375`; git tag `baseline-upstream` is the unmodified import (`git diff baseline-upstream -- exploration`) |
| `navigation/` | REASAN Go2 training code, with Isaac Lab 2.3.2 fixes: TensorDict observations in `scripts/` and the `rsl_rl` runners, TensorBoard instead of wandb, `requires-python >= 3.10` |
| `deployment/exploration_planner/` | ARiADNE ROS 2 planner (humble) |
| `deployment/vm_isaac_go2/` | Go2 additions for the internal Isaac Sim framework `vm_isaac` (not included) |
| `datasets/` | CogniPlan exploration dataset |
