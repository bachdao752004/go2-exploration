# Go2 large-scale RL exploration

A Unitree Go2 explores unknown indoor, garage, forest and tunnel maps with three learned layers. The full
stack runs closed-loop in Gazebo, without a GPU: 48 runs, all reaching 95 % of the reachable map
([results](#gazebo-closed-loop)).

![indoor full map, spawn 2, 25x](docs/figures/gazebo_indoor_fullmap.gif)

```
┌────────────────────────────────────────────────────────────────────────────────────────────┐
│ Gazebo Classic + rl_sar                                                                    │
│ Unitree Go2: 16-beam LiDAR, ground-truth /odom   ◀── joint targets ──   loco_1 [RL]        │
└───────┬────────────────────────────────────────────────────────────────────────────────────┘
        │ /velodyne_points                                                     ▲ /cmd_vel_loco
        ▼                                                                      │
┌──────────────────────────────┐                                  ┌────────────┴─────────────┐
│ cloud_relay                  ├─ /lidar/points ──┐               │ cmd_gate                 │
│ drops hits on the robot body │                  │               │ zero until ready, clamp  │
└───────┬──────────────────────┘                  │               └──────────────────────────┘
        │ /lidar/points                           │                            ▲ /cmd_vel
        ▼                                         ▼                            │
┌──────────────────────────────┐        ┌──────────────────┐      ┌────────────┴─────────────┐
│ OctoMap                      │        │ ray estimation   ├─────▶│ REASAN filter [RL]       │
│ 2-D occupancy map            │        │ nearby obstacles │      │ collision avoidance      │
└───────┬──────────────────────┘        └─────────┬────────┘      └──────────────────────────┘
        │ /projected_map                          │        /navigation_vel_cmd ▲
        ▼                                         │                            │
┌──────────────────────────────┐  /estimated_rays │               ┌────────────┴─────────────┐
│ ARiADNE+ explorer [RL]       │                  └──────────────▶│ REASAN nav [RL]          │
│ graph of nodes and frontiers │                                  │ goal → velocity command  │
│ attention policy → waypoint  │                                  └──────────────────────────┘
│ stuck? → frontier fallback   │                                               ▲
└───────┬──────────────────────┘                                               │
        │ /way_point        ▲ /waypoint_outcome                                │
        ▼                   │                                                  │
┌───────────────────────────┴──┐                                               │
│ sub-goal splitter            ├──────── /navigation_goal ─────────────────────┘
│ A* cut, or waypoint as is    │
└───────┬──────────────────────┘
        │ /navigation_goal  ▲ /nav_outcome
        ▼                   │
┌───────────────────────────┴──┐
│ outcome monitor              │
│ reached/blocked/timeout/fell │
└──────────────────────────────┘
```

[RL]: learned policies. The explorer, navigator and monitor also read the robot's pose from
`/odom` (not drawn).

- **Global (exploration):** [ARiADNE+](https://github.com/marmotlab/large-scale-DRL-exploration)
  picks the next waypoint on a sparse graph of the known map. It can be fine-tuned in a 2D simulator
  where navigation can **fail**, with failure probabilities measured from the trained navigator. The Gazebo
  runs use the original checkpoint, because the fine-tuned one was worse in 2D.
- **Interface:** the waypoint (up to ~12 m) is cut into sub-goals the navigator can reliably reach;
  failures are reported back so the explorer masks that edge and replans. The Gazebo runs below use the
  direct mode (`GZ_DIRECT_NAV=1`): waypoints go to the navigator as they are, without the A* cut.
- **Local (navigation):** REASAN Go2 policies trained in Isaac Lab —
  ray-based navigation, a learned safety filter and locomotion.

## When the policy gets stuck

ARiADNE+ chooses every waypoint as long as the map keeps growing. The fallback steps in only in two cases: no graph
node sees a frontier any more, or the known area has stopped growing. It drives to the nearest reachable frontier
and hands control back.

```
planning step
 │
 ▼
Does any graph node see a frontier?
 ├─ yes ─▶ Did the known area grow by 1 % or more over the last 300 s?
 │          ├─ yes ─▶ POLICY picks the next waypoint
 │          └─ no: stalled ──────────────┐
 └─ no, even at threshold 0 ─────────────┤
                                         ▼
                      Is a reachable frontier left on the map?
                       ├─ yes ─▶ FALLBACK drives to the nearest one by path length,
                       │         in waypoints of at most 3.2 m
                       │          ├─ reached, blocked, timeout, 60 s without progress
                       │          │     ─▶ never choose it again ─▶ next planning step
                       │          └─ robot fell, planning error
                       │                ─▶ keep it as a candidate ─▶ next planning step
                       └─ no ──▶ stalled: back to the POLICY
                                 no node sees a frontier: Exploration Completed
```

Used in 4 of the 48 runs. The rules and their reasons: [`deployment/gazebo`](deployment/gazebo/#explorer-safeguards).

## Repository layout

| Folder | Contents |
|---|---|
| [`exploration/`](exploration/) | ARiADNE+ explorer: 2D simulator (`env.py`), navigator outcome model (`nav_outcome.py`), SAC training (`driver.py`, configs in `configs/`), evaluation vs frontier baselines (`eval_driver.py`, `baselines.py`), `download_maps.sh` (the 2D maps, not in git: 6000 training, 150 held out), tests |
| [`navigation/`](navigation/) | REASAN for Go2 on Isaac Lab 2.3.2: tasks/terrain (`go2_lidar/`), `rsl_rl/` fork, trained policies (`logs/rsl_rl/go2_lidar/{loco_1,filter_1,nav_1}`), measurement scripts (`scripts/loco_check.py`, `nav_eval.py`, `fit_outcome_model.py`) |
| [`deployment/`](deployment/) | Running the full stack: `interface/` (ROS 2: splitter, monitor, run logger), `exploration_planner/` (ARiADNE ROS 2 planner with navigator feedback, `exploration.launch.py`), `gazebo/` (the closed loop in Gazebo: worlds, ground truth, recorders, campaigns), `sim/` (Go2 controller + REASAN nodes for the Isaac Sim framework vm_isaac, which is not included) |
| [`docs/`](docs/) | Step-by-step guide (Vietnamese) [`HUONG_DAN_TRIEN_KHAI.md`](docs/HUONG_DAN_TRIEN_KHAI.md), draw.io diagrams, figures |
| `run.sh` | One entry point for the whole pipeline |

## Quick start: Gazebo (no GPU)

Requirements: Ubuntu 22.04, ROS 2 Humble with `ros-humble-octomap-server`, Gazebo Classic, a built
[rl_sar](https://github.com/fan-ziqi/rl_sar), the built CMU
[autonomous exploration environment](https://github.com/HongbiaoZ/autonomous_exploration_development_environment),
and a conda env with torch for the planner. Two things are not in git: the trained checkpoints and the
`sim_reasan` ROS nodes that run the REASAN policies (internal, see [`deployment/sim`](deployment/sim/)).
**Without them the Gazebo loop does not start.**

```bash
cp run.env.example run.env                                   # RL_SAR_DIR, CMU_ENV_DIR, ROS_CONDA_ENV
GZ_WORLD=indoor_bounded.world GZ_SPAWN="-0.07 45.82 0.51" ./run.sh gazebo    # one run
```

All 48 runs, the command, the outputs and the videos: [`deployment/gazebo`](deployment/gazebo/).

## Quick start: training and Isaac pipeline

Requirements: NVIDIA GPU, an Isaac Lab 2.3.2 conda env, an Isaac Sim 5.1 env, ROS 2 Humble with
`ros-humble-octomap-server`, the Isaac Sim framework `vm_isaac` (internal, not in this repo — see
[`deployment/sim`](deployment/sim/)), and the files git does not carry (trained checkpoints):

```bash
./run.sh pack                    # on a machine that has them -> ../go2_exploration_untracked.tar
tar -xf go2_exploration_untracked.tar  # on the GPU machine, inside the clone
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

## Results

### Gazebo, closed loop

ARiADNE+ (original checkpoint) + REASAN nav, filter and loco_1, in 16 worlds: three bounded regions and the
full map of each scene, three spawns each (far end / opposite end / middle, one rule for all worlds). A run
stops at an explored rate (ER) of 0.95 against the ground-truth free space, or after 3600 s of simulated
exploration. One configuration for all worlds. All 48 runs reached 0.95.

| Scene | Region | Time to ER 0.95, spawn 1 / 2 / 3 (s, sim) | Mean travel (m) |
|---|---|---|---|
| Garage | bounded | 79 / 126 / 110 | 183 |
| | bounded2 | 75 / 125 / 117 | 184 |
| | bounded3 | 104 / 152 / 156 | 244 |
| | **full map** | 255 / 359 / 326 | 545 |
| Forest | bounded | 204 / 181 / 204 | 340 |
| | bounded2 | 254 / 224 / 203 | 390 |
| | bounded3 | 262 / 229 / 238 | 420 |
| | **full map** | 694 / 682 / 776 | 1244 |
| Indoor | bounded | 111 / 112 / 116 | 219 |
| | bounded2 | 218 / 356 / 357 | 584 |
| | bounded3 | 92 / 129 / 112 | 201 |
| | **full map** | 971 / 468 / **3439** | 3079 |
| Tunnel | bounded | 495 / 667 / 662 | 1150 |
| | bounded2 | 413 / 462 / 571 | 908 |
| | bounded3 | 751 / 726 / 542 | 1297 |
| | **full map** | 2394 / 2675 / 2200 | 4645 |

![full maps at the end of a run](docs/figures/gazebo_fullmaps.png)

How to read these numbers:

- **No baseline yet.** Only ARiADNE+ has run in Gazebo, so the table shows that the stack works, not that the
  learned explorer beats a frontier method. That comparison exists only in 2D (below).
- **4 of the 48 runs needed the frontier fallback**, which takes over when the policy is stuck: indoor full map
  spawns 1 and 3, indoor bounded3 spawn 1, tunnel full map spawn 2. In indoor full map spawn 3 the policy stalled
  at ER 0.80 and the fallback opened the last wing, so its 3439 s mostly reflects the 300 s stall window.
- **5 runs had one fall each.** In three the robot was set upright in place and went on (`GZ_FALL_RECOVERY`); the
  other two ended, at their target, before the recovery.
- Localization is ground truth, and there is one run per spawn.
- Indoor full map spawn 3 was rerun after two fixes (a planner crash; the fallback giving up on frontiers
  during a fall). The other 47 runs predate them.

### 2D explorer benchmark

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

With the navigator outcome model in the loop, the first fine-tuned checkpoint travels **343 m** against 325 m for
the original, so the original is the one deployed. The refitted model and its config
(`exploration/configs/finetune_navaware_v2.json`) have not been trained yet.

## Status

- **Done:** the closed loop in Gazebo (48 runs), the 2D baselines, loco/nav measurements in Isaac Lab (6000
  navigation runs, 98.9 % reached), the outcome model and a first fine-tune.
- **Next:** the utility-frontier explorer in the same Gazebo stack, spawns and settings.
- **Future work:** the closed loop in Isaac Sim (the code in `deployment/sim/` and the `deploy` stage is written
  but has not been run), then the real robot.

## Provenance

| Folder | Source |
|---|---|
| `exploration/` | [marmotlab/large-scale-DRL-exploration](https://github.com/marmotlab/large-scale-DRL-exploration) @ `94c7f375`; git tag `baseline-upstream` is the unmodified import (`git diff baseline-upstream -- exploration`) |
| `navigation/` | REASAN Go2 training code, with Isaac Lab 2.3.2 fixes: TensorDict observations in `scripts/` and the `rsl_rl` runners, TensorBoard instead of wandb, `requires-python >= 3.10` |
| `deployment/exploration_planner/` | [ARiADNE ROS 2 planner](https://github.com/marmotlab/ARiADNE-ROS-Planner) (humble) |
| `deployment/gazebo/rl_sar/` | patches and worlds for [rl_sar](https://github.com/fan-ziqi/rl_sar); the worlds are cut from the CMU [autonomous exploration environment](https://github.com/HongbiaoZ/autonomous_exploration_development_environment) |
| `deployment/sim/` | Go2 additions for the internal Isaac Sim framework `vm_isaac` (not included) |
| 2D maps (`exploration/download_maps.sh`) | [CogniPlan](https://github.com/marmotlab/CogniPlan) exploration dataset |
