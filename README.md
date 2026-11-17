# Project 1: Go2 large-scale RL exploration

Three RL layers on a Unitree Go2, simulation first. **No map prediction** (CogniPlan's GAN is
not used):

```
ARiADNE+ explorer (graph attention + SAC, large-scale)      large-scale-DRL-exploration/
   │  waypoint (sparse graph, up to ~12 m)
   ▼
sub-goal splitter (A* on the inflated occupancy grid, spacing ≤ 0.8·reliable range)   deployment/interface/
   │  /navigation_goal               ▲ /nav_outcome → /waypoint_outcome (reached/blocked/timeout/fell)
   ▼                                 │
REASAN nav → REASAN safety filter → REASAN loco (Go2)      isaaclab_training/
```

Full milestone plan: `../READMEforME/embodied-ai-4-projects-plan.md`, section "Project 1".

## Layout

| Folder | What | Source (copied 2026-11-15; originals untouched) |
|---|---|---|
| `large-scale-DRL-exploration/` | **Explorer training (2D, CPU+GPU).** ARiADNE ground-truth-critic re-implementation: `driver.py` trains, `parameter.py` holds the settings, `maps/` has the dungeon training maps. | `git clone github.com/marmotlab/large-scale-DRL-exploration` @ `94c7f375` |
| `datasets/cogniplan_maps/` | Extra 2D layouts: `maps_train/{room,tunnel,outdoor}` (2000 each) and `maps_eval/` (50 each). These are the held-out evaluation maps. | `nav_expl/CogniPlan_exploration/dataset` (inpainting sets not copied) |
| `isaaclab_training/` | **Locomotion, safety filter and navigation training on Isaac Lab** (REASAN, Go2): `go2_lidar/` tasks and terrain, `rsl_rl/` (REASAN fork), `ray_predictor/`, `scripts/` (train/play for loco, filter, nav), and `logs/rsl_rl/go2_lidar/{loco_1,filter_1,nav_1}` (trained checkpoints and ONNX). | upstream `local_planner/REASAN` @ `655bf4f`, plus Isaac Lab 2.3.2 fixes (below) |
| `deployment/isaacsim/vm_isaac/` | **Isaac Sim 5.1 deployment framework**: `main.py`, `sim/`, `interfaces/` (ROS2 OmniGraph), `configs/`, `policies/` (controller registry), `sensors/` (Mid360 RTX extension), `scenes_usd/` (empty, basic, vmo_6th_floor, studio_36th_floor, theater_stage), `sim_reasan/` (REASAN-as-ROS2-nodes, **currently G1-specific**: template for Go2). | `local_planner/vm_isaac` @ `665daf4` (main) plus local uncommitted edits. `robots_usd/` and the G1 `sim_reasan/checkpoints/` are not copied. |
| `deployment/ros_planner/ARiADNE-ROS-Planner-humble/` | **Runtime explorer as a ROS2 node** (no predictor, 4-d node features, `model/checkpoint.pth`). Publishes `/way_point`, reads `/state_estimation` and the Octomap. | `nav_expl/ref/ARiADNE-ROS-Planner-humble` @ `c41b4c9` |
| `deployment/reference/cogniplan_go2_ros/` | Your thesis Go2 ROS pipeline, kept **as reference for wiring**: `rl_planner/` (path_finder, **path_interpolator**, traversability_node, eval_exploration/eval_metrics, `launch/go2_pipeline.launch.py`), `waypoint_follower/`, `GO2_INTERFACE.md`, run notes. The CogniPlan GAN models were not copied, so it does not run as-is. | `nav_expl/CogniPlan_humble` @ `fb2d7c7` plus uncommitted edits |
| `deployment/reference/reasan_go2_hardware/` | REASAN's real-robot C++ nodes (loco, filter, nav, ray estimation, odom) and ONNX models. These are what `sim_reasan` mirrors. | `local_planner/REASAN/deployment` |
| `tools/thesis_eval/` | Your DRL-vs-frontier comparison scripts. They currently import CogniPlan modules and need porting to `large-scale-DRL-exploration`. | `nav_expl/CogniPlan_exploration` (they were untracked there) |

## Patches applied to `isaaclab_training/` (Isaac Lab 2.3.2 compatibility)

Taken from `REASAN_humanoid` branch `g1-reasan-only` (`510353c`), Go2-relevant files only:
- `scripts/{train,play}_{loco,filter,nav}.py`: the observation API now returns a TensorDict
  (`get_observations()["policy"]`), and the wandb argument is removed.
- `rsl_rl/rsl_rl/runners/on_policy_runner{,_loco}.py`: TensorDict observations, algorithm kwargs
  filtered with `inspect`, TensorBoard instead of wandb.
- `go2_lidar/pyproject.toml`: `requires-python >= 3.10`, so Python 3.11 works.
- **Not** applied: `rsl_rl/modules/__init__.py`. In REASAN_humanoid it aliases
  `ActorCriticRecurrentRay` to the G1 network, which would break Go2.

## Run on the GPU machine (one command)

```bash
# on this machine: pack what git does not carry (checkpoints, scenes, step-4 results)
./run.sh pack                          # -> ../1_project_untracked.tar
# copy: either scp the whole 1_project folder, or git clone + the tar
scp -r 1_project  user@gpu:~/          #  or: git clone ... && scp ../1_project_untracked.tar ...

# on the GPU machine
cd 1_project
tar -xf ../1_project_untracked.tar     # only if you cloned with git
cp run.env.example run.env             # adjust env names / paths if they differ
./run.sh                               # setup → loco → nav → fit → finetune → eval2d → deploy
./run.sh status                        # what is done
```

`./run.sh` skips stages whose outputs already exist (re-run one with `FORCE=1 ./run.sh <stage>`),
so it can be restarted after an interruption. It stops on purpose when the navigator gate fails
(P(reached) < 0.9 at 3–5 m → nav_1 needs indoor fine-tuning first; override with
`IGNORE_NAV_GATE=1`). Logs: `results/logs/`. Outputs:

| Stage | Output |
|---|---|
| `setup` | conda env `env_p1`, ROS deps, `deployment/ros_ws` (colcon) |
| `loco` (step 2) | `results/loco_limits.yaml`, `loco_check.csv` |
| `nav` / `fit` (step 3) | `results/nav_runs.csv`, `outcome_model.json` (+ `reliable_range`), `outcome_fit.png` |
| `finetune` (step 6) | `large-scale-DRL-exploration/model/finetune_navaware/checkpoint.pth`, tensorboard in `train/` |
| `eval2d` (step 6) | `results/navaware_{original,finetuned}*.csv` + printed comparison |
| `deploy` (steps 10–11) | `results/deploy/{original,finetuned}_{timeline.csv,summary.json}` |

Requirements on the GPU machine: Isaac Lab 2.3.2 conda env (cloned into `env_p1`), Isaac Sim 5.1
env for `vm_isaac` (default name `env_reasan`), ROS 2 Humble + `ros-humble-octomap-server`, and a
Go2 USD (Isaac assets server, or `GO2_USD_PATH`). See `run.env.example`.

CPU-only checks (no Isaac): `./run.sh test` (29 unit tests).

## Environment (manual)

Use a **separate conda env** (e.g. `env_p1`, cloned from `isaac_lab`), because this `rsl_rl`
fork and Project 2's G1 fork share a package name. `./run.sh setup` does this:

```bash
conda create -n env_p1 --clone isaac_lab
conda activate env_p1
cd isaaclab_training
pip install -e rsl_rl -e go2_lidar -e ray_predictor
pip install tensorboard "ray[default]" scikit-image matplotlib imageio scipy onnx onnxruntime
```

Explorer fine-tuning: `cd large-scale-DRL-exploration && EXPL_PARAMS=configs/finetune_navaware.json
python driver.py` (parameters are overridden through `EXPL_PARAMS`, which also reaches Ray workers).

## Status (2026-11-18)

Done and tested on CPU: steps 4, 5, 9 (closed loop with `deployment/interface/test/fake_world.py`),
code for steps 2, 3, 6, 7, 8, 10, 11. Written but **not yet run in Isaac**: `loco_check.py`,
`nav_eval.py`, Go2 controller in vm_isaac, `sim_reasan --robot=go2`, the deploy stage.
Step-by-step guide with results so far: `docs/HUONG_DAN_TRIEN_KHAI.md`.

## Git
Own local repo (branch `main`). `large-scale-DRL-exploration/` was imported at upstream commit
94c7f375 (marmotlab); the original upstream `.git` is kept at
`../_archive_upstream_git/large-scale-DRL-exploration.git`. Tag `baseline-upstream` = unmodified
ARiADNE+ code — diff against it to see all P1 changes. Heavy assets (USD scenes, *.pt/*.pth) are
gitignored; see `.gitignore`.
