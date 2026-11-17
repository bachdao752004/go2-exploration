# Project 1: Go2 large-scale RL exploration

Three RL layers on a Unitree Go2, simulation first. **No map prediction** (CogniPlan's GAN is
not used):

```
ARiADNE+ explorer (graph attention + SAC, large-scale)      large-scale-DRL-exploration/
   │  waypoint (sparse graph, up to ~12 m)
   ▼
sub-goal splitter (A* on dense 2 m graph, spacing ≤ navigator reliable range)   [to build]
   │  body-frame goal                ▲ reached / blocked / timeout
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

## Environment

Use a **separate conda env** (e.g. `env_p1`, cloned from `isaac_lab`), because this `rsl_rl`
fork and Project 2's G1 fork share a package name:

```bash
conda create -n env_p1 --clone isaac_lab
conda activate env_p1
cd isaaclab_training
pip install -e rsl_rl -e go2_lidar -e ray_predictor
python scripts/play_loco.py --load_run loco_1   # smoke test (Go2, Isaac Lab)
```

Explorer training (`large-scale-DRL-exploration`): any Python with torch, plus
`pip install scikit-image matplotlib ray tensorboard`, then `python driver.py`. About 8 GB VRAM
and 20 GB RAM by default.

## Known gaps (next work)

1. **Map format.** `large-scale-DRL-exploration/env.py` reads 640×480 dungeon maps and applies
   `block_reduce(..., 2)`. The CogniPlan maps are already 250×250 at 0.4 m with the same values
   (free 255, unknown 127, start marker 208), so skip the downsampling when loading them.
2. **No Go2 in vm_isaac yet.**
   - Add `configs/go2/...` and a `Go2REASANLocoPolicy` controller.
   - Use **Isaac Lab's `UNITREE_GO2_CFG` USD** (the asset REASAN trained on), not the unitree_ros
     URDF.
   - Adapt `sim_reasan` from G1 to Go2:
     - base frame
     - Go2 measure-ray pattern (3 layers)
     - filter and nav observation layouts from `go2_filter_env.py` / `go2_nav_env.py`
3. **Sub-goal splitter and outcome feedback** between the explorer and the REASAN navigator.
   `reference/cogniplan_go2_ros/rl_planner/path_interpolator.py` is a starting point.
4. **Ported frontier baselines** (`tools/thesis_eval`) on the large-scale code.
5. Measurements before any training: Go2 loco limits (fixed commands), then the navigator's
   reliable-range curve.

## Git
Own local repo (branch `main`). `large-scale-DRL-exploration/` was imported at upstream commit
94c7f375 (marmotlab); the original upstream `.git` is kept at
`../_archive_upstream_git/large-scale-DRL-exploration.git`. Tag `baseline-upstream` = unmodified
ARiADNE+ code — diff against it to see all P1 changes. Heavy assets (USD scenes, *.pt/*.pth) are
gitignored; see `.gitignore`.
