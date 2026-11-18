# navigation — REASAN on Go2 (Isaac Lab 2.3.2)

Local navigation stack, three RL policies trained in sequence, each frozen for the next:

| Policy | Input | Output | Checkpoint |
|---|---|---|---|
| `loco_1` | proprioception + velocity command (45) | 12 joint targets, 50 Hz | `logs/rsl_rl/go2_lidar/loco_1/` |
| `filter_1` | proprioception + nav command + 180 rays | safe velocity command | `logs/rsl_rl/go2_lidar/filter_1/` |
| `nav_1` | proprioception + goal in body frame + 180 rays | velocity command | `logs/rsl_rl/go2_lidar/nav_1/` |

`*/exported/policy.{onnx,pt}` are the deployable models; `model_*.pt` (not in git) are the
training checkpoints. Install into a dedicated env (the `rsl_rl` fork shares its name with other
projects):

```bash
pip install -e rsl_rl -e go2_lidar -e ray_predictor
python scripts/play_nav.py --load_run nav_1 --confirm          # look at it
```

Measurement scripts used by `../run.sh` (run from this folder):

| Script | Purpose | Output |
|---|---|---|
| `scripts/loco_check.py` | fixed command schedule → tracking error, falls, stop distance | `loco_limits.yaml`, `loco_check.csv` |
| `scripts/nav_eval.py` | nav → filter → loco on walls built from CogniPlan eval maps (`go2_lidar/terrain/occupancy_*.py`) | `nav_runs.csv` |
| `scripts/fit_outcome_model.py` | logistic outcome model + travel-time fit + reliable range (pure numpy) | `outcome_model.json` |

Facts worth knowing (read from the env code, not the cfg): the PD gains used in training are
kp = 35·U(0.9, 1.1), kd = 0.5 (cfg says 25); the nav episode is 15 s; loco was trained with
vx ≥ 0 only.
