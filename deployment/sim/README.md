# sim — Go2 / REASAN additions for vm_isaac

`vm_isaac` (the Isaac Sim 5.1 simulator framework) is internal and **not part of this repository**.
This folder holds only what was added for the Unitree Go2, as an overlay:

| Path (inside vm_isaac) | What |
|---|---|
| `policies/platforms/go2/navigation/controllers/loco.py` | `Go2NavigationLocoPolicy`: REASAN `loco_1` ONNX with LSTM state, name-based joint mapping, training obs/action (45-d, 0.8/0.2 smoothing, hip ×0.5), PD 35/0.5 |
| `policies/assets/go2/navigation/checkpoints/loco_1.onnx` | = `navigation/logs/rsl_rl/go2_lidar/loco_1/exported/policy.onnx` |
| `configs/go2/navigation.yaml` | Go2 profile (`active.family=go2`, `active.version=navigation`), Mid360 at the training mount |
| `sim_reasan/profiles.py`, `sim_reasan/checkpoints/go2/` | `--robot go2` profile: `base` frame, 3 ray rings (0 / 0.1 / 0.2 m), yaw-only rays, Go2 nav/filter ONNX |
| `tests/test_go2_loco.py`, `tests/test_go2_navigation_rays.py` | CPU tests (isaacsim stubbed; ONNX == TorchScript over 20 LSTM steps) |
| `vm_isaac.patch` (**not in git**, comes with `./run.sh pack`) | small edits to existing vm_isaac files: controller registry, `--robot` option in sim_reasan |

```bash
deployment/sim/install.sh /path/to/vm_isaac      # idempotent; ./run.sh setup calls it
cd /path/to/vm_isaac && python main.py --set active.family=go2 --set active.version=navigation
```
