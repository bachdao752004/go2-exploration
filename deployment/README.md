# deployment — running the whole stack

| Folder | What |
|---|---|
| `interface/` | ROS 2 package `interface`: `subgoal_splitter` (waypoint → sub-goals on the inflated occupancy grid), `outcome_monitor` (reached / blocked / timeout / fell), `run_logger` (coverage, distance, outcomes → CSV). Pure-Python cores with tests in `test/`; `test/fake_world.py` closes the loop without Isaac. |
| `ros_planner/ARiADNE-ROS-Planner-humble/` | ARiADNE ROS 2 planner (`rl_planner`) with navigator feedback (`/waypoint_outcome` → edge masking + immediate replan). `launch/exploration.launch.py` starts octomap, the planner **with training-matched parameters**, the interface and the logger. |
| `isaacsim/vm_isaac/` | Isaac Sim 5.1: Go2 profile (`configs/go2/reasan.yaml`, controller `policies/platforms/go2/reasan/`), REASAN nodes `sim_reasan/` (`run_nodes.sh --robot=go2`). |

Topics: `/way_point` (planner) → splitter → `/navigation_goal` (REASAN nav) → `/navigation_vel_cmd`
→ filter → `/cmd_vel` → Go2 loco. Monitor → `/nav_outcome` → splitter → `/waypoint_outcome` → planner.

`../run.sh deploy` starts everything in order; manual equivalent:

```bash
python isaacsim/vm_isaac/main.py --set active.family=go2 --set active.version=reasan --set scene.usd_path=...
isaacsim/vm_isaac/sim_reasan/run_nodes.sh --robot=go2
ros2 launch rl_planner exploration.launch.py reliable_range:=<results/outcome_model.json> cloud_topic:=/lidar/points
```
