# deployment — running the whole stack

| Folder | What |
|---|---|
| `interface/` | ROS 2 package `interface`: `subgoal_splitter` (waypoint → sub-goals on the inflated occupancy grid), `outcome_monitor` (reached / blocked / timeout / fell), `run_logger` (coverage, distance, outcomes → CSV). Pure-Python cores with tests in `test/`; `test/fake_world.py` closes the loop without Isaac. |
| `ros_planner/ARiADNE-ROS-Planner-humble/` | ARiADNE ROS 2 planner (`rl_planner`) with navigator feedback (`/waypoint_outcome` → edge masking + immediate replan). `launch/exploration.launch.py` starts octomap, the planner **with training-matched parameters**, the interface and the logger. |
| `vm_isaac_go2/` | Go2 additions for the Isaac Sim 5.1 framework `vm_isaac` (internal, **not in this repo**): controller, config, `sim_reasan --robot go2`, as an overlay + `install.sh`. `run.sh` expects vm_isaac at `deployment/isaacsim/vm_isaac` or `VM_ISAAC_DIR`. |

Topics: `/way_point` (planner) → splitter → `/navigation_goal` (REASAN nav) → `/navigation_vel_cmd`
→ filter → `/cmd_vel` → Go2 loco. Monitor → `/nav_outcome` → splitter → `/waypoint_outcome` → planner.

`../run.sh deploy` starts everything in order; manual equivalent:

```bash
python $VM_ISAAC_DIR/main.py --set active.family=go2 --set active.version=reasan --set scene.usd_path=...
$VM_ISAAC_DIR/sim_reasan/run_nodes.sh --robot=go2
ros2 launch rl_planner exploration.launch.py reliable_range:=<results/outcome_model.json> cloud_topic:=/lidar/points
```
