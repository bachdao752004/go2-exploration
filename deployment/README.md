# deployment — running the whole stack

| Folder | What |
|---|---|
| `interface/` | ROS 2 package `interface`: `subgoal_splitter` (waypoint → sub-goals on the inflated occupancy grid), `outcome_monitor` (reached / blocked / timeout / fell), `run_logger` (coverage, distance, outcomes → CSV). Pure-Python cores with tests in `test/`; `test/fake_world.py` closes the loop without Isaac. |
| `exploration_planner/` | ARiADNE ROS 2 planner (`rl_planner`) with navigator feedback (`/waypoint_outcome` → edge masking + immediate replan). `launch/exploration.launch.py` starts octomap, the planner **with training-matched parameters**, the interface and the logger. |
| `sim/` | Go2 additions for the Isaac Sim 5.1 framework `vm_isaac` (internal, **not in this repo**): controller, config, `sim_reasan --robot go2`, as an overlay + `install.sh`. `run.sh` expects vm_isaac at `sim/isaac_sim/` (git-ignored) or `SIM_DIR`. |
| `gazebo/` | **The platform the results come from.** The same closed loop in Gazebo without a GPU: rl_sar Go2 running REASAN `loco_1` + `sim_reasan` + interface + ARiADNE+. ROS 2 package `gazebo_bridge` (LiDAR body filter, velocity gate, FSM bring-up, recorders), worlds, ground truth, campaigns and an rl_sar overlay. `../run.sh gazebo`, see `gazebo/README.md`. |

`exploration.launch.py interface:=false` runs the planner without splitter / monitor, for a local
planner that consumes `/way_point` itself (e.g. the CMU `vehicle_simulator`).

Topics: `/way_point` (planner) → splitter → `/navigation_goal` (REASAN nav) → `/navigation_vel_cmd`
→ filter → `/cmd_vel` → Go2 loco. Monitor → `/nav_outcome` → splitter → `/waypoint_outcome` → planner.

`../run.sh deploy` starts everything in Isaac Sim (written, not run yet); manual equivalent:

```bash
python sim/isaac_sim/main.py --set active.family=go2 --set active.version=navigation --set scene.usd_path=...
sim/isaac_sim/sim_reasan/run_nodes.sh --robot=go2
ros2 launch rl_planner exploration.launch.py reliable_range:=<results/outcome_model.json> cloud_topic:=/lidar/points
```
