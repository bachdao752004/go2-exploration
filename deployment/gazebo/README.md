# gazebo — the closed loop in Gazebo (no GPU)

The [rl_sar](https://github.com/fan-ziqi/rl_sar) Go2 in Gazebo Classic, walking with REASAN's `loco_1`, under the
same explorer, navigator and safety filter as the Isaac Sim deployment. Results: [main README](../../README.md#gazebo-closed-loop).

```
ARiADNE+ /way_point -> splitter (or as is, GZ_DIRECT_NAV=1) -> /navigation_goal -> REASAN nav -> filter -> /cmd_vel
  -> cmd_gate (zero until ready, clamp) -> /cmd_vel_loco -> rl_sim (REASAN loco_1) -> Go2 in Gazebo
Gazebo /velodyne_points -> cloud_relay (drop body hits) -> /lidar/points -> REASAN rays + octomap
go2_bringup: /joy A -> RB+DPadUp -> X  (Passive -> GetUp -> RL locomotion -> navigation mode)
TF: map -> world (static) -> base (rl_sar odom_tf_broadcaster, p3d ground truth) -> lidar_link
```

| Path | What |
|---|---|
| `gazebo_bridge/` | ROS 2 package: `cloud_relay`, `cmd_gate` (clamp + rate limit), `go2_bringup`, `path_recorder` and `video_recorder` (figures and video, see below), `sync_videos.py`, `launch/gazebo_stack.launch.py`. Pure-Python cores with CPU tests in `test/` |
| `gt/` | Ground-truth free-space grids per world (`gt_<world>.npz`, from go2_path_viz) + `make_gt_grid.py`; used for the explored rate. `fix_forest_world.py`: CMU `forest.world` -> `forest_full.world` with the forest scene fixes below (gravity, physics, friction, trunk-only oaks). `make_region.py`: cuts a bounded region (world + GT grid + spawn) from a full map: box + seed, `seal` (wall slabs across corridors leaving the region; indoor, tunnel) or `fence` (four walls on the box, `--prune` models outside; forest). It regenerates `forest_bounded` exactly (same 102 models, same GT) |
| `pyhooks/sitecustomize.py` | Makes ONNX Runtime single-threaded and non-spinning in the sim_reasan nodes (defaults burned ~3 cores per 50 Hz policy) |
| `install.sh` | Applies the overlay below to an rl_sar checkout (idempotent) |
| `rl_sar/rl_sar.patch` | rl_sim `/cmd_vel` deadman + deadband, optional `action_smoothing`, policy chosen by `RL_SAR_GO2_POLICY` (default himloco); `gazebo.launch.py` (joy_node, odom TF, xacro without comments), HIMLoco `commands_scale`. **Rebuild rl_sar after applying** (`install.sh` refuses to continue with an older `rl_sim`) |
| `rl_sar/files/policy/go2/reasan_loco1/config.yaml` | REASAN `loco_1` as an rl_sar policy (obs order, joint mapping to FR/FL/RR/RL, PD 35/0.5, action scale, smoothing 0.8); `install.sh` copies `navigation/.../loco_1/exported/policy.pt` next to it |
| `rl_sar/rl_sar_zoo.patch` | Go2 description: `lidar_link` + 16-beam ray sensor on `/velodyne_points` (min range **0.3 m**), p3d `/odom` |
| `rl_sar/files/` | `odom_tf_broadcaster.py`, `xacro_strip_xml_comments.py`, bounded / eval worlds. `forest_bounded.world`: gravity -9.81 (the CMU forest has 0 0 0 for its kinematic vehicle, so the Go2 floated at the spawn pose) and only the models inside the bound walls (real-time factor 0.047 -> 0.14); the same ODE solver block and ground friction (mu 100 / 50, `ground_plane`) as `indoor_bounded` / `tunnel_bounded` (with the default 50-iteration solver and grass mu 0.5, loco_1 flipped at RL entry in 4/6 bring-ups vs 1/16 indoor); oak trees collide with a trunk cylinder (r 0.4 m, 2 m) plus their crown submesh only: the bark mesh roots reach 1.8 m out below 0.45 m, where neither the octomap band nor the REASAN rays (~0.25-0.55 m above ground) see them, and loco_1 tripped on them (falls after 95 m at vx 2.5 and 187 m at vx 1.2). Visuals are unchanged; the ground-truth grid (obstacles 0.45-2.0 m) is unaffected. The CMU `forest.world` still has zero gravity |

Mapping: `gazebo_stack.launch.py` runs octomap with the go2_path_viz settings except
`occupancy_max_z` 1.2 m (rl_planner's default) instead of 6.0: with 6.0 the forest tree crowns (from
~1.2 m) were projected as obstacles over a third of the walkable area, and rays passing over tunnel
walls marked rock as free.

## Explorer safeguards

The policy chooses the waypoints. Two fallbacks act only when it has stopped making progress, and give control
back as soon as they can:

```mermaid
flowchart TD
    A[planning step] --> B{"does any graph node<br/>see a frontier?"}
    B -- "no, even at threshold 0" --> F
    B -- yes --> C{"known area grew by less than 1 %<br/>over the last 300 s?"}
    C -- no --> P[policy picks the next waypoint]
    C -- "yes: stalled" --> F{"reachable frontier left<br/>on the map?"}
    F -- "yes: nearest by path length" --> T["drive there in waypoints<br/>of at most 3.2 m"]
    F -- "no, stalled" --> P
    F -- "no, nothing in sight" --> D[Exploration Completed]
    T -- "reached, blocked, timeout or<br/>60 s without progress" --> G["do not choose<br/>this frontier again"] --> A
    T -- "robot fell or planning error" --> A
```

Used in 4 of the 48 runs of `campaign_spawns.txt`: stall fallback in indoor_fullmap spawn 1 (13 trips) and
spawn 3 (53), tunnel_fullmap spawn 2 (21); frontier fallback in indoor_bounded3 spawn 1 (42).

A trip that ends because the robot fell does not count against its frontier. While the robot lies on the ground
every waypoint comes back `fell` at once; in indoor_fullmap spawn 3 that burnt six frontiers in 2 s, among them
the only door to the unexplored east wing, and ER stayed at 0.80.

An exception in one planning step (e.g. a graph lookup that finds no node) is logged with its traceback and
the planner replans from the next map; after `max_step_failures` (25) in a row it exits. The launch then shuts
down, `run.sh` returns 3 and `campaign.sh` retries the run, instead of recording a robot standing still.

Known weaknesses: the stall test uses the known area, which also grows from see-through walls outside the ground
truth, so it can fire late; and the nearest frontier may be one of those unreachable specks.

Details and the runs that motivated each rule:

Explorer: holding a waypoint (save mode, the A-B-A-B oscillation hold) ends on reach, on a navigator
`reached` event for a target within 2.5 m of it, or after 60 s sim without 0.5 m progress
(`rl_planner/waypoint_wait.py`). The splitter keeps its target when a new waypoint comes within 2 m of it,
so it could report `reached` and stop just over the planner's 2 m threshold while the planner waited
silently: in indoor_bounded2 the robot stood still from 81 s sim on.

Explorer, frontier fallback (`rl_planner/frontier_fallback.py`, parameter `frontier_fallback`, on):
before reporting `Exploration Completed`, the planner looks for a frontier on the map that the robot
can reach through known free space with `robot_radius` clearance. It must have more than MIN_UTILITY
frontier cells within NODE_RESOLUTION, the amount a graph node would need. If there is one, the planner
sends the nearest such frontier (by path length) as a save-mode waypoint. A frontier still there after
the robot went to it, or one it could not reach (other than because it fell), is not chosen again, so the run still ends. Campaign 19
needed this: with spawns at the dead end of a ~2 m corridor (indoor_bounded3, tunnel_bounded3), the
graph node at the corridor turn was removed once the map showed its cell as wall. No remaining node had
line of sight to the frontier there, even at threshold 0, and the planner stopped at ER 0.08 / 0.05.
It only acts where the planner would otherwise stop, which none of the other runs reached.
The goal goes out as waypoints along the path, each at most 3.2 m (the splitter's sub-goal spacing) from
the previous one and in straight line of sight of it, so it also works with `direct_nav`.

Explorer, stall fallback (`rl_planner/stagnation.py`, launch argument `stall_window_s`, default 300,
`GZ_STALL_S` in run.sh, 0 = off). If the known area of the planner's map (free + occupied cells) grows
by less than 1 % of itself over 300 s of sim time, the frontier fallback above takes over from the
policy, one nearest reachable frontier after another. Control goes back to the policy as soon as the
area grows again. If no frontier is left to try, the policy gets another full 300 s. Why it is needed:
in indoor_fullmap (campaign 32) ER stayed at 0.80 from ~600 s to 1170 s. The robot looped between a
corridor and a room, drawn to wall specks that never resolve, and never chose the east-wing door
frontier. Utility never reached 0, so the fallback before completion never ran. The window is meant
for a stuck policy, not a slow one. In the campaign 26-28 runs the longest stall the policy got out of
by itself was 256 s (tunnel_bounded); healthy runs stalled for at most 68 s. Replayed on those 16 runs,
the trigger fires only in indoor_fullmap, at ~800 s. Offline on that run's map at the stall, the chained
trips reach the east-wing door on the 7th trip, after ~290 m.

Explorer, revisited frontiers (`rl_planner/revisit_frontier.py`, launch argument `frontier_revisit_n`,
default 3, 0 = off). A frontier voxel is dropped after the robot has come within 2 m of it, with a clear
2-D line of sight, 3 separate times without it resolving. The robot must go beyond 4 m between visits.
These are frontiers no reachable pose resolves: cells along walls the occupancy band misses, and the
edges of see-through fans behind window gaps or hollow tunnel blocks. In indoor_fullmap ER stayed at
0.805 for ~1100 s sim while the robot circled three such fans outside the GT, and the east wing was
never entered. An offline check on the campaign 19-25 frame snapshots found the rule would have fired
in indoor_bounded2, tunnel_bounded, tunnel_bounded3 and both indoor/tunnel full maps, and in none of
the garage or forest runs.

Explorer, reachable frontiers (`rl_planner/reachable_frontier.py`, launch argument `frontier_reachable`,
`GZ_REACHABLE=1` in run.sh, off by default; runs get a `_reach` suffix). At each planning step, frontiers
farther than 1.6 m from the free space the robot can reach with `robot_radius` clearance are ignored.
This uses the same clearance rule the sub-goal splitter plans with. Why it is needed: the graph's
straight-line edge check ignores the robot's width, so a see-through fan joined to a corridor by a 1-2
cell gap becomes part of the graph. In indoor_fullmap, 14 of 22 graph nodes sat inside the west fan, and
their utility kept ER at ~0.8. On that snapshot the filter drops the fan frontiers and keeps the
east-wing door frontier. Offline on the 16 campaign runs it drops 0-25% of frontier samples outside
indoor and 44-60% in indoor maps. It is recomputed every step, so nothing is dropped for good.

Explorer, experimental and off by default: `rl_planner/stale_frontier.py` (launch argument
`stale_frontier_s`, 0 = off) ignores a frontier voxel that stays in 2-D line of sight within
0.5 x sensor range for that many sim seconds without resolving. Motivation: some tunnel blocks are hollow
thin-walled meshes the 16-beam LiDAR partly sees through, so the map gets fans of free cells inside rock
whose edges stay frontier. In the one tunnel run it was tried on (10 s) it never fired: those frontiers
were never within 8 m and in line of sight of the robot, while graph nodes kept counting them as utility.

The REASAN nodes are `sim_reasan` from vm_isaac (`SIM_DIR`, internal, not in this repo), run
unchanged with `--robot=go2`. They hard-code their topics and cannot take `--ros-args`, which is why
the bridge relays topics and `run.sh` switches them to sim time with `ros2 param set`.

## Run

```bash
# run.env (or environment)
RL_SAR_DIR=/path/to/rl_sar                                   # built: install/setup.bash
CMU_ENV_DIR=/path/to/autonomous_exploration_development_environment   # built; for indoor/forest/... worlds

./run.sh gazebo                                              # earth.world, exploration
GZ_GOAL="3 0" ./run.sh gazebo                                # single REASAN goal, no explorer
GZ_WORLD=indoor_bounded.world GZ_GUI=true ./run.sh gazebo    # CMU indoor, watch it
```

`./run.sh gazebo` applies the overlay, builds the workspace, starts Gazebo, rl_sim (in a
pseudo-terminal: it reads the keyboard), the REASAN nodes, then `gazebo_stack.launch.py`, waits
for `/loco_ready`, and explores until the first of: `GZ_SIM_BUDGET` (600) sim seconds of exploration,
explored rate `GZ_ER_TARGET` (0.90), the planner reporting completion, a fall (unless `GZ_FALL_RECOVERY=n` sets
the robot upright in place, up to n times), or the `GZ_DURATION` wall cap (7200 s). Exploration time is sim time from the explorer's first waypoint, so runs are comparable
whatever the real-time factor. With a ground-truth grid the recorder writes `er_timeline.csv` and puts
benchmark numbers in `recorder_summary.json`: `t_to_er` (sim s to reach ER 0.50 / 0.80 / 0.90) and
`er_at_s` (ER after 60 / 120 / 300 / 600 s; null when the run stopped earlier).
Results: `results/gazebo/<world>_<variant>_{timeline.csv,summary.json}` (run_logger) or
`results/gazebo/<world>_goal.json`. Progress of the stage itself: `results/logs/run.log`;
component logs: `results/logs/gazebo_<name>_*.log`.

**Figures** (`path_recorder`, same as go2_path_viz): `results/gazebo/<name>/`
- `frame_NNNN.png` every 20 s (wall): `/projected_map`, trajectory, explorer waypoint, REASAN
  sub-goal and the splitter's sub-goal path, graph nodes, frontiers
- `path_final.png`, `path_progress.gif` (written when the run stops; run.sh stops the recorder first
  and waits for it), `trajectory.csv` (sim and wall time, travel distance)
- `er.txt`: explored rate against `gt/gt_<world>.npz` when that file exists (e.g. `indoor_bounded`)
- the view is the bounded region (GT box + 4 m, outlined in green), the legend sits right of the map;
  each frame leaves `frame_NNNN.npz` (map + overlays), so frames can be redrawn after a change to the
  drawing: `cd deployment/gazebo/gazebo_bridge && python3 -m gazebo_bridge.rerender_frames <run_dir> <gt.npz>`

Load on a laptop CPU (measured, 8 threads): gzserver ~1 core, rl_sim 0.4–1, cloud_relay ~0.3–0.7,
REASAN nodes ~0.3 together. Everything runs at `nice 10` (`GZ_NICE`).

Suggested order: `GZ_GOAL="3 0"` on `earth.world` (the Go2 stands up, walks, stops at the goal) ->
same goal next to an obstacle (`/estimated_rays` sees it, the filter intervenes) ->
`indoor_bounded.world` exploration.

## Campaign and video

- `deployment/gazebo/campaign.sh [entries.txt]` runs `./run.sh gazebo` for a list of
  `<world> <loco> <sim_budget_s>` entries one after the other (default: indoor / tunnel / forest
  bounded with loco_1, 3600 s sim each), stops each at `CAMPAIGN_ER_TARGET` (0.95), retries a failed
  run up to `CAMPAIGN_RETRIES` (2) times (loco_1 flips at RL entry in ~2/7 bring-ups; a fall before
  the explorer's first waypoint, `explore_s` 0, counts as a failed bring-up, not a result), marks
  finished runs in `results/gazebo/campaign/<name>.done` (a restart skips them) and rebuilds
  `results/gazebo/campaign/campaign.csv` after every run. Unattended:
  `setsid nohup deployment/gazebo/campaign.sh > results/logs/campaign.nohup.log 2>&1 &`.
- Bounded regions, three per scene, drawn on the full-map top-down views and cut with
  `gt/make_region.py`: `<scene>_bounded` (campaign.sh defaults; `indoor_bounded` was cut back to x <= 35 on
  2026-12-20, 828 m2 GT, with `make_region.py seal` on its own world and GT: one more wall across the south
  corridor at x 35.3; `tunnel_bounded` is the south strip of the
  tunnel map, x -22..169, y -235..-161, 3207 m2, spawn 73.41 -201.22) and `<scene>_bounded2/3` in
  `campaign_regions.txt` (boxes, seeds, spawns and areas in the file: indoor 1310 / 568 m2, tunnel
  4739 / 4667 m2, forest 5512 / 6674 m2). Seed = the box's largest free component, cell nearest the box
  centre. Spawn = the region's far end (`gt/far_spawn.py`: the walkable point farthest from the region centre
  along paths, >= 1 m clearance, floor level), so the explorer sweeps the region from one end instead of
  covering two directions from the middle. Same stack settings and budget everywhere, nothing per region:
  `deployment/gazebo/campaign.sh deployment/gazebo/campaign_regions.txt`. Worlds other than
  `indoor_bounded` / `forest_bounded` need their spawn (`GZ_SPAWN`, or the entry's spawn columns).
- garage (CMU car park): three ground-floor regions at the end of
  `campaign_regions.txt` (`make_region.py --floor 0.3`, ramp to the upper decks sealed). campus is not
  run: most of it is slope or hill (ground -9..32 m), and the stack's 2-D map takes obstacles from a fixed
  world-z band (octomap 0.45-1.2 m), so only small patches near z = 0 are usable. Running it needs a
  terrain-relative map (height above local ground, as CMU `terrain_analysis`). `gt/fix_world_physics.py`
  (gravity, solver block) and `gt_campus_full.npz` are kept for that.
- Full maps: `<scene>_fullmap.world` for indoor, garage (ground floor), tunnel and forest, listed in
  `campaign_fullmap.txt` (`campaign.sh deployment/gazebo/campaign_fullmap.txt`). Each is `make_region.py`
  with the box set to the whole GT extent, run as `seal` then `fence`: indoor and garage have an infinite
  ground plane, so the fence keeps the robot from leaving the map. Spawn uses the same far-end rule. The
  budget is 3600 s sim for every run, bounded and full. It is only a cap, since a run ends at ER 0.95, and
  the tunnel full map needs ~2700-3500 s.
  Overview: `results/gazebo/topdown/fullmap_spawns.png`.
- Three spawns per world: `campaign_spawns.txt` lists all 16 worlds with spawn1 (far end, as above),
  spawn2 (opposite end) and spawn3 (middle) from `gt/spawn_variants.py`. The 36 bounded runs come first,
  then the 12 full-map runs. Entries take two optional columns after the spawn: a tag added to the run
  name (`_spawn<k>`, `GZ_NAME_TAG` in run.sh) and a subdirectory of `results/gazebo` (`GZ_OUT_DIR`). This
  list writes to `scene_1_garage`, `scene_2_forest`, `scene_3_indoor` and `scene_4_tunnel`. Overview:
  `results/gazebo/topdown/spawn_variants.png`. The 48 published runs (~54 h on a laptop CPU):

  ```bash
  GZ_REACHABLE=1 GZ_FALL_RECOVERY=10 GZ_DIRECT_NAV=1 GZ_SUFFIX=0 GZ_STALL_S=300 \
      deployment/gazebo/campaign.sh deployment/gazebo/campaign_spawns.txt
  ```

  `mem_guard.sh <pid file> <MB>` next to it stops the campaign cleanly when memory runs low.
- `GZ_VIDEO=1` (default): the Go2 carries a chase camera (`chase_cam.xacro`, included by
  `robot.xacro` only when `GO2_CHASE_CAM=true`; 1e-6 kg, no collision) that gzserver renders off-screen
  at 5 Hz sim (needs `DISPLAY`; no GUI). `video_recorder` stamps the sim time on each image and encodes
  `results/gazebo/<name>/chase.mp4` (20 fps = 4x sim speed) when the run ends, with the sim time of each frame
  in `chase_times.csv`. If gzserver crashes with the camera on, the retry runs without it.
- Synchronized videos: `sync_videos.py` re-times the chase video and redraws the map of finished runs on one
  exploration-time axis, so `<name>_chase.mp4` and `<name>_map.mp4` match frame for frame (plus a small
  `<name>_map.gif` and `index.csv`). Bounded regions play at 12.5x, full maps at 25x:

  ```bash
  cd deployment/gazebo/gazebo_bridge
  python3 -m gazebo_bridge.sync_videos <out_dir> <run_dir>... [--jobs N]
  ```

## Known gaps

- **Locomotion: `GZ_LOCO=loco1` (default) runs REASAN's `loco_1`**, the policy nav/filter were trained
  on; `GZ_LOCO=himloco` runs rl_sar's HIMLoco. With HIMLoco the explorer works but the Go2 weaves
  (path/displacement 2.7 over 10 s windows in indoor_bounded). Notes on HIMLoco: REASAN nav/filter were trained on loco_1 (|vx| up to
  2.5 m/s). In the first run their commands sat at the limits and flipped sign every tick, and the
  Go2 fell. For HIMLoco `cmd_gate` clamps to vx [-0.4, 0.8], vy ±0.4, wz ±0.8 and rate-limits
  (1 m/s², 2 rad/s²). For loco_1 it passes the range nav/filter were trained with (vx [0, 2.5],
  vy ±1.5, wz ±3.0, no rate limit): with the HIMLoco limits the nav heading loop lagged ~0.8 s and the
  Go2 weaved on straight legs (lateral bulge 0.42 m vs 0.15 m per sub-goal leg in tunnel_bounded,
  ~1.7 m/s instead of 0.76 m/s, no falls). Override with `GZ_VX_MAX`, `GZ_VY_MAX`, `GZ_WZ_MAX`,
  `GZ_ACCEL_LIN`, `GZ_ACCEL_YAW`.
- **LiDAR is not a Mid360.** 16 beams ±15° at (0.28, 0, 0.18) on the trunk vs. Mid360 −7°…52° at
  (0.249, 0, 0.135) in training. The REASAN rays (3 m, −0.05…0.25 m around `base`) are covered from
  ~0.3 m outward, but the point pattern differs.
- **Real-time factor.** On a laptop CPU Gazebo runs well below real time; everything uses
  `/clock` (100 Hz, `gazebo_params.yaml`). The budget `GZ_SIM_BUDGET` is sim time; `GZ_DURATION` is
  only a wall-clock safety cap.
- **`reliable_range`** defaults to 4 m (`GZ_RELIABLE_RANGE`), not the 10 m of
  `outcome_model.json` (that fit saw almost no failures).
