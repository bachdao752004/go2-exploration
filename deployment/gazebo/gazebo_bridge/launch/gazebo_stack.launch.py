#!/usr/bin/env python3
"""Go2 (rl_sar, Gazebo) + REASAN + ARiADNE+: everything except Gazebo, rl_sim and sim_reasan.

Started by `./run.sh gazebo` after Gazebo (rl_sar gazebo.launch.py), rl_sim (remapped to
/cmd_vel_loco) and sim_reasan/run_nodes.sh --robot=go2 are up. Topics:

    Gazebo /velodyne_points -> cloud_relay -> /lidar/points -> sim_reasan rays + octomap
    ARiADNE+ /way_point -> splitter -> /navigation_goal -> REASAN nav -> filter -> /cmd_vel
    /cmd_vel -> cmd_gate (zero until /loco_ready, clamp + rate limit for HIMLoco) -> /cmd_vel_loco -> rl_sim
    go2_bringup: /joy presses A, RB+DPadUp, X -> /loco_ready

TF: map -> world (static) -> base (rl_sar odom_tf_broadcaster) -> lidar_link; world -> odom (static,
for sim_reasan's yaw-only rays).

    ros2 launch gazebo_bridge gazebo_stack.launch.py reliable_range:=4.0 run_name:=indoor
    ros2 launch gazebo_bridge gazebo_stack.launch.py planner:=false   # bring-up only (goal tests)

part:=bridge starts everything but the explorer, part:=planner only the explorer (octomap, ARiADNE+,
interface, run_logger). run.sh starts the planner part once the Go2 stands in navigation mode, as
the go2_path_viz runs did: started earlier, the planner initialises on the near-empty map a lying
robot sees, finds no frontier utility and reports "Exploration Completed" at once.
"""
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    lc = LaunchConfiguration
    args = [
        DeclareLaunchArgument("part", default_value="all", description="all | bridge | planner"),
        DeclareLaunchArgument("planner", default_value="true",
                              description="false: only bridge + bring-up (single-goal tests with goal_control.py)"),
        DeclareLaunchArgument("model_file", default_value="checkpoint.pth"),
        DeclareLaunchArgument("reliable_range", default_value="4.0",
                              description="sub-goal length (m); REASAN nav trained with goals <= 7.5 m on loco_1"),
        DeclareLaunchArgument("run_name", default_value="gazebo"),
        DeclareLaunchArgument("out_dir", default_value="results/gazebo"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("lidar_topic", default_value="/velodyne_points"),
        DeclareLaunchArgument("vx_max", default_value="0.8", description="cmd_gate clamp for HIMLoco"),
        DeclareLaunchArgument("vx_min", default_value="-0.4"),
        DeclareLaunchArgument("vy_max", default_value="0.4"),
        DeclareLaunchArgument("wz_max", default_value="0.8"),
        DeclareLaunchArgument("accel_lin", default_value="1.0", description="cmd_gate rate limit, m/s^2"),
        DeclareLaunchArgument("accel_yaw", default_value="2.0", description="cmd_gate rate limit, rad/s^2"),
        DeclareLaunchArgument("commit_waypoint", default_value="true", description="explorer waypoint commitment"),
        DeclareLaunchArgument("max_recoveries", default_value="0",
                              description="go2_bringup: falls set upright in place (sim), 0 = a fall ends the run"),
        DeclareLaunchArgument("direct_nav", default_value="false",
                              description="explorer waypoints go to REASAN nav as is (no A* sub-goals)"),
        DeclareLaunchArgument("frontier_reachable", default_value="false",
                              description="explorer counts only frontiers it can drive up to"),
        DeclareLaunchArgument("stall_window_s", default_value="300.0",
                              description="explorer: frontier fallback trips when the known area grew < 1 % over "
                                          "this many sim seconds; 0 = off"),
    ]
    sim_time = {"use_sim_time": True}
    bridge_part = IfCondition(PythonExpression(["'", lc("part"), "' in ('all', 'bridge')"]))
    planner_part = IfCondition(PythonExpression(
        ["'", lc("part"), "' in ('all', 'planner') and '", lc("planner"), "' == 'true'"]))

    map_to_world = Node(
        package="tf2_ros", executable="static_transform_publisher", name="map_to_world",
        arguments=["--frame-id", "map", "--child-frame-id", "world"], parameters=[sim_time],
        condition=bridge_part,
    )
    # sim_reasan's ray node builds the yaw-only ray frame from TF odom <- base (vm_isaac has an
    # `odom` frame, Gazebo only world -> base). Without it the node keeps its initial rays, all 1.0 m:
    # an obstacle ring around the robot, which drove REASAN nav into saturated, oscillating commands.
    world_to_odom = Node(
        package="tf2_ros", executable="static_transform_publisher", name="world_to_odom",
        arguments=["--frame-id", "world", "--child-frame-id", "odom"], parameters=[sim_time],
        condition=bridge_part,
    )
    cloud_relay = Node(
        package="gazebo_bridge", executable="cloud_relay", name="cloud_relay", output="screen",
        parameters=[sim_time, {"input_topic": lc("lidar_topic"), "output_topic": "/lidar/points",
                               "base_frame": "base"}],
        condition=bridge_part,
    )
    cmd_gate = Node(
        package="gazebo_bridge", executable="cmd_gate", name="cmd_gate", output="screen",
        parameters=[sim_time, {
            "input_topic": "/cmd_vel", "output_topic": "/cmd_vel_loco",
            "vx_max": ParameterValue(lc("vx_max"), value_type=float),
            "vx_min": ParameterValue(lc("vx_min"), value_type=float),
            "vy_max": ParameterValue(lc("vy_max"), value_type=float),
            "wz_max": ParameterValue(lc("wz_max"), value_type=float),
            "accel_lin": ParameterValue(lc("accel_lin"), value_type=float),
            "accel_yaw": ParameterValue(lc("accel_yaw"), value_type=float),
        }],
        condition=bridge_part,
    )
    bringup = Node(
        package="gazebo_bridge", executable="go2_bringup", name="go2_bringup", output="screen",
        parameters=[sim_time, {"odom_topic": "/odom",
                               "max_recoveries": ParameterValue(lc("max_recoveries"), value_type=int)}],
        condition=bridge_part,
    )
    exploration = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([get_package_share_directory("rl_planner"), "launch", "exploration.launch.py"])),
        launch_arguments={
            "interface": "true",
            "odom_topic": "/odom",
            "cloud_topic": "/lidar/points",
            "base_frame": "base",
            "use_sim_time": "true",
            "model_file": lc("model_file"),
            "reliable_range": lc("reliable_range"),
            "commit_waypoint": lc("commit_waypoint"),
            "frontier_reachable": lc("frontier_reachable"),
            "stall_window_s": lc("stall_window_s"),
            "direct_nav": lc("direct_nav"),
            "run_name": lc("run_name"),
            "out_dir": lc("out_dir"),
            "rviz": lc("rviz"),
            # octomap as in the go2_path_viz runs (nav_expl/CogniPlan_humble octomap.launch.py +
            # go2_pipeline.launch.py), which mapped these Gazebo worlds with this LiDAR, except
            # max_z: 1.2 (rl_planner's own default) instead of their 6.0. With 6.0, forest tree crowns
            # (from ~1.2 m up) were projected as obstacles (34% of the walkable area) and rays over
            # tunnel walls marked rock as free. LiDAR ~0.5 m above ground, +-15 deg: the +1/+3 deg
            # rings still mark free space out to the 16 m octomap range inside this band.
            "occupancy_min_z": "0.45",
            "occupancy_max_z": "1.2",
            "sensor_hit": "0.65",
            "sensor_miss": "0.4",
            "sensor_max": "0.97",
            "sensor_min": "0.12",
        }.items(),
        condition=planner_part,
    )
    return LaunchDescription([*args, map_to_world, world_to_odom, cloud_relay, cmd_gate, bringup, exploration])
