#!/usr/bin/env python3
"""ARiADNE+ explorer + interface (sub-goal splitter, outcome monitor) for the Go2 / REASAN stack.

Planner parameters MATCH THE TRAINING REPO (large-scale-DRL-exploration/parameter.py), because the
checkpoint is evaluated / fine-tuned there:
    NODE_RESOLUTION 4.0, SENSOR_RANGE 16, UTILITY_RANGE 0.8*16, FRONTIER_CELL_SIZE 2*0.4,
    utility normalised by SENSOR_RANGE*3.14//FRONTIER_CELL_SIZE, MIN_UTILITY 2, map 0.4 m.
(The upstream rl_planner.launch.py uses 2.0 / 20 / 0.5 — a train/deploy mismatch.)

    ros2 launch rl_planner exploration.launch.py reliable_range:=<from outcome_model.json> \
        model_file:=checkpoint.pth odom_topic:=/odom cloud_topic:=/sensor_scan
"""
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node

SENSOR_RANGE = 16.0
NODE_RESOLUTION = 4.0
MAP_RESOLUTION = 0.4


def generate_launch_description():
    args = [
        DeclareLaunchArgument("base_frame", default_value="base"),
        DeclareLaunchArgument("odom_topic", default_value="/odom"),
        DeclareLaunchArgument("cloud_topic", default_value="/sensor_scan"),
        DeclareLaunchArgument("model_file", default_value="checkpoint.pth"),
        DeclareLaunchArgument("reliable_range", default_value="4.0",
                              description="from results/outcome_model.json (_meta.reliable_range_m)"),
        DeclareLaunchArgument("robot_radius", default_value="0.35"),
        DeclareLaunchArgument("blocked_ttl_replans", default_value="10"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("use_sim_time", default_value="true", description="vm_isaac publishes /clock"),
        DeclareLaunchArgument("occupancy_min_z", default_value="0.3",
                              description="map-frame z below which points are ignored (ground bleed)"),
        DeclareLaunchArgument("run_logger", default_value="true"),
        DeclareLaunchArgument("octomap", default_value="true", description="false when /projected_map comes from elsewhere"),
        DeclareLaunchArgument("run_name", default_value="run"),
        DeclareLaunchArgument("out_dir", default_value="results/deploy"),
    ]
    odom = LaunchConfiguration("odom_topic")
    sim_time = LaunchConfiguration("use_sim_time")

    octomap = Node(
        package="octomap_server", executable="octomap_server_node", name="octomap", output="screen",
        remappings=[("cloud_in", LaunchConfiguration("cloud_topic"))],
        parameters=[{
            "frame_id": "map", "base_frame_id": LaunchConfiguration("base_frame"),
            "resolution": MAP_RESOLUTION, "occupancy_min_z": LaunchConfiguration("occupancy_min_z"),
            "occupancy_max_z": 1.2, "use_sim_time": sim_time,
            "sensor_model.max_range": SENSOR_RANGE, "sensor_model.hit": 1.0, "sensor_model.miss": 0.45,
            "sensor_model.max": 1.0, "sensor_model.min": 0.2,
        }],
        condition=IfCondition(LaunchConfiguration("octomap")),
    )

    planner = Node(
        package="rl_planner", executable="rl_planner", name="rl_planner", output="screen", emulate_tty=True,
        remappings=[("/state_estimation", odom)],
        parameters=[{
            "publish_graph": True,
            "use_sim_time": sim_time,
            "model_file": LaunchConfiguration("model_file"),
            "map_resolution": MAP_RESOLUTION,
            "node_resolution": NODE_RESOLUTION,
            "sensor_range": SENSOR_RANGE,
            "utility_range_factor": 0.8,
            "utility_norm_range": SENSOR_RANGE,
            "frontier_downsample_factor": 2,
            "min_utility": 2,
            "waypoint_threshold": 2.0,
            "next_waypoint_threshold": 4.0,
            "hard_update_threshold": 10.0,
            "frontier_cluster_range": 10.0,
            "avoid_waypoint_oscillation": True,
            "enable_save_mode": True,  # loop guard (cf. drl_guard in the 2D eval)
            "enable_dstarlite": False,
            "replanning_frequency": 2.5,
            "blocked_ttl_replans": LaunchConfiguration("blocked_ttl_replans"),
        }],
    )

    interface = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([get_package_share_directory("interface"), "launch", "interface.launch.py"])),
        launch_arguments={
            "reliable_range": LaunchConfiguration("reliable_range"),
            "robot_radius": LaunchConfiguration("robot_radius"),
            "splitter_odom_topic": odom,
            "monitor_odom_topic": odom,
            "use_sim_time": sim_time,
        }.items(),
    )

    logger = Node(
        package="interface", executable="run_logger", name="run_logger", output="screen",
        parameters=[{"use_sim_time": sim_time, "odom_topic": odom, "run_name": LaunchConfiguration("run_name"),
                     "out_dir": LaunchConfiguration("out_dir")}],
        condition=IfCondition(LaunchConfiguration("run_logger")),
    )

    rviz = Node(
        package="rviz2", executable="rviz2", name="rl_rviz", output="log",
        arguments=["-d", PathJoinSubstitution([get_package_share_directory("rl_planner"), "rviz", "rviz.rviz"]),
                   "--ros-args", "--log-level", "warn"],
        condition=IfCondition(LaunchConfiguration("rviz")),
    )

    ld_preload = SetEnvironmentVariable("LD_PRELOAD", "/usr/lib/x86_64-linux-gnu/libstdc++.so.6")
    return LaunchDescription([ld_preload, *args, octomap, planner, interface, logger, rviz])
