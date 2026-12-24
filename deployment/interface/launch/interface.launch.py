"""Sub-goal splitter + outcome monitor. reliable_range comes from step 3 (outcome_model.json)."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = [
        DeclareLaunchArgument("reliable_range", default_value="4.0"),
        DeclareLaunchArgument("robot_radius", default_value="0.35"),
        DeclareLaunchArgument("splitter_odom_topic", default_value="/state_estimation"),
        DeclareLaunchArgument("monitor_odom_topic", default_value="/odom"),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("direct", default_value="false",
                              description="splitter passes the waypoint to the navigator as is (no A* sub-goals)"),
    ]
    splitter = Node(
        package="interface", executable="subgoal_splitter", name="subgoal_splitter", output="screen",
        parameters=[{"reliable_range": LaunchConfiguration("reliable_range"),
                     "robot_radius": LaunchConfiguration("robot_radius"),
                     "odom_topic": LaunchConfiguration("splitter_odom_topic"),
                     "direct": ParameterValue(LaunchConfiguration("direct"), value_type=bool),
                     "use_sim_time": LaunchConfiguration("use_sim_time")}],
    )
    monitor = Node(
        package="interface", executable="outcome_monitor", name="outcome_monitor", output="screen",
        parameters=[{"odom_topic": LaunchConfiguration("monitor_odom_topic"),
                     "use_sim_time": LaunchConfiguration("use_sim_time")}],
    )
    return LaunchDescription(args + [splitter, monitor])
