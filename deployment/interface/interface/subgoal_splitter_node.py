"""ROS2 node: ARiADNE waypoint -> REASAN sub-goals (step 9a).

Subscribes
    /way_point         geometry_msgs/PointStamped  (ARiADNE planner, map frame)
    /projected_map     nav_msgs/OccupancyGrid      (octomap projection; BEST_EFFORT like the planner)
    <odom_topic>       nav_msgs/Odometry           (default /state_estimation)
    /nav_outcome       std_msgs/String (JSON)      (outcome_monitor_node, per sub-goal)
Publishes
    /navigation_goal   geometry_msgs/Point         (active sub-goal, odom frame == map frame in sim)
    /subgoal_path      nav_msgs/Path               (corners + sub-goals, for RViz)
    /waypoint_outcome  std_msgs/String (JSON)      (per waypoint: reached / blocked / timeout / fell)

Assumes map and odom frames coincide (true in Isaac Sim with ground-truth odom).
"""
import json

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PointStamped, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from .grid_path import Grid
from .splitter_core import SplitterParams, SubgoalSplitter


class SubgoalSplitterNode(Node):
    def __init__(self):
        super().__init__("subgoal_splitter")
        d = SplitterParams()
        p = SplitterParams(
            reliable_range=self.declare_parameter("reliable_range", d.reliable_range).value,
            spacing_factor=self.declare_parameter("spacing_factor", d.spacing_factor).value,
            turn_split_deg=self.declare_parameter("turn_split_deg", d.turn_split_deg).value,
            robot_radius=self.declare_parameter("robot_radius", d.robot_radius).value,
            same_waypoint_tol=self.declare_parameter("same_waypoint_tol", d.same_waypoint_tol).value,
            snap_m=self.declare_parameter("snap_m", d.snap_m).value,
            direct=bool(self.declare_parameter("direct", d.direct).value),
        )
        odom_topic = self.declare_parameter("odom_topic", "/state_estimation").value
        self.frame_id = self.declare_parameter("frame_id", "map").value
        self.core = SubgoalSplitter(p)
        self.grid = None
        self.robot_xy = None

        qos_be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(PointStamped, "/way_point", self._waypoint_cb, 10)
        self.create_subscription(OccupancyGrid, "/projected_map", self._map_cb, qos_be)
        self.create_subscription(Odometry, odom_topic, self._odom_cb, qos_be)
        self.create_subscription(String, "/nav_outcome", self._outcome_cb, 10)
        self.goal_pub = self.create_publisher(Point, "/navigation_goal", 10)
        self.path_pub = self.create_publisher(Path, "/subgoal_path", 10)
        self.wp_outcome_pub = self.create_publisher(String, "/waypoint_outcome", 10)
        self.get_logger().info(f"sub-goal spacing {p.spacing:.2f} m (reliable_range {p.reliable_range} m)")

    def _map_cb(self, msg: OccupancyGrid):
        occ = np.asarray(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
        self.grid = Grid(occ, msg.info.origin.position.x, msg.info.origin.position.y, msg.info.resolution)

    def _odom_cb(self, msg: Odometry):
        self.robot_xy = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y])

    def _waypoint_cb(self, msg: PointStamped):
        if self.robot_xy is None:
            self.get_logger().warn("waypoint before odometry, ignored", throttle_duration_sec=5.0)
            return
        if self.core.on_waypoint((msg.point.x, msg.point.y), self.robot_xy, self.grid):
            plan = self.core.plan
            if plan.mode == "straight":
                self.get_logger().warn("no grid path to waypoint; using a straight cut")
            self.get_logger().info(f"waypoint ({msg.point.x:.1f}, {msg.point.y:.1f}): "
                                   f"{len(plan.subgoals)} sub-goals ({plan.mode})")
            self._publish_goal()
            self._publish_path()

    def _outcome_cb(self, msg: String):
        ev = json.loads(msg.data)
        if self.robot_xy is None:
            return
        changed, wp_event = self.core.on_outcome(ev["outcome"], self.robot_xy)
        if changed:
            self._publish_goal()
        if wp_event is not None:
            self.wp_outcome_pub.publish(String(data=json.dumps(wp_event)))
            self.get_logger().info(f"waypoint {wp_event['waypoint']}: {wp_event['outcome']}")

    def _publish_goal(self):
        g = self.core.current_goal()
        if g is not None:
            self.goal_pub.publish(Point(x=float(g[0]), y=float(g[1]), z=0.0))

    def _publish_path(self):
        path = Path()
        path.header.frame_id = self.frame_id
        path.header.stamp = self.get_clock().now().to_msg()
        pts = [self.core.plan.corners[0]] + list(self.core.plan.subgoals)
        for x, y in pts:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.path_pub.publish(path)


def main(args=None):
    rclpy.init(args=args)
    node = SubgoalSplitterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
