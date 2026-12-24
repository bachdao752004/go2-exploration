"""ROS2 node: watches the active sub-goal and reports its outcome (step 9b).

Subscribes
    /navigation_goal   geometry_msgs/Point   (from subgoal_splitter_node)
    <odom_topic>       nav_msgs/Odometry     (default /odom, same as the REASAN nav node)
Publishes
    /nav_outcome       std_msgs/String JSON: {subgoal_id, goal, start, outcome, t, d_start, d_final,
                                              d_travelled}; outcome in reached/blocked/timeout/fell
"""
import json

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from .monitor_core import MonitorParams, OutcomeMonitor, projected_gravity_z, yaw_from_quat


class OutcomeMonitorNode(Node):
    def __init__(self):
        super().__init__("outcome_monitor")
        d = MonitorParams()
        p = MonitorParams(**{k: self.declare_parameter(k, getattr(d, k)).value for k in d.__dataclass_fields__})
        odom_topic = self.declare_parameter("odom_topic", "/odom").value
        rate = self.declare_parameter("rate_hz", 20.0).value
        self.core = OutcomeMonitor(p)
        self.robot_xy = None
        self.gravity_z = None
        self.yaw = None
        qos_be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Point, "/navigation_goal", self._goal_cb, 10)
        self.create_subscription(Odometry, odom_topic, self._odom_cb, qos_be)
        self.pub = self.create_publisher(String, "/nav_outcome", 10)
        self.create_timer(1.0 / rate, self._tick)

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _goal_cb(self, msg: Point):
        if self.core.set_goal((msg.x, msg.y), self.robot_xy, self._now()):
            self.get_logger().info(f"sub-goal {self.core.goal_id}: ({msg.x:.2f}, {msg.y:.2f}), "
                                   f"limit {self.core.time_limit():.1f}s" if self.robot_xy is not None else
                                   f"sub-goal {self.core.goal_id}: ({msg.x:.2f}, {msg.y:.2f})")

    def _odom_cb(self, msg: Odometry):
        self.robot_xy = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y])
        q = msg.pose.pose.orientation
        self.gravity_z = projected_gravity_z(q.w, q.x, q.y, q.z)
        self.yaw = yaw_from_quat(q.w, q.x, q.y, q.z)

    def _tick(self):
        if self.robot_xy is None:
            return
        ev = self.core.update(self.robot_xy, self._now(), self.gravity_z, self.yaw)
        if ev is not None:
            self.pub.publish(String(data=json.dumps(ev)))
            self.get_logger().info(f"sub-goal {ev['subgoal_id']}: {ev['outcome']} after {ev['t']}s")


def main(args=None):
    rclpy.init(args=args)
    node = OutcomeMonitorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
