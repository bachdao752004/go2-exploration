"""ROS2 node: REASAN filter /cmd_vel -> clamped, gated /cmd_vel_loco for rl_sar.

rl_sim is started with `--ros-args -r /cmd_vel:=/cmd_vel_loco`, so it only sees this node's output.
Publishes at a fixed rate (zero until /loco_ready is true or when the input is stale).
"""
import rclpy
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool

from .cmd_gate_core import CmdGate, GateLimits


class CmdGateNode(Node):
    def __init__(self):
        super().__init__("cmd_gate")
        d = GateLimits()
        limits = GateLimits(**{k: float(self.declare_parameter(k, getattr(d, k)).value)
                               for k in d.__dataclass_fields__})
        rate = float(self.declare_parameter("rate_hz", 50.0).value)
        in_topic = self.declare_parameter("input_topic", "/cmd_vel").value
        out_topic = self.declare_parameter("output_topic", "/cmd_vel_loco").value
        self.gate = CmdGate(limits)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(Twist, out_topic, 10)
        self.create_subscription(Twist, in_topic, self._cmd_cb, 10)
        self.create_subscription(Bool, "/loco_ready", self._ready_cb, latched)
        self.create_timer(1.0 / rate, self._tick)
        self.get_logger().info(f"{in_topic} -> {out_topic} @ {rate:.0f} Hz, limits {limits}")

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _cmd_cb(self, msg: Twist) -> None:
        self.gate.update(msg.linear.x, msg.linear.y, msg.angular.z, self._now())

    def _ready_cb(self, msg: Bool) -> None:
        if msg.data != self.gate.ready:
            self.get_logger().info(f"loco_ready -> {msg.data}")
        self.gate.set_ready(msg.data)

    def _tick(self) -> None:
        vx, vy, wz = self.gate.output(self._now())
        out = Twist()
        out.linear.x, out.linear.y, out.angular.z = vx, vy, wz
        self.pub.publish(out)


def main():
    rclpy.init()
    node = CmdGateNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
