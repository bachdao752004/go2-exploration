"""ROS2 node: bring the rl_sar Go2 from Passive to RL locomotion + navigation mode via /joy.

Publishes latched /loco_ready (std_msgs/Bool): true once navigation mode is on, false if the
bring-up fails or the robot falls (and while a fall is being recovered). cmd_gate forwards velocity
commands only while it is true. See bringup_core.py for the button sequence and why only those presses
are sent.

Fall recovery (parameter max_recoveries > 0): the 'teleport' step sets the Go2 base upright where it lies,
at the yaw it had, `teleport_lift` above the base height it stood at (gazebo_ros_state set_entity_state,
entity `entity_name`). The number of recoveries is published on latched /fall_recoveries (std_msgs/Int32).
"""
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool, Int32

from .bringup_core import Bringup, BringupParams, joy_arrays


class Go2BringupNode(Node):
    def __init__(self):
        super().__init__("go2_bringup")
        d = BringupParams()
        params = BringupParams(**{k: type(getattr(d, k))(self.declare_parameter(k, getattr(d, k)).value)
                                  for k in d.__dataclass_fields__})
        odom_topic = self.declare_parameter("odom_topic", "/odom").value
        self.entity = self.declare_parameter("entity_name", "robot_model").value
        self.teleport_lift = float(self.declare_parameter("teleport_lift", 0.08).value)
        self.core = Bringup(params)
        self.z = None
        self.upright = None
        self.xy = None
        self.yaw = 0.0
        self.z_stand = None      # base height while standing in READY (EMA), the teleport target
        self.state_clients = []
        if params.max_recoveries > 0:
            from gazebo_msgs.srv import SetEntityState
            self._SetEntityState = SetEntityState
            self.state_clients = [self.create_client(SetEntityState, n)
                                  for n in ("/set_entity_state", "/gazebo/set_entity_state")]
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.joy_pub = self.create_publisher(Joy, "/joy", 10)
        self.ready_pub = self.create_publisher(Bool, "/loco_ready", latched)
        self.recoveries_pub = self.create_publisher(Int32, "/fall_recoveries", latched)
        self.recoveries_pub.publish(Int32(data=0))
        self.create_subscription(Odometry, odom_topic, self._odom_cb, qos_profile_sensor_data)
        self._published_state = None
        self._publish_ready(False)
        self.create_timer(0.05, self._tick)
        # also republish once per second: a late `ros2 topic echo` with default QoS never gets a
        # latched sample, and run.sh / other tools should not depend on that detail
        self.create_timer(1.0, lambda: self._publish_ready(self.core.ready))
        self.get_logger().info(f"waiting for {odom_topic}; sequence A -> RB+DPadUp -> X ({params})")

    def _odom_cb(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        self.z = msg.pose.pose.position.z
        self.upright = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)   # body z-axis . world z-axis
        self.xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        self.yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        if self.core.ready and self.upright >= 0.95 and self.z >= self.core.p.stand_z:
            self.z_stand = self.z if self.z_stand is None else 0.98 * self.z_stand + 0.02 * self.z

    def _teleport(self) -> None:
        client = next((c for c in self.state_clients if c.service_is_ready()), None)
        if client is None or self.xy is None or self.z_stand is None:
            self.get_logger().error("fall recovery: no set_entity_state service / pose; cannot teleport")
            return
        req = self._SetEntityState.Request()
        req.state.name = self.entity
        req.state.reference_frame = "world"
        req.state.pose.position.x, req.state.pose.position.y = float(self.xy[0]), float(self.xy[1])
        req.state.pose.position.z = float(self.z_stand + self.teleport_lift)
        req.state.pose.orientation.z = math.sin(0.5 * self.yaw)
        req.state.pose.orientation.w = math.cos(0.5 * self.yaw)
        client.call_async(req)   # twist left zero: the robot is put down at rest
        self.recoveries_pub.publish(Int32(data=self.core.recoveries))
        self.get_logger().warning(f"fall recovery {self.core.recoveries}/{self.core.p.max_recoveries}: base set upright "
                                  f"at ({self.xy[0]:.1f}, {self.xy[1]:.1f}), z {req.state.pose.position.z:.2f}, "
                                  f"yaw {math.degrees(self.yaw):.0f} deg")

    def _publish_ready(self, ready: bool) -> None:
        self.ready_pub.publish(Bool(data=ready))

    def _tick(self) -> None:
        t = self.get_clock().now().nanoseconds * 1e-9
        press = self.core.step(t, self.z, self.upright)
        if press == "teleport":
            self._teleport()
            press = None
        if press is not None:
            axes, buttons = joy_arrays(press)
            msg = Joy()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.axes, msg.buttons = axes, buttons
            self.joy_pub.publish(msg)
            if press != "release":
                self.get_logger().info(f"press {press} (state {self.core.state}, z={self.z:.2f})")
        if self.core.state != self._published_state:
            self._published_state = self.core.state
            self._publish_ready(self.core.ready)
            if self.core.state in ("failed", "fallen"):
                self.get_logger().error(f"bring-up state {self.core.state} (z={self.z}, upright={self.upright})")
            elif self.core.ready:
                self.get_logger().info("navigation mode on -> /loco_ready true"
                                       + (f" (after fall recovery {self.core.recoveries})" if self.core.recoveries else ""))
            elif self.core.state == "recover_getup":
                self.get_logger().warning(f"fall detected (z={self.z:.2f}, upright={self.upright:.2f}); recovering")


def main():
    rclpy.init()
    node = Go2BringupNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
