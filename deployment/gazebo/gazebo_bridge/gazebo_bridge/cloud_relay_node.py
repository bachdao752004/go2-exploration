"""ROS2 node: Gazebo LiDAR -> /lidar/points without the robot's own body.

The sim_reasan nodes read /lidar/points with hard-coded topic names (no remapping), and the octomap
should not see the robot either, so both consume this node's output. The output keeps the
sensor frame and header; only points inside the base-frame body box are dropped.
"""
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
import tf2_ros
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2

from .body_filter import BodyBox, keep_mask, quat_xyzw_to_rot


class CloudRelayNode(Node):
    def __init__(self):
        super().__init__("cloud_relay")
        self.base_frame = self.declare_parameter("base_frame", "base").value
        d = BodyBox()
        self.box = BodyBox(**{k: float(self.declare_parameter(f"box_{k}", getattr(d, k)).value)
                              for k in d.__dataclass_fields__})
        in_topic = self.declare_parameter("input_topic", "/velodyne_points").value
        out_topic = self.declare_parameter("output_topic", "/lidar/points").value
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self._tf = {}            # sensor frame -> (rot, trans); the LiDAR mount is fixed
        self._warned = False
        # Reliable output: sim_reasan's ray node subscribes with the default (reliable) QoS, which a
        # best-effort publisher would not match; reliable also serves best-effort subscribers.
        self.pub = self.create_publisher(PointCloud2, out_topic, 5)
        self.create_subscription(PointCloud2, in_topic, self._cb, qos_profile_sensor_data)
        self.get_logger().info(f"{in_topic} -> {out_topic}, body box {self.box} in '{self.base_frame}'")

    def _sensor_to_base(self, frame: str):
        if frame in self._tf:
            return self._tf[frame]
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, frame, rclpy.time.Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            if not self._warned:
                self.get_logger().warn(f"no TF {self.base_frame} <- {frame} yet; not relaying")
                self._warned = True
            return None
        q, t = tf.transform.rotation, tf.transform.translation
        self._tf[frame] = (quat_xyzw_to_rot(q.x, q.y, q.z, q.w), np.array([t.x, t.y, t.z]))
        return self._tf[frame]

    def _cb(self, msg: PointCloud2) -> None:
        transform = self._sensor_to_base(msg.header.frame_id)
        if transform is None:
            return
        pts = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
        kept = pts[keep_mask(pts, *transform, self.box)] if len(pts) else pts
        self.pub.publish(point_cloud2.create_cloud_xyz32(msg.header, kept))


def main():
    rclpy.init()
    node = CloudRelayNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
