"""ROS2 node: chase-camera video of a headless Gazebo run (./run.sh gazebo with GZ_VIDEO=1).

The Go2 carries a camera behind and above the trunk when GO2_CHASE_CAM=true (rl_sar overlay
chase_cam.xacro); gzserver renders it off-screen at 5 Hz of sim time. This node writes every new image as
<outdir>/chase_frames/NNNNNN.jpg with the sim time stamped in the corner (and its sim time in
<outdir>/chase_times.csv) and, on shutdown (SIGINT), encodes <outdir>/chase.mp4 with ffmpeg (`fps` video
frames per second: 20 = 4x sim speed) and deletes the JPEGs unless keep_frames is true.

At a low real-time factor Gazebo re-publishes the last image with the same stamp (up to ~40 times); those
copies are dropped, so every frame of chase.mp4 is 1/5 s of sim time apart (gaps where the camera dropped
one). Videos recorded before this kept the copies: sync_videos.py reads their times back from the label.
"""
import os
import shutil
import subprocess

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from .recorder_core import image_to_bgr


class VideoRecorderNode(Node):
    def __init__(self):
        super().__init__("video_recorder")
        self.outdir = self.declare_parameter("outdir", "results/gazebo/run").value
        topic = self.declare_parameter("topic", "/chase_cam/image_raw").value
        self.fps = int(self.declare_parameter("fps", 20).value)
        self.keep = bool(self.declare_parameter("keep_frames", False).value)
        self.label = self.declare_parameter("label", "").value
        self.frames_dir = os.path.join(self.outdir, "chase_frames")
        shutil.rmtree(self.frames_dir, ignore_errors=True)
        os.makedirs(self.frames_dir, exist_ok=True)
        self.n = 0
        self.t0 = None
        self.last_stamp = None
        self.times = open(os.path.join(self.outdir, "chase_times.csv"), "w")
        self.times.write("frame,t_sim\n")
        self.create_subscription(Image, topic, self._image, qos_profile_sensor_data)
        self.get_logger().info(f"recording {topic} to {self.frames_dir}")

    def _image(self, msg: Image) -> None:
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.last_stamp is not None and abs(t - self.last_stamp) < 1e-6:
            return   # the same image again (Gazebo below real time)
        self.last_stamp = t
        if self.t0 is None:
            self.t0 = t
        img = image_to_bgr(msg.encoding, msg.height, msg.width, msg.data)
        text = f"sim {t - self.t0:6.1f} s" + (f"  {self.label}" if self.label else "")
        cv2.putText(img, text, (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(self.frames_dir, f"{self.n:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        self.times.write(f"{self.n},{t - self.t0:.3f}\n")
        self.n += 1

    def finalize(self) -> None:
        self.times.close()
        out = os.path.join(self.outdir, "chase.mp4")
        if self.n == 0:
            print(f"[video_recorder] no images received; no {out}", flush=True)
            return
        ffmpeg = "/usr/bin/ffmpeg" if os.path.exists("/usr/bin/ffmpeg") else shutil.which("ffmpeg")
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-framerate", str(self.fps),
               "-i", os.path.join(self.frames_dir, "%06d.jpg"),
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", out]
        try:
            subprocess.run(["nice", "-n", "10", *cmd], check=True, timeout=900)
            print(f"[video_recorder] {self.n} frames -> {out}", flush=True)
            if not self.keep:
                shutil.rmtree(self.frames_dir, ignore_errors=True)
        except Exception as e:   # keep the JPEGs if encoding failed
            print(f"[video_recorder] ffmpeg failed ({e}); frames kept in {self.frames_dir}", flush=True)


def main():
    rclpy.init()
    node = VideoRecorderNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.finalize()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
