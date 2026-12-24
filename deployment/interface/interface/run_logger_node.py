"""ROS2 node: per-run metrics for the closed-loop experiments (step 11).

Subscribes /projected_map, <odom_topic>, /nav_outcome, /waypoint_outcome, /runtime (the ARiADNE
planner publishes 0.0 there once exploration is complete). Every `period_s` it appends one row to
<out_dir>/<run_name>_timeline.csv and rewrites <out_dir>/<run_name>_summary.json, so a run that
is killed still leaves complete files.

Timeline columns: t (s, from the first odom), explored_m2 (known-free area of /projected_map),
known_m2, travel_m, subgoal_{reached,blocked,timeout,fell}, waypoint_failures, fell, completed.
Summary adds time/distance to reach 90 % / 99 % of the final explored area and completion time.
Falls: `falls` counts tip-overs (projected gravity z above -0.5, re-armed below -0.8); `fall_recoveries` is
the latched /fall_recoveries count from gazebo_bridge's go2_bringup (sim fall recovery, 0 elsewhere);
`fell` is true when a fall was not recovered.
There is no ground truth in Isaac Sim, so coverage is reported as area and as a fraction of the
final area of the same run (compare runs on the same scene).
"""
import csv
import json
import os

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.qos import DurabilityPolicy
from std_msgs.msg import Float32, Int32, String

from .monitor_core import projected_gravity_z

OUTCOMES = ("reached", "blocked", "timeout", "fell")


class RunLoggerNode(Node):
    def __init__(self):
        super().__init__("run_logger")
        self.out_dir = self.declare_parameter("out_dir", "results/deploy").value
        self.run_name = self.declare_parameter("run_name", "run").value
        period = self.declare_parameter("period_s", 1.0).value
        odom_topic = self.declare_parameter("odom_topic", "/odom").value
        os.makedirs(self.out_dir, exist_ok=True)
        base = os.path.join(self.out_dir, self.run_name)
        self.timeline_path, self.summary_path = base + "_timeline.csv", base + "_summary.json"
        self.fields = ["t", "explored_m2", "known_m2", "travel_m", *[f"subgoal_{o}" for o in OUTCOMES],
                       "waypoint_failures", "fell", "completed"]
        with open(self.timeline_path, "w", newline="") as f:
            csv.writer(f).writerow(self.fields)

        self.t0 = None
        self.t_complete = None
        self.explored_m2 = 0.0
        self.known_m2 = 0.0
        self.travel = 0.0
        self.last_xy = None
        self.falls = 0
        self.tipped = False
        self.recoveries = 0
        self.sub = {o: 0 for o in OUTCOMES}
        self.wp_fail = 0
        self.rows = []

        be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(OccupancyGrid, "/projected_map", self._map_cb, be)
        self.create_subscription(Odometry, odom_topic, self._odom_cb, be)
        self.create_subscription(String, "/nav_outcome", self._sub_cb, 10)
        self.create_subscription(String, "/waypoint_outcome", self._wp_cb, 10)
        self.create_subscription(Float32, "/runtime", self._runtime_cb, 10)
        self.create_subscription(Int32, "/fall_recoveries", self._recov_cb,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(period, self._tick)
        self.get_logger().info(f"logging to {self.timeline_path}")

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _map_cb(self, msg):
        data = np.asarray(msg.data, dtype=np.int16)
        cell = msg.info.resolution ** 2
        self.explored_m2 = float(((data >= 0) & (data < 50)).sum() * cell)
        self.known_m2 = float((data >= 0).sum() * cell)

    def _odom_cb(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        xy = np.array([p.x, p.y])
        if self.t0 is None:
            self.t0 = self._now()
        if self.last_xy is not None:
            self.travel += float(np.hypot(*(xy - self.last_xy)))
        self.last_xy = xy
        gz = projected_gravity_z(q.w, q.x, q.y, q.z)
        if gz > -0.5 and not self.tipped:
            self.tipped = True
            self.falls += 1
        elif gz < -0.8:
            self.tipped = False

    @property
    def fell(self):
        return self.falls > self.recoveries

    def _recov_cb(self, msg):
        self.recoveries = int(msg.data)

    def _sub_cb(self, msg):
        o = json.loads(msg.data).get("outcome")
        if o in self.sub:
            self.sub[o] += 1

    def _wp_cb(self, msg):
        if json.loads(msg.data).get("outcome") != "reached":
            self.wp_fail += 1

    def _runtime_cb(self, msg):
        if msg.data == 0.0 and self.t0 is not None and self.t_complete is None:
            self.t_complete = self._now() - self.t0
            self.get_logger().info(f"exploration completed at t={self.t_complete:.1f}s")

    def _tick(self):
        if self.t0 is None:
            return
        t = self._now() - self.t0
        row = [round(t, 2), round(self.explored_m2, 2), round(self.known_m2, 2), round(self.travel, 2),
               *[self.sub[o] for o in OUTCOMES], self.wp_fail, int(self.fell), int(self.t_complete is not None)]
        self.rows.append(row)
        with open(self.timeline_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        self._write_summary()

    def _write_summary(self):
        arr = np.array([[r[0], r[1], r[3]] for r in self.rows])  # t, explored, travel
        final = float(arr[-1, 1]) if len(arr) else 0.0

        def reach(frac, col):
            if final <= 0:
                return None
            hit = np.nonzero(arr[:, 1] >= frac * final)[0]
            return round(float(arr[hit[0], col]), 2) if len(hit) else None

        summary = {
            "run_name": self.run_name, "duration_s": round(float(arr[-1, 0]), 1) if len(arr) else 0.0,
            "explored_m2": round(final, 1), "travel_m": round(self.travel, 1),
            "completed": self.t_complete is not None,
            "completion_time_s": None if self.t_complete is None else round(self.t_complete, 1),
            "time_to_90pct_s": reach(0.9, 0), "dist_to_90pct_m": reach(0.9, 2),
            "time_to_99pct_s": reach(0.99, 0), "dist_to_99pct_m": reach(0.99, 2),
            "subgoal_outcomes": dict(self.sub), "waypoint_failures": self.wp_fail, "fell": self.fell,
            "falls": self.falls, "fall_recoveries": self.recoveries,
        }
        with open(self.summary_path, "w") as f:
            json.dump(summary, f, indent=2)


def main(args=None):
    rclpy.init(args=args)
    node = RunLoggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
