#!/usr/bin/env python3
"""Locomotion stress test for the Gazebo Go2: random commands from REASAN loco_1's training range, falls counted.

    started by ./run.sh gazebo with GZ_LOCO_TEST=<sim seconds> (no REASAN nodes, no explorer):
    loco_stress.py --duration 240 --seed 3 --out results/gazebo/loco_ab/<name>.json

Commands go to /cmd_vel (cmd_gate clamps them and passes them on once /loco_ready). Each segment draws
(vx, vy, wz) as go2_loco_env._reset_commands does: vx in [0, 2.5], vy in [-1.5, 1.5], wz in [-3, 3], each kept
with probability 0.8 / 0.5 / 0.5 (else 0), held for 0.5-3 s of sim time (training: 2-3 s; shorter segments stand
in for the faster changes of the REASAN filter). The same seed gives the same command sequence, so two runs
that differ in one setting (e.g. GZ_DC_MOTOR) see identical commands until one of them falls.
A fall = the base tipped (upright < 0.5) or below 0.15 m for 0.5 s of sim time; the test ends there or after
`duration` sim seconds of walking. Writes a JSON summary.
"""
import argparse
import json
import math
import random

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import Bool

CMD_RANGE = (2.5, 1.5, 3.0)
KEEP_PROB = (0.8, 0.5, 0.5)
SEGMENT_S = (0.5, 3.0)
UPRIGHT_MIN, FALLEN_Z, FALL_HOLD_S = 0.5, 0.15, 0.5


class LocoStress(Node):
    def __init__(self, duration, seed, out):
        super().__init__("loco_stress", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.duration, self.seed, self.out = duration, seed, out
        self.rng = random.Random(seed)
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self._odom, qos_profile_sensor_data)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Bool, "/loco_ready", self._ready, latched)
        self.ready = False
        self.pose = None            # (x, y, z, upright)
        self.t0 = None              # sim time walking started
        self.cmd = (0.0, 0.0, 0.0)
        self.seg_end = 0.0
        self.segments = 0
        self.dist = 0.0
        self.last_xy = None
        self.tipped_since = None
        self.done = False
        self.create_timer(0.05, self._tick)

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _ready(self, msg):
        self.ready = bool(msg.data)

    def _odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        upright = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)      # world z of the base z axis
        self.pose = (p.x, p.y, p.z, upright)
        if self.t0 is not None and not self.done:
            if self.last_xy is not None:
                step = math.hypot(p.x - self.last_xy[0], p.y - self.last_xy[1])
                if step > 0.03:
                    self.dist += step
                    self.last_xy = (p.x, p.y)
            else:
                self.last_xy = (p.x, p.y)

    def _draw(self, now):
        c = [self.rng.uniform(-r, r) if self.rng.random() < k else 0.0 for r, k in zip(CMD_RANGE, KEEP_PROB)]
        c[0] = abs(c[0])
        self.cmd = tuple(c)
        self.seg_end = now + self.rng.uniform(*SEGMENT_S)
        self.segments += 1

    def _finish(self, fell, now):
        self.done = True
        self.pub.publish(Twist())
        x, y, z, up = self.pose if self.pose else (None,) * 4
        summary = {"seed": self.seed, "duration_s": self.duration, "walk_s": round(now - self.t0, 1),
                   "dist_m": round(self.dist, 1), "fell": fell, "segments": self.segments,
                   "end_pose": [round(v, 3) for v in (x, y, z, up)] if self.pose else None,
                   "last_cmd": [round(v, 2) for v in self.cmd]}
        with open(self.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[loco_stress] {summary}", flush=True)

    def _tick(self):
        if self.done or self.pose is None:
            return
        now = self._now()
        if not self.ready:
            return
        if self.t0 is None:
            self.t0 = now
            self._draw(now)
            print(f"[loco_stress] walking for {self.duration:g} s sim, seed {self.seed}", flush=True)
        _, _, z, up = self.pose
        if up < UPRIGHT_MIN or z < FALLEN_Z:
            self.tipped_since = self.tipped_since if self.tipped_since is not None else now
            if now - self.tipped_since >= FALL_HOLD_S:
                self._finish(True, now)
                return
        else:
            self.tipped_since = None
        if now - self.t0 >= self.duration:
            self._finish(False, now)
            return
        if now >= self.seg_end:
            self._draw(now)
        t = Twist()
        t.linear.x, t.linear.y, t.angular.z = self.cmd
        self.pub.publish(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=240.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rclpy.init()
    node = LocoStress(a.duration, a.seed, a.out)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
