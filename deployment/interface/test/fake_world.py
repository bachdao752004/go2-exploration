"""Fake 2D world for the step-9 gate (no Isaac): closes the loop
ARiADNE planner -> subgoal_splitter -> (fake navigator) -> outcome_monitor -> planner.

The fake navigator drives a holonomic disc robot at /navigation_goal (speed v); at walls it slides
(tries +-30/60/90 deg deviations that still reduce the distance) like a minimal local planner. With --block-prob p, each new sub-goal is "blocked" with
probability p (robot does not move), to exercise BLOCKED -> edge masking -> replanning.
Publishes /clock (time scaled by --speedup; run the other nodes with use_sim_time:=true),
/odom, /projected_map (ray-cast belief, 0.4 m cells). Logs a summary JSON at the end.

    python fake_world.py --map <cogniplan png> --duration 600 --speedup 4 --block-prob 0.2
"""
import argparse
import json
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid, Odometry
from PIL import Image
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String

CELL = 0.4


class FakeWorld(Node):
    def __init__(self, a):
        super().__init__("fake_world")
        img = np.asarray(Image.open(a.map).convert("L")).astype(int)
        self.free = (img > 150) | ((img <= 80) & (img >= 50))
        start = np.argwhere(img == 208)
        r, c = start[len(start) // 2]
        self.origin = np.array([-(c + 0.5) * CELL, -(r + 0.5) * CELL])  # robot starts at (0, 0)
        self.pos = np.zeros(2)
        self.belief = np.full(self.free.shape, -1, np.int8)
        self.a = a
        self.rng = np.random.default_rng(a.seed)
        self.goal = None
        self.goal_blocked = False
        self.sim_t = 0.0
        self.travel = 0.0
        self.events = {"subgoal": {}, "waypoint": {}}
        self.waypoints = 0
        self.clock_pub = self.create_publisher(Clock, "/clock", 10)
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.map_pub = self.create_publisher(OccupancyGrid, "/projected_map", 10)
        self.create_subscription(Point, "/navigation_goal", self._goal_cb, 10)
        self.create_subscription(String, "/nav_outcome", lambda m: self._count("subgoal", m), 10)
        self.create_subscription(String, "/waypoint_outcome", lambda m: self._count("waypoint", m), 10)
        from geometry_msgs.msg import PointStamped
        self.create_subscription(PointStamped, "/way_point", self._wp_cb, 10)
        self.dt = 0.05
        self.k = 0
        self.wall_t0 = time.time()
        self._sense()
        self.create_timer(self.dt / a.speedup, self._tick)  # wall-clock timer

    def _wp_cb(self, _):
        self.waypoints += 1

    def _count(self, kind, msg):
        o = json.loads(msg.data)["outcome"]
        self.events[kind][o] = self.events[kind].get(o, 0) + 1

    def _goal_cb(self, msg):
        self.goal = np.array([msg.x, msg.y])
        self.goal_blocked = self.rng.uniform() < self.a.block_prob

    def cell(self, xy):
        c = np.floor((xy[..., 0] - self.origin[0]) / CELL).astype(int)
        r = np.floor((xy[..., 1] - self.origin[1]) / CELL).astype(int)
        return r, c

    def is_free(self, xy):
        r, c = self.cell(np.asarray(xy))
        ok = (r >= 0) & (r < self.free.shape[0]) & (c >= 0) & (c < self.free.shape[1])
        return bool(ok and self.free[r, c])

    def _clear(self, xy):
        return all(self.is_free(xy + self.a.radius * np.array([np.cos(t), np.sin(t)]))
                   for t in np.linspace(0, 2 * np.pi, 8, endpoint=False))

    def _sense(self):
        ang = np.radians(np.arange(0, 360, 0.5))
        dist = np.arange(0, self.a.sensor_range, CELL / 2)
        pts = self.pos[None, None] + dist[None, :, None] * np.stack([np.cos(ang), np.sin(ang)], -1)[:, None]
        r, c = self.cell(pts)
        inside = (r >= 0) & (r < self.free.shape[0]) & (c >= 0) & (c < self.free.shape[1])
        r, c = np.clip(r, 0, self.free.shape[0] - 1), np.clip(c, 0, self.free.shape[1] - 1)
        hit = ~self.free[r, c] | ~inside
        first = np.where(hit.any(1), hit.argmax(1), hit.shape[1])
        for i in range(len(ang)):
            n = first[i]
            self.belief[r[i, :n], c[i, :n]] = 0
            if n < hit.shape[1] and inside[i, n]:
                self.belief[r[i, n], c[i, n]] = 100

    def stamp(self):
        s = int(self.sim_t)
        return Time(sec=s, nanosec=int((self.sim_t - s) * 1e9))

    def _tick(self):
        self.sim_t += self.dt
        self.k += 1
        self.clock_pub.publish(Clock(clock=self.stamp()))
        if self.goal is not None and not self.goal_blocked:
            d = self.goal - self.pos
            n = np.hypot(*d)
            if n > 0.05:
                # minimal local avoidance (REASAN nav is a local planner): go straight if possible,
                # otherwise slide along the obstacle with the deviation that still makes progress
                step_len = min(self.a.speed * self.dt, n)
                base = np.arctan2(d[1], d[0])
                for dev in (0, 30, -30, 60, -60, 90, -90):
                    ang = base + np.radians(dev)
                    step = step_len * np.array([np.cos(ang), np.sin(ang)])
                    nxt = self.pos + step
                    if np.hypot(*(self.goal - nxt)) >= n and dev != 0:
                        continue
                    if self._clear(nxt):
                        self.travel += np.hypot(*step)
                        self.pos = nxt
                        break
        od = Odometry()
        od.header.frame_id, od.child_frame_id = "map", "base"
        od.header.stamp = self.stamp()
        od.pose.pose.position.x, od.pose.pose.position.y = float(self.pos[0]), float(self.pos[1])
        od.pose.pose.orientation.w = 1.0
        self.odom_pub.publish(od)
        if self.k % int(0.5 / self.dt) == 0:  # 2 Hz map
            self._sense()
            m = OccupancyGrid()
            m.header.frame_id, m.header.stamp = "map", self.stamp()
            m.info.resolution = CELL
            m.info.width, m.info.height = self.free.shape[1], self.free.shape[0]
            m.info.origin.position.x, m.info.origin.position.y = float(self.origin[0]), float(self.origin[1])
            m.info.origin.orientation.w = 1.0
            m.data = self.belief.ravel().tolist()
            self.map_pub.publish(m)
        if self.k % int(10 / self.dt) == 0:
            self.get_logger().info(self.summary_str())
        if self.sim_t >= self.a.duration:
            self.get_logger().info("FINAL " + self.summary_str())
            raise SystemExit

    def summary(self):
        explored = float(((self.belief == 0) & self.free).sum() / self.free.sum())
        return {"sim_t": round(self.sim_t, 1), "explored": round(explored, 3), "travel_m": round(self.travel, 1),
                "waypoint_msgs": self.waypoints, **self.events}

    def summary_str(self):
        return json.dumps(self.summary())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--duration", type=float, default=600.0, help="sim seconds")
    ap.add_argument("--speedup", type=float, default=4.0)
    ap.add_argument("--speed", type=float, default=0.6)
    ap.add_argument("--radius", type=float, default=0.3)
    ap.add_argument("--sensor-range", type=float, default=16.0)
    ap.add_argument("--block-prob", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rclpy.init()
    node = FakeWorld(a)
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    finally:
        print("SUMMARY", node.summary_str(), flush=True)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
