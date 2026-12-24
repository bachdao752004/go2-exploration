"""Revisit frontier filter: drop a frontier the robot has come back to several times without resolving it.

A frontier cell (a free map cell next to unknown cells) resolves within a scan or two once the robot is
next to it with a clear line of sight. Some never resolve from any reachable pose: cells along walls
the occupancy band (0.45-1.2 m) does not see, the edges of see-through fans behind window gaps or hollow
tunnel blocks. Every graph node near them keeps a non-zero utility, so ARiADNE+ keeps coming back:

    indoor_fullmap (2026-12-18): ER flat at 0.805 for ~1100 s sim while the robot went around
    three see-through fans outside the ground truth; the east wing was never entered.

A visit to a frontier voxel starts when the robot gets within `radius` of it, with a clear 2-D line of
sight, while it is a frontier, after having been farther than 2 x radius since the previous visit. After
`max_visits` visits the voxel is dropped for good: filter() removes it from every frontier set the
explorer uses (node utilities, the relaxed re-scoring, the save mode, the completion fallback).
Unlike stale_frontier.py (time in view), the count needs the robot to leave and come back, which a
frontier it is only passing by on the way to another target does not do.

Offline check on the campaign 19-25 snapshots (radius 2 m, 3 visits, without the line-of-sight
condition): never reached in any garage or forest run; reached in indoor_bounded2, tunnel_bounded,
tunnel_bounded3 and both indoor/tunnel full maps.

Pure Python, no ROS (test/test_revisit_frontier.py). Same interface as StaleFrontierFilter.
"""
from __future__ import annotations

import math

import numpy as np


class RevisitFrontierFilter:
    def __init__(self, cell: float, radius: float = 2.0, max_visits: int = 3):
        self.cell = float(cell)
        self.radius = float(radius)
        self.max_visits = int(max_visits)
        self.stale: set = set()
        self.pos: dict = {}       # key -> representative point (last seen)
        self.visits: dict = {}    # key -> visits so far
        self.near: dict = {}      # key -> a visit is in progress (within radius)
        self.armed: dict = {}     # key -> farther than 2 x radius since the last visit

    @property
    def exposure(self) -> dict:
        """Visit counts (named like StaleFrontierFilter's, for the planner's state dump)."""
        return self.visits

    def key(self, p):
        # same truncation as utils.frontier_down_sample, so a downsample voxel maps to exactly one key
        return (int(p[0] / self.cell), int(p[1] / self.cell))

    def update(self, frontiers, robot_xy, t: float, visible) -> list:
        """Count visits; returns the keys dropped in this call.

        frontiers: iterable of (x, y); visible(robot_xy, point) -> True if the 2-D line is clear.
        t is unused (kept for the StaleFrontierFilter interface).
        """
        present = {}
        for p in frontiers:
            present.setdefault(self.key(p), p)
        for k, p in present.items():
            self.pos[k] = p
        rx, ry = float(robot_xy[0]), float(robot_xy[1])
        robot = np.array([rx, ry])
        new = []
        for k, p in self.pos.items():
            if k in self.stale:
                continue
            d = math.hypot(p[0] - rx, p[1] - ry)
            if d >= 2.0 * self.radius:
                self.near[k] = False
                self.armed[k] = True
            elif d >= self.radius:
                self.near[k] = False
            elif (k in present and not self.near.get(k, False) and self.armed.get(k, True)
                  and visible(robot, np.asarray(p, dtype=float))):
                self.near[k] = True
                self.armed[k] = False
                v = self.visits.get(k, 0) + 1
                self.visits[k] = v
                if v >= self.max_visits:
                    self.stale.add(k)
                    new.append(k)
        return new

    def filter(self, frontiers) -> set:
        if not self.stale:
            return frontiers if isinstance(frontiers, set) else set(map(tuple, frontiers))
        return {tuple(p) for p in frontiers if self.key(p) not in self.stale}
