"""Unresolvable-frontier filter (pure Python, no ROS).

A frontier cell is a free map cell next to unknown cells. When the robot stands near it with a clear
line of sight in the 2-D map, the LiDAR resolves it within a scan or two. Some frontier cells never
resolve, whatever the robot does:
    - Gazebo tunnel blocks are hollow, thin-walled meshes; the LiDAR sees through some wall faces,
      so the map gets a fan of free cells inside the block whose edges stay frontier for good
      (tunnel_central: the explorer revisited them for ~520 s sim with the explored rate flat);
    - on a real robot: glass, mesh fences, cells under overhangs, holes in the occupancy band.
Every node that "sees" such cells keeps a non-zero utility, and the policy (and the loop guard,
which goes to the nearest frontier) returns to them again and again.

Exposure: per frontier voxel (the FRONTIER_CELL_SIZE downsample voxel, so the key does not change
when the downsampled representative point moves within it), the planner accumulates the sim time
during which the voxel is a frontier, within `near_dist` of the robot, and in 2-D line of sight
from it. A voxel whose exposure reaches `max_exposure_s` is stale: filter() drops it from every
frontier set the explorer uses (node utilities, the relaxed re-scoring, the loop guard), so nodes
whose only frontiers are stale fall to zero utility. Stale voxels stay stale. Exposure of a voxel
that stops being a frontier (resolved, or out of the planner's local map) is forgotten.
"""
from __future__ import annotations

import math

import numpy as np


class StaleFrontierFilter:
    def __init__(self, cell: float, near_dist: float = 8.0, max_exposure_s: float = 10.0,
                 max_dt: float = 1.0):
        self.cell = float(cell)
        self.near_dist = float(near_dist)
        self.max_exposure_s = float(max_exposure_s)
        self.max_dt = float(max_dt)  # one long planner gap must not count as a long look
        self.exposure: dict = {}
        self.stale: set = set()
        self.t_last = None

    def key(self, p):
        # same truncation as utils.frontier_down_sample, so a downsample voxel maps to exactly one key
        return (int(p[0] / self.cell), int(p[1] / self.cell))

    def update(self, frontiers, robot_xy, t: float, visible) -> list:
        """Accumulate exposure; returns the keys that became stale in this call.

        frontiers: iterable of (x, y); visible(robot_xy, point) -> True if the 2-D line is clear.
        """
        dt = 0.0 if self.t_last is None else min(max(t - self.t_last, 0.0), self.max_dt)
        self.t_last = t
        by_key = {}
        for p in frontiers:
            by_key.setdefault(self.key(p), p)
        for k in [k for k in self.exposure if k not in by_key]:
            del self.exposure[k]
        rx, ry = float(robot_xy[0]), float(robot_xy[1])
        new = []
        for k, p in by_key.items():
            if k in self.stale or math.hypot(p[0] - rx, p[1] - ry) > self.near_dist:
                continue
            if not visible(np.array([rx, ry]), np.asarray(p, dtype=float)):
                continue
            e = self.exposure.get(k, 0.0) + dt
            self.exposure[k] = e
            if e >= self.max_exposure_s:
                self.stale.add(k)
                del self.exposure[k]
                new.append(k)
        return new

    def filter(self, frontiers) -> set:
        if not self.stale:
            return frontiers if isinstance(frontiers, set) else set(map(tuple, frontiers))
        return {tuple(p) for p in frontiers if self.key(p) not in self.stale}
