"""Reachable frontier filter: only frontiers the robot can actually drive up to count.

The ARiADNE+ graph connects nodes with a straight-line check through free map cells, without the robot's
width. A see-through fan (free cells the LiDAR saw through a window gap or a hollow wall) joined to a
corridor by a gap of one or two cells therefore becomes part of the graph:

    indoor_fullmap (2026-12-18/19): 14 of 22 graph nodes inside the west fan, which is connected to the
    corridor in the 2-D map but not with 0.35 m clearance; their utility (the fan's edges) kept the
    policy circling at ER ~0.79-0.80 for >1000 s sim. The robot never gets near those frontiers, so the
    revisit filter (2 m) and the stale filter (line of sight within 8 / 12.8 m) never fire.

Each planning step this filter takes the known free cells with robot_radius clearance from obstacles and
unknown space (the sub-goal splitter's grid rule), keeps the 8-connected component that holds the robot,
and drops every frontier cell farther than approach_m from it. A frontier cell borders unknown space and
has no clearance itself, so approach_m (> robot_radius + a cell) lets ordinary frontiers at the end of a
corridor through. Recomputed from the current map every step: nothing is dropped for good.

Wraps another frontier filter (the revisit filter): update() and the stale set go to it, filter() applies
both. Pure numpy/scipy, no ROS (test/test_reachable_frontier.py).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


class ReachableFrontierFilter:
    def __init__(self, inner=None, robot_radius: float = 0.35, approach_m: float = 1.6,
                 free=0, snap_m: float = 1.0):
        self.inner = inner
        self.robot_radius = float(robot_radius)
        self.approach_m = float(approach_m)
        self.free = free
        self.snap_m = float(snap_m)
        self.near = None            # bool grid: within approach_m of the robot's reachable component
        self.origin = None          # (x, y, cell) of the grid, planner MapInfo convention
        self.dropped_last = 0

    # the planner logs and dumps the inner filter's permanent drops
    @property
    def stale(self):
        return self.inner.stale if self.inner is not None else set()

    @property
    def exposure(self):
        return self.inner.exposure if self.inner is not None else {}

    def set_map(self, map_info, robot_xy):
        """Recompute the reachable area for this planning step (map_info: planner MapInfo)."""
        grid = map_info.map
        cell = float(map_info.cell_size)
        blocked = grid != self.free
        clearance = ndimage.distance_transform_edt(~blocked) * cell - 0.5 * cell
        passable = clearance >= self.robot_radius
        h, w = grid.shape
        c0 = int(round((robot_xy[0] - map_info.map_origin_x) / cell))
        r0 = int(round((robot_xy[1] - map_info.map_origin_y) / cell))
        start = self._nearest(passable, r0, c0, int(np.ceil(self.snap_m / cell)))
        if start is None:
            self.near = None   # robot not on a passable cell (pushed against a wall): filter nothing
            return
        labels, _ = ndimage.label(passable, structure=np.ones((3, 3)))
        reach = labels == labels[start]
        dist = ndimage.distance_transform_edt(~reach) * cell
        self.near = dist <= self.approach_m
        self.origin = (map_info.map_origin_x, map_info.map_origin_y, cell)

    def update(self, frontiers, robot_xy, t, visible) -> list:
        return self.inner.update(frontiers, robot_xy, t, visible) if self.inner is not None else []

    def filter(self, frontiers) -> set:
        out = self.inner.filter(frontiers) if self.inner is not None else frontiers
        if self.near is None:
            return out if isinstance(out, set) else set(map(tuple, out))
        ox, oy, cell = self.origin
        h, w = self.near.shape
        kept = set()
        for p in out:
            c = int(round((p[0] - ox) / cell))
            r = int(round((p[1] - oy) / cell))
            if 0 <= r < h and 0 <= c < w and self.near[r, c]:
                kept.add(tuple(p))
        self.dropped_last = len(out) - len(kept)
        return kept

    @staticmethod
    def _nearest(passable, r0, c0, max_cells):
        h, w = passable.shape
        if 0 <= r0 < h and 0 <= c0 < w and passable[r0, c0]:
            return (r0, c0)
        best, best_d = None, np.inf
        for r in range(max(0, r0 - max_cells), min(h, r0 + max_cells + 1)):
            for c in range(max(0, c0 - max_cells), min(w, c0 + max_cells + 1)):
                if passable[r, c]:
                    d = (r - r0) ** 2 + (c - c0) ** 2
                    if d < best_d:
                        best, best_d = (r, c), d
        return best if best_d <= max_cells ** 2 else None
