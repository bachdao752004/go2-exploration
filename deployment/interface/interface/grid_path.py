"""Grid path utilities for the sub-goal splitter (pure numpy/scipy, no ROS).

Grid convention: occupancy array (H, W) indexed [row, col] = [y, x] like nav_msgs/OccupancyGrid
(value -1 unknown, 0..100 occupancy). World <-> cell via (origin_x, origin_y, resolution).
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

SQRT2 = 1.4142135623730951
_NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


@dataclass
class Grid:
    occ: np.ndarray  # int8/int16 (H, W): -1 unknown, 0..100
    origin_x: float
    origin_y: float
    resolution: float

    def to_cell(self, xy) -> tuple[int, int]:
        c = int(np.floor((xy[0] - self.origin_x) / self.resolution))
        r = int(np.floor((xy[1] - self.origin_y) / self.resolution))
        return r, c

    def to_world(self, rc) -> np.ndarray:
        return np.array([self.origin_x + (rc[1] + 0.5) * self.resolution,
                         self.origin_y + (rc[0] + 0.5) * self.resolution])

    def inside(self, rc) -> bool:
        return 0 <= rc[0] < self.occ.shape[0] and 0 <= rc[1] < self.occ.shape[1]


def passable_mask(grid: Grid, robot_radius: float, occupied_threshold: int = 50,
                  allow_unknown: bool = False) -> np.ndarray:
    """Cells whose centre is >= robot_radius from the nearest obstacle cell's EDGE (and unknown, unless
    allowed). The EDT gives centre-to-centre distance; an obstacle cell extends half a cell towards us."""
    blocked = grid.occ >= occupied_threshold
    if not allow_unknown:
        blocked |= grid.occ < 0
    clearance = distance_transform_edt(~blocked) * grid.resolution - 0.5 * grid.resolution
    return clearance >= robot_radius


def nearest_passable(passable: np.ndarray, rc, max_cells: int) -> tuple[int, int] | None:
    if 0 <= rc[0] < passable.shape[0] and 0 <= rc[1] < passable.shape[1] and passable[rc]:
        return tuple(rc)
    r0, c0 = rc
    best, best_d = None, np.inf
    for r in range(max(0, r0 - max_cells), min(passable.shape[0], r0 + max_cells + 1)):
        for c in range(max(0, c0 - max_cells), min(passable.shape[1], c0 + max_cells + 1)):
            if passable[r, c]:
                d = (r - r0) ** 2 + (c - c0) ** 2
                if d < best_d:
                    best, best_d = (r, c), d
    return best if best_d <= max_cells ** 2 else None


def astar(passable: np.ndarray, start, goal, max_expand: int = 400000):
    """8-connected A*, no corner cutting. Returns list of (r, c) or None."""
    H, W = passable.shape
    start, goal = tuple(start), tuple(goal)
    if not (passable[start] and passable[goal]):
        return None
    g = {start: 0.0}
    prev = {start: None}
    q = [(0.0, 0.0, start)]
    n = 0
    while q:
        _, gc, u = heapq.heappop(q)
        if u == goal:
            path = [u]
            while prev[path[-1]] is not None:
                path.append(prev[path[-1]])
            return path[::-1]
        if gc > g[u]:
            continue
        n += 1
        if n > max_expand:
            return None
        for dr, dc in _NB8:
            v = (u[0] + dr, u[1] + dc)
            if not (0 <= v[0] < H and 0 <= v[1] < W) or not passable[v]:
                continue
            if dr and dc and not (passable[u[0] + dr, u[1]] and passable[u[0], u[1] + dc]):
                continue
            nv = gc + (SQRT2 if dr and dc else 1.0)
            if nv < g.get(v, np.inf):
                g[v] = nv
                prev[v] = u
                h = np.hypot(v[0] - goal[0], v[1] - goal[1])
                heapq.heappush(q, (nv + h, nv, v))
    return None


def line_free(passable: np.ndarray, a, b) -> bool:
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 2 + 1
    rr = np.round(np.linspace(a[0], b[0], n)).astype(int)
    cc = np.round(np.linspace(a[1], b[1], n)).astype(int)
    return bool(passable[rr, cc].all())


def simplify(passable: np.ndarray, path):
    """Line-of-sight shortcutting -> corner cells (first and last kept)."""
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not line_free(passable, path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return out


def cut_subgoals(corners_xy: np.ndarray, max_spacing: float, turn_split_deg: float = 60.0) -> np.ndarray:
    """Sub-goals along a polyline (world xy, first point = robot position, not returned).

    Corners with heading change > turn_split_deg become sub-goals; in between, points are placed
    every max_spacing of arc length (arc >= chord, so consecutive sub-goals are <= max_spacing
    apart). The last point (the waypoint) is always returned.
    """
    pts = np.asarray(corners_xy, dtype=float).reshape(-1, 2)
    if len(pts) < 2:
        return np.zeros((0, 2))
    sharp = set()
    for i in range(1, len(pts) - 1):
        a, b = pts[i] - pts[i - 1], pts[i + 1] - pts[i]
        turn = np.angle(np.exp(1j * (np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0]))))
        if np.degrees(abs(turn)) > turn_split_deg:
            sharp.add(i)
    out = []
    since = 0.0  # arc length since the last emitted point
    for i in range(1, len(pts)):
        seg = pts[i] - pts[i - 1]
        L = float(np.hypot(*seg))
        s = 0.0
        while L - s > 1e-9 and since + (L - s) > max_spacing + 1e-9:
            s += max_spacing - since
            out.append(pts[i - 1] + seg * (s / L))
            since = 0.0
        since += L - s
        if i in sharp or i == len(pts) - 1:
            if not out or np.hypot(*(out[-1] - pts[i])) > 1e-6:
                out.append(pts[i].copy())
            since = 0.0
    return np.array(out).reshape(-1, 2)


def plan_subgoals(grid: Grid, start_xy, goal_xy, robot_radius: float, max_spacing: float,
                  turn_split_deg: float = 60.0, snap_m: float = 1.0):
    """A* (known free space first, then allowing unknown) -> simplified corners -> sub-goals.

    Returns (subgoals (N,2), corners (M,2), mode) with mode in {'known', 'unknown', 'straight'};
    'straight' means no grid path was found and the segment is just cut evenly (logged by caller).
    """
    start_xy, goal_xy = np.asarray(start_xy, float), np.asarray(goal_xy, float)
    snap = max(1, int(round(snap_m / grid.resolution)))
    for mode, allow_unknown in (("known", False), ("unknown", True)):
        passable = passable_mask(grid, robot_radius, allow_unknown=allow_unknown)
        s = nearest_passable(passable, grid.to_cell(start_xy), snap)
        g = nearest_passable(passable, grid.to_cell(goal_xy), snap)
        if s is None or g is None:
            continue
        path = astar(passable, s, g)
        if path is None:
            continue
        corners = np.array([grid.to_world(rc) for rc in simplify(passable, path)])
        if passable[grid.to_cell(goal_xy)]:
            corners[-1] = goal_xy  # keep the planner's waypoint exactly when it is itself passable
        start_cell = grid.to_cell(start_xy)
        if grid.inside(start_cell) and passable[start_cell]:
            corners[0] = start_xy
            return cut_subgoals(corners, max_spacing, turn_split_deg), corners, mode
        # robot is inside the inflation zone (e.g. pushed next to a wall): first get back to the
        # nearest safe cell, then follow the path from there
        escape = corners[0].copy()
        rest = cut_subgoals(corners, max_spacing, turn_split_deg)
        return np.vstack([escape[None], rest]), np.vstack([start_xy[None], corners]), mode
    corners = np.stack([start_xy, goal_xy])
    return cut_subgoals(corners, max_spacing, turn_split_deg), corners, "straight"
