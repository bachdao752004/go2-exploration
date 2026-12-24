"""Frontier fallback: do not report 'Exploration Completed' while the map still has a reachable frontier.

ARiADNE+ stops when no node of its graph sees more than MIN_UTILITY frontier cells. The graph lives on a
NODE_RESOLUTION lattice and a node's utility only counts frontier cells it has line of sight to within
UTILITY_RANGE, so a frontier can be invisible to every node while the map is far from explored:

    indoor_bounded3 / tunnel_bounded3 (campaign 19): spawn at the dead end of a ~2 m corridor; the
    corridor turns out of sight of all nodes, utilities stay 0 (even with relax_utility at threshold 0)
    and the planner stopped at ER 0.08 / 0.05 after 6 s / 38 s of sim time.

This module picks, at that moment, the frontier nearest to the robot along the known free space and
returns a goal cell next to it; the ROS node sends it like a save-mode waypoint and gives the graph
another chance from there. Only frontiers that a graph node could have counted are considered:
more than MIN_UTILITY frontier cells within NODE_RESOLUTION. The frontier voxels around a target are not
chosen again once the robot went there (or could not get there), so the fallback always ends. That includes
voxels that were gone when the robot arrived: wall specks flicker (resolved while the robot is close, back
once it leaves), and in indoor_fullmap (campaign 34) keeping them made the stall fallback hop up and down one
corridor between the same specks (30 trips, 570 m) instead of moving on to the unexplored wing.

route() turns the path to the goal into waypoints at most a sub-goal spacing apart, each in straight line of
sight of the previous one through cells with robot_radius clearance: the goal can be tens of metres away
behind walls, and with the navigator driving straight at its waypoint (interface 'direct' mode) only a
line-of-sight waypoint is reachable.

Pure numpy/scipy, no ROS (tested in test/test_frontier_fallback.py).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


class FrontierFallback:
    def __init__(self, robot_radius: float = 0.35, support_radius: float = 4.0, min_support: int = 3,
                 frontier_cell: float = 0.8, approach_m: float = 1.6):
        """robot_radius: clearance a goal cell needs (same rule as the sub-goal splitter's grid).
        support_radius, min_support: a frontier counts if >= min_support frontier cells (itself included)
        lie within support_radius (the planner passes NODE_RESOLUTION and MIN_UTILITY + 1).
        frontier_cell: frontier downsampling voxel (identity of a frontier cell across map updates).
        approach_m: the goal is the reachable cell nearest (along the path) within this distance of the
        frontier; the frontier cell itself borders unknown space and has no clearance."""
        self.robot_radius = robot_radius
        self.support_radius = support_radius
        self.min_support = min_support
        self.frontier_cell = frontier_cell
        self.approach_m = approach_m
        self.given_up: set[tuple[int, int]] = set()   # frontier voxels never chosen again
        self.pending: set[tuple[int, int]] = set()    # voxels around the current target
        self._last = None   # (passable, idx, predecessors, start cell, goal cell, origin, cell) of target()

    # ------------------------------------------------------------------ public
    def target(self, grid: np.ndarray, origin_x: float, origin_y: float, cell: float, robot_xy, frontiers,
               free=0, occupied=100, support_from=None):
        """(goal (x, y), frontier (x, y), path length m) for the nearest worthwhile reachable frontier, or
        None (exploration is done). The goal is a cell with robot_radius clearance next to the frontier.

        grid: occupancy [row=y, col=x], cell centres at origin + k * cell (planner MapInfo convention).
        frontiers: iterable of (x, y) frontier coordinates (get_frontier_in_map, after any filter): the
        candidates. support_from: every frontier coordinate of the map (get_frontier_in_map, no filter), what
        the support count runs over; default: frontiers. With the reachable-frontier filter on, the candidates
        early in a run can be a handful of cells next to the robot whose neighbours were all filtered out
        (garage_bounded2 spawn1, campaign 33: 3 candidates, no support, 'Exploration Completed' at ER 0.09)."""
        fr = np.asarray(list(frontiers), dtype=float).reshape(-1, 2)
        if len(fr) == 0:
            return None
        keys = [self._key(f) for f in fr]
        keep = np.array([k not in self.given_up for k in keys])
        if not keep.any():
            return None
        fr_all = fr if support_from is None else np.asarray(list(support_from), dtype=float).reshape(-1, 2)
        if len(fr_all) == 0:
            fr_all = fr
        fr, keys = fr[keep], [k for k, ok in zip(keys, keep) if ok]
        # support counts every current frontier cell (given-up ones included): it measures how much
        # unknown boundary is there, not what is left to try
        d2 = ((fr[:, None, :] - fr_all[None, :, :]) ** 2).sum(-1)
        support = (d2 <= self.support_radius ** 2).sum(1)
        ok = support >= self.min_support
        if not ok.any():
            return None
        fr, keys = fr[ok], [k for k, good in zip(keys, ok) if good]

        geo = self._geodesic(grid, origin_x, origin_y, cell, robot_xy, free, occupied)
        if geo is None:
            return None
        dist, passable, idx, pred, start = geo
        h, w = grid.shape
        r_cells = int(np.ceil(self.approach_m / cell))
        best = (np.inf, None, None)
        for f in fr:
            c0 = int(round((f[0] - origin_x) / cell))
            r0 = int(round((f[1] - origin_y) / cell))
            ra, rb = max(0, r0 - r_cells), min(h, r0 + r_cells + 1)
            ca, cb = max(0, c0 - r_cells), min(w, c0 + r_cells + 1)
            if ra >= rb or ca >= cb:
                continue
            win = dist[ra:rb, ca:cb]
            rr, cc = np.mgrid[ra:rb, ca:cb]
            near = (rr - r0) ** 2 + (cc - c0) ** 2 <= r_cells ** 2
            win = np.where(near, win, np.inf)
            k = np.argmin(win)
            if win.flat[k] < best[0]:
                best = (win.flat[k], (rr.flat[k], cc.flat[k]), f)
        if not np.isfinite(best[0]):
            return None
        (r, c), f = best[1], best[2]
        self.pending = {self._key(g) for g in fr_all if np.hypot(*(g - f)) <= self.support_radius}
        self._last = (passable, idx, pred, start, (r, c), (origin_x, origin_y), cell)
        goal = np.array([origin_x + c * cell, origin_y + r * cell])
        return goal, f, float(best[0])

    def route(self, max_step: float = 3.2):
        """Waypoints (x, y) from the robot to the goal of the last target() call, goal last: each one the
        farthest cell of the shortest path within max_step (m) of the previous one and in straight line of
        sight of it through passable cells. [] if there is no target."""
        if self._last is None:
            return []
        passable, idx, pred, start, goal, (ox, oy), cell = self._last
        node_rc = np.argwhere(passable)            # node index -> (r, c), same order as idx
        path = []
        k = int(idx[goal])
        k_start = int(idx[start])
        while k >= 0:
            path.append(tuple(node_rc[k]))
            if k == k_start:
                break
            k = int(pred[k])
        path.reverse()
        if not path or path[0] != tuple(start):
            return []
        out, i = [], 0
        step_cells = max_step / cell
        while i < len(path) - 1:
            j = i + 1
            while (j + 1 < len(path)
                   and np.hypot(path[j + 1][0] - path[i][0], path[j + 1][1] - path[i][1]) <= step_cells
                   and self._line_clear(passable, path[i], path[j + 1])):
                j += 1
            out.append(path[j])
            i = j
        return [np.array([ox + c * cell, oy + r * cell]) for r, c in out]

    def finish(self, frontiers=None):
        """The robot got to the target: none of the frontier voxels around it is chosen again, whether or not
        they are still frontiers now (a resolved one that comes back is a flickering speck). frontiers: unused,
        kept for callers."""
        self.given_up |= self.pending
        self.pending = set()

    def abandon(self):
        """The robot could not get to the target: none of its frontier voxels is chosen again."""
        self.given_up |= self.pending
        self.pending = set()

    def cancel(self):
        """The trip ended for a reason that says nothing about the target (the robot fell, a planning error):
        its frontier voxels stay candidates."""
        self.pending = set()

    # ------------------------------------------------------------------ internals
    def _key(self, f):
        return int(np.floor(f[0] / self.frontier_cell)), int(np.floor(f[1] / self.frontier_cell))

    def _geodesic(self, grid, ox, oy, cell, robot_xy, free, occupied):
        """Path length (m) from the robot to every cell with robot_radius clearance from obstacles and
        unknown space (8-connected, known free space only); inf where unreachable. Returns
        (distance grid, passable mask, node index grid (-1 = not passable), dijkstra predecessors, start cell)
        or None if no passable cell lies within 1 m of the robot."""
        blocked = grid != free
        clearance = distance_transform_edt(~blocked) * cell - 0.5 * cell
        passable = clearance >= self.robot_radius
        h, w = grid.shape
        c0 = int(round((robot_xy[0] - ox) / cell))
        r0 = int(round((robot_xy[1] - oy) / cell))
        start = self._nearest_passable(passable, r0, c0, int(np.ceil(1.0 / cell)))
        if start is None:
            return None
        idx = -np.ones((h, w), dtype=np.int64)
        idx[passable] = np.arange(passable.sum())
        rows, cols, wts = [], [], []
        # each 8-neighbour pair once: cell (r, c) -> (r + dr, c + dc), dr in {0, 1}
        for dr, dc, wt in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, np.sqrt(2)), (1, -1, np.sqrt(2))):
            ia = idx[0:h - dr, max(0, -dc):w - max(0, dc)]
            ib = idx[dr:h, max(0, dc):w + min(0, dc)]
            m = (ia >= 0) & (ib >= 0)
            rows.append(ia[m]); cols.append(ib[m]); wts.append(np.full(m.sum(), wt * cell))
        n = int(passable.sum())
        g = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
        d, pred = dijkstra(g, directed=False, indices=int(idx[start]), return_predecessors=True)
        out = np.full((h, w), np.inf)
        out[passable] = d
        return out, passable, idx, pred, start

    @staticmethod
    def _line_clear(passable, a, b):
        """Every cell the segment a -> b (r, c) passes through is passable (sampled at <= 1/3 cell)."""
        n = int(np.ceil(3 * max(abs(b[0] - a[0]), abs(b[1] - a[1])))) + 1
        rr = np.rint(np.linspace(a[0], b[0], n)).astype(int)
        cc = np.rint(np.linspace(a[1], b[1], n)).astype(int)
        return bool(passable[rr, cc].all())

    @staticmethod
    def _nearest_passable(passable, r0, c0, max_cells):
        h, w = passable.shape
        best, best_d = None, np.inf
        for r in range(max(0, r0 - max_cells), min(h, r0 + max_cells + 1)):
            for c in range(max(0, c0 - max_cells), min(w, c0 + max_cells + 1)):
                if passable[r, c]:
                    d = (r - r0) ** 2 + (c - c0) ** 2
                    if d < best_d:
                        best, best_d = (r, c), d
        return best
