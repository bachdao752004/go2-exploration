"""Sub-goal splitter state machine (pure Python, no ROS). See docs/HUONG_DAN_TRIEN_KHAI.md step 9a.

ARiADNE publishes a waypoint (a graph node up to ~12 m away, re-published at 2.5 Hz). REASAN nav is
only reliable up to `reliable_range`, so the waypoint is reached through sub-goals:

    waypoint -> A* on the inflated occupancy grid -> corners -> sub-goals <= spacing apart
             (spacing = spacing_factor * reliable_range, extra cut at turns > turn_split_deg)

Anti-jitter: a new waypoint within same_waypoint_tol of the current one keeps the plan. Otherwise
the plan is rebuilt, but if the robot is already past half of the active sub-goal leg, that
sub-goal is kept as the first one and the new plan starts from it.

Direct mode (`direct`): no grid path and no cutting; the waypoint itself is the only sub-goal and REASAN nav
finds its own way there (it sees the goal direction, clamped to 3 m, and avoids obstacles with its rays).
ARiADNE waypoints are graph neighbours, normally in line of sight and a few metres away. Outcomes are
aggregated as below, so the planner still learns about blocked / timed-out waypoints.

Per-sub-goal outcomes (from the outcome monitor) are aggregated into per-waypoint outcomes:
    reached on the last sub-goal          -> waypoint 'reached'
    blocked / timeout / fell on any leg   -> waypoint <outcome> (plan dropped until a new waypoint)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .grid_path import Grid, plan_subgoals


@dataclass
class SplitterParams:
    reliable_range: float = 4.0  # m; PLACEHOLDER until step 3 (fit_outcome_model.py)
    spacing_factor: float = 0.8
    turn_split_deg: float = 60.0
    robot_radius: float = 0.35
    same_waypoint_tol: float = 2.0
    snap_m: float = 1.0
    retry_after_msgs: int = 10  # ignore a just-failed waypoint for this many re-sends (~4 s at 2.5 Hz)
    direct: bool = False  # waypoint -> REASAN as is (no A*, no sub-goals)

    @property
    def spacing(self) -> float:
        return self.spacing_factor * self.reliable_range


@dataclass
class WaypointPlan:
    waypoint: np.ndarray
    origin: np.ndarray  # robot position when the waypoint was accepted (edge start)
    subgoals: np.ndarray  # (N, 2)
    corners: np.ndarray
    mode: str
    idx: int = 0
    leg_start: np.ndarray = field(default=None)  # robot position when the active sub-goal started

    @property
    def current(self):
        return self.subgoals[self.idx] if self.idx < len(self.subgoals) else None


class SubgoalSplitter:
    def __init__(self, params: SplitterParams | None = None):
        self.p = params or SplitterParams()
        self.plan: WaypointPlan | None = None
        self.subgoal_counter = 0  # unique id per published sub-goal
        self.failed_waypoint: np.ndarray | None = None
        self.failed_repeats = 0

    # ------------------------------------------------------------------ inputs
    def on_waypoint(self, waypoint, robot_xy, grid: Grid | None) -> bool:
        """Returns True if the active sub-goal changed (caller publishes current_goal())."""
        waypoint, robot_xy = np.asarray(waypoint, float), np.asarray(robot_xy, float)
        if self.plan is not None and np.hypot(*(waypoint - self.plan.waypoint)) < self.p.same_waypoint_tol:
            return False
        if (self.plan is None and self.failed_waypoint is not None
                and np.hypot(*(waypoint - self.failed_waypoint)) < 1e-3):
            self.failed_repeats += 1
            if self.failed_repeats <= self.p.retry_after_msgs:
                return False  # planner has not replanned away yet; retry only after a while
        if self.p.direct:
            self.plan = WaypointPlan(waypoint, robot_xy.copy(), waypoint[None].copy(),
                                     np.stack([robot_xy, waypoint]), "direct", 0, robot_xy.copy())
            self.failed_waypoint = None
            self.subgoal_counter += 1
            return True
        if self.plan is not None and self.plan.current is not None:
            # ARiADNE often alternates between consecutive nodes of the same route; follow those
            # changes without touching the active sub-goal.
            changed = self._truncate_to(waypoint)
            if changed is not None:
                return changed
            if self._extend_to(waypoint, robot_xy, grid):
                return False
        keep_first = None
        if self.plan is not None and self.plan.current is not None:
            leg = self.plan.current - self.plan.leg_start
            done = np.hypot(*(robot_xy - self.plan.leg_start))
            if done > 0.5 * np.hypot(*leg):
                keep_first = self.plan.current.copy()

        start = keep_first if keep_first is not None else robot_xy
        if grid is None:  # no map yet: straight cut
            from .grid_path import cut_subgoals
            corners = np.stack([start, waypoint])
            subgoals, mode = cut_subgoals(corners, self.p.spacing, self.p.turn_split_deg), "straight"
        else:
            subgoals, corners, mode = plan_subgoals(grid, start, waypoint, self.p.robot_radius,
                                                    self.p.spacing, self.p.turn_split_deg, self.p.snap_m)
        if keep_first is not None:
            subgoals = np.vstack([keep_first[None], subgoals])
            corners = np.vstack([robot_xy[None], corners])
        if len(subgoals) == 0:
            subgoals = waypoint[None].copy()
        leg_start = self.plan.leg_start if keep_first is not None else robot_xy.copy()
        origin = self.plan.origin if keep_first is not None else robot_xy.copy()
        self.plan = WaypointPlan(waypoint, origin, subgoals, corners, mode, 0, leg_start)
        self.failed_waypoint = None
        self.subgoal_counter += 1
        return True

    def _truncate_to(self, waypoint):
        """New waypoint lies on the remaining route -> end the route there.
        Returns None if not applicable, else whether the active sub-goal changed."""
        plan = self.plan
        pts = np.vstack([plan.leg_start[None], plan.subgoals[plan.idx:]])
        best_j, best_d = None, np.inf
        for j in range(1, len(pts)):
            a, b = pts[j - 1], pts[j]
            ab = b - a
            t = np.clip(((waypoint - a) @ ab) / max(ab @ ab, 1e-9), 0.0, 1.0)
            d = np.hypot(*(a + t * ab - waypoint))
            if d < best_d:
                best_j, best_d = j, d
        if best_d > 0.5 * self.p.same_waypoint_tol:
            return None
        k = plan.idx + best_j - 1  # index into plan.subgoals of the segment end
        plan.subgoals = np.vstack([plan.subgoals[:k], waypoint[None]])
        plan.waypoint = waypoint.copy()
        return k == plan.idx  # active sub-goal moved onto the new waypoint

    def _extend_to(self, waypoint, robot_xy, grid) -> bool:
        """New waypoint continues the route beyond the current waypoint in the same direction ->
        append sub-goals from the old waypoint. Returns True if applied."""
        plan = self.plan
        old = plan.waypoint
        ahead, beyond = old - robot_xy, waypoint - old
        if np.hypot(*ahead) < 1e-6 or np.hypot(*beyond) < 1e-6:
            return False
        cosang = (ahead @ beyond) / (np.hypot(*ahead) * np.hypot(*beyond))
        if cosang < np.cos(np.radians(self.p.turn_split_deg)):
            return False
        if grid is None:
            from .grid_path import cut_subgoals
            extra = cut_subgoals(np.stack([old, waypoint]), self.p.spacing, self.p.turn_split_deg)
        else:
            extra, _, _ = plan_subgoals(grid, old, waypoint, self.p.robot_radius, self.p.spacing,
                                        self.p.turn_split_deg, self.p.snap_m)
        if len(extra) == 0:
            return False
        plan.subgoals = np.vstack([plan.subgoals, extra])
        plan.waypoint = waypoint.copy()
        return True

    def on_outcome(self, outcome: str, robot_xy):
        """Outcome of the active sub-goal. Returns (goal_changed, waypoint_event or None)."""
        if self.plan is None or self.plan.current is None:
            return False, None
        robot_xy = np.asarray(robot_xy, float)
        if outcome == "reached":
            self.plan.idx += 1
            if self.plan.current is None:
                ev = self._event("reached")
                self.plan = None
                return False, ev
            self.plan.leg_start = robot_xy.copy()
            self.subgoal_counter += 1
            return True, None
        ev = self._event(outcome)
        self.failed_waypoint = self.plan.waypoint.copy()
        self.failed_repeats = 0
        self.plan = None
        return False, ev

    # ------------------------------------------------------------------ outputs
    def current_goal(self):
        return None if self.plan is None else self.plan.current

    def _event(self, outcome):
        return {"waypoint": self.plan.waypoint.round(2).tolist(), "edge_from": self.plan.origin.round(2).tolist(),
                "outcome": outcome, "n_subgoals": int(len(self.plan.subgoals)), "subgoal_idx": int(self.plan.idx),
                "path_mode": self.plan.mode}
