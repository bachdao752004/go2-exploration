"""Holding a waypoint until the navigator has got there (save mode, oscillation hold), without deadlock.

While it holds a waypoint (save mode: walking the path to the nearest frontier; the A-B-A-B oscillation
hold) the planner publishes nothing new until the robot is within THR_TO_WAYPOINT of it. The navigator
side (interface/subgoal_splitter) keeps its current target when a new waypoint comes within its
same_waypoint_tol (2 m) of it, so the target it drives to can differ from the planner's waypoint by up
to that much. The navigator then reports 'reached' and stops, the robot ends just over THR_TO_WAYPOINT
from the planner's waypoint, and a hold that only checks the distance waits forever: in indoor_bounded2
(2026-12-17) the robot stood still in save mode from 81 s sim until the run was stopped at 237 s.

WaypointWait ends a hold on whichever comes first:
- the robot within reach_m of the held waypoint                                     -> 'reached'
- a navigator 'reached' event for a waypoint within match_m of it (the navigator is
  idle, nothing will move the robot closer)                                         -> 'navigator_reached'
- no progress: the distance has not come down by progress_m for stall_s sim seconds -> 'stalled'
"""
import numpy as np


class WaypointWait:
    def __init__(self, reach_m: float, match_m: float = 2.5, stall_s: float = 60.0, progress_m: float = 0.5):
        self.reach_m = reach_m
        self.match_m = match_m
        self.stall_s = stall_s
        self.progress_m = progress_m
        self.waypoint = None
        self.best = np.inf
        self.t_best = None
        self.navigator_done = False

    def hold(self, waypoint, t: float) -> None:
        """Hold this waypoint from sim time t (no-op if it is already the one held)."""
        wp = np.asarray(waypoint, dtype=float)
        if self.waypoint is not None and np.allclose(wp, self.waypoint):
            return
        self.waypoint = wp.copy()
        self.best = np.inf
        self.t_best = t
        self.navigator_done = False

    def on_navigator_reached(self, event_waypoint) -> None:
        """The navigator finished (and dropped) its target event_waypoint."""
        if self.waypoint is not None and np.hypot(*(np.asarray(event_waypoint, float) - self.waypoint)) <= self.match_m:
            self.navigator_done = True

    def status(self, robot_xy, t: float):
        """None while the robot is still on its way, else why the hold is over."""
        if self.waypoint is None:
            return "reached"
        d = float(np.hypot(*(np.asarray(robot_xy, float) - self.waypoint)))
        if d <= self.reach_m:
            return "reached"
        if self.navigator_done:
            return "navigator_reached"
        if d < self.best - self.progress_m:
            self.best, self.t_best = d, t
        if t - self.t_best > self.stall_s:
            return "stalled"
        return None
