"""Outcome monitor state machine (pure Python, no ROS). See docs/HUONG_DAN_TRIEN_KHAI.md step 9b.

Per sub-goal: ACTIVE -> REACHED   distance < reach_dist
                    -> BLOCKED   best distance did not improve by progress_eps for blocked_window s
                    -> TIMEOUT   t > timeout_factor * d0 / v_nom + timeout_margin
                    -> FELL      base tilted (projected gravity z > -fell_gravity_z)
Same definitions as isaaclab_training/scripts/nav_eval.py, so the measured outcome model and the
deployed monitor agree.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MonitorParams:
    reach_dist: float = 0.5
    progress_eps: float = 0.2
    blocked_window: float = 4.0
    v_nom: float = 1.0  # m/s used for the time limit (nav_eval uses 1.0)
    timeout_factor: float = 3.0
    timeout_margin: float = 5.0
    fell_gravity_z: float = 0.75
    same_goal_tol: float = 0.05


def projected_gravity_z(qw, qx, qy, qz) -> float:
    """z of the world gravity direction (0,0,-1) expressed in the body frame."""
    return -(1.0 - 2.0 * (qx * qx + qy * qy))


class OutcomeMonitor:
    def __init__(self, params: MonitorParams | None = None):
        self.p = params or MonitorParams()
        self.goal = None
        self.goal_id = 0
        self._reset_stats()

    def _reset_stats(self):
        self.t0 = None
        self.start = None
        self.best = np.inf
        self.t_improve = None
        self.d0 = 0.0
        self.travelled = 0.0
        self.last_xy = None

    def set_goal(self, goal_xy, robot_xy, t) -> bool:
        """New sub-goal. Re-publishing (almost) the same goal is ignored. Returns True if new."""
        goal_xy = np.asarray(goal_xy, float)
        if self.goal is not None and np.hypot(*(goal_xy - self.goal)) < self.p.same_goal_tol:
            return False
        self.goal = goal_xy
        self.goal_id += 1
        self._reset_stats()
        if robot_xy is not None:
            self._start(np.asarray(robot_xy, float), t)
        return True

    def _start(self, robot_xy, t):
        self.t0 = t
        self.start = robot_xy.copy()
        self.d0 = float(np.hypot(*(self.goal - robot_xy)))
        self.best = self.d0
        self.t_improve = t
        self.last_xy = robot_xy.copy()

    def time_limit(self) -> float:
        return self.p.timeout_factor * self.d0 / self.p.v_nom + self.p.timeout_margin

    def update(self, robot_xy, t, gravity_z: float | None = None):
        """Returns an outcome dict once (then goes idle until the next set_goal), else None."""
        if self.goal is None:
            return None
        robot_xy = np.asarray(robot_xy, float)
        if self.t0 is None:
            self._start(robot_xy, t)
        self.travelled += float(np.hypot(*(robot_xy - self.last_xy)))
        self.last_xy = robot_xy.copy()
        d = float(np.hypot(*(self.goal - robot_xy)))
        if d < self.best - self.p.progress_eps:
            self.best, self.t_improve = d, t

        outcome = None
        if gravity_z is not None and gravity_z > -self.p.fell_gravity_z:
            outcome = "fell"
        elif d < self.p.reach_dist:
            outcome = "reached"
        elif t - self.t_improve > self.p.blocked_window:
            outcome = "blocked"
        elif t - self.t0 > self.time_limit():
            outcome = "timeout"
        if outcome is None:
            return None
        ev = {"subgoal_id": self.goal_id, "goal": self.goal.round(3).tolist(), "start": self.start.round(3).tolist(),
              "outcome": outcome, "t": round(t - self.t0, 2), "d_start": round(self.d0, 3),
              "d_final": round(d, 3), "d_travelled": round(self.travelled, 3)}
        self.goal = None
        self._reset_stats()
        return ev
