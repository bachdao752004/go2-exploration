"""Waypoint commitment for the ROS explorer (pure Python, no ROS).

The policy re-decides the next graph node at every replan (2.5 Hz). At a junction it can flip between
two directions every few replans, e.g. in Gazebo indoor_bounded (24,-8) -> (24,4) -> (24,-8) -> (24,0)
-> (24,-8) at the entrance of a corridor: the robot turns back and forth and never enters, and the
loop guard (save mode) then sends it to the nearest frontier, often behind it.

Commitment: once a waypoint is published, a new proposal that would make the robot turn back
(direction from the robot more than `max_turn_deg` away from the committed one) is ignored until
    - the robot has reached the committed waypoint (within `reach_dist`), or
    - the committed waypoint is no longer a graph node (`valid` returns False), or
    - it has been held for `max_hold_s` (safety net; the navigator also reports blocked / timeout,
      on which the caller calls reset()).
Proposals in the same general direction (e.g. a farther node down the same corridor) are accepted
at once, so commitment never holds the robot back, it only stops reversals half way.
"""
from __future__ import annotations

import math

import numpy as np


class WaypointCommitment:
    def __init__(self, reach_dist: float = 2.0, max_turn_deg: float = 90.0, max_hold_s: float = 30.0):
        self.reach_dist = reach_dist
        self.max_turn = math.radians(max_turn_deg)
        self.max_hold_s = max_hold_s
        self.reset()

    def reset(self) -> None:
        self.committed = None
        self.t_commit = None
        self.rejected = 0  # proposals ignored since the last commit (for logging)

    def _commit(self, waypoint, t):
        self.committed = np.asarray(waypoint, float).copy()
        self.t_commit = t
        self.rejected = 0
        return self.committed

    def choose(self, proposal, robot_xy, t, valid=None):
        """Waypoint to follow now: the proposal, or the committed waypoint if the proposal turns back."""
        proposal = np.asarray(proposal, float)
        robot_xy = np.asarray(robot_xy, float)
        c = self.committed
        if c is None or np.allclose(proposal, c, atol=0.05):
            return self._commit(proposal, t) if c is None else c
        to_c = c - robot_xy
        if (np.hypot(*to_c) < self.reach_dist
                or t - self.t_commit > self.max_hold_s
                or (valid is not None and not valid(c))):
            return self._commit(proposal, t)
        to_p = proposal - robot_xy
        if np.hypot(*to_p) < 1e-6:
            return self._commit(proposal, t)
        cos = float(np.dot(to_c, to_p) / (np.hypot(*to_c) * np.hypot(*to_p)))
        if math.acos(max(-1.0, min(1.0, cos))) <= self.max_turn:
            return self._commit(proposal, t)   # same general direction: follow the policy
        self.rejected += 1
        return c
