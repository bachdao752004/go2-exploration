"""Stagnation monitor: has the known area of the map stopped growing?

The policy can keep the robot busy without exploring anything: indoor_fullmap (campaign 32) plateaued at
ER 0.80 from ~600 s to 1170 s of sim time while the robot looped between a corridor and a room, drawn by
small frontier specks along walls that never resolve; a doorway to an unexplored wing stayed a frontier
the whole time but was never chosen. Utility never reached 0, so the frontier fallback (frontier_fallback.py),
which only runs before 'Exploration Completed', never ran.

This monitor reports a stall when the known area (free + occupied cells of the planner's map) grew by less
than min_growth (a fraction of the current known area) over the last window_s seconds of sim time. The
planner then hands the robot to the frontier fallback, trip after trip, until the area grows again; the
policy is back in control as soon as it does. The window is long on purpose (300 s in the planner): the
fallback is for a policy that is stuck, not for one that is slow.

Pure python, no ROS (tested in test/test_stagnation.py).
"""
from __future__ import annotations

from collections import deque


class StagnationMonitor:
    def __init__(self, window_s: float = 300.0, min_growth: float = 0.01):
        """window_s: look-back window (s, sim time); <= 0 disables the monitor.
        min_growth: the area must grow by at least this fraction of itself within the window."""
        self.window_s = window_s
        self.min_growth = min_growth
        self.samples: deque[tuple[float, float]] = deque()   # (t, known area), oldest first
        self.growth = 0.0   # area growth over the window at the last check (m^2)

    @property
    def enabled(self) -> bool:
        return self.window_s > 0

    def stalled(self, t: float, known_m2: float) -> bool:
        """Record a sample; True if the area grew by less than min_growth * known_m2 since window_s ago.
        False until a full window of samples exists (start of the run, after rearm)."""
        if not self.enabled:
            return False
        if self.samples and t < self.samples[-1][0]:   # sim time went back (world reset): start over
            self.samples.clear()
        self.samples.append((t, known_m2))
        # keep exactly one sample at or before t - window_s: the reference
        while len(self.samples) >= 2 and self.samples[1][0] <= t - self.window_s:
            self.samples.popleft()
        t_ref, a_ref = self.samples[0]
        if t_ref > t - self.window_s:
            return False
        self.growth = known_m2 - a_ref
        return self.growth < self.min_growth * known_m2

    def rearm(self):
        """Forget the history: the next stall needs a full window from now (e.g. the fallback had no
        target, so asking again every step would only repeat the search)."""
        self.samples.clear()
