"""Holding a waypoint without deadlock (waypoint_wait.py), no ROS needed.

    cd src/rl_planner && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest test/test_waypoint_wait.py -q
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
# the navigator side, interface/subgoal_splitter's core (deployment/interface)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "interface")))

from rl_planner.waypoint_wait import WaypointWait  # noqa: E402

THR = 2.0   # THR_TO_WAYPOINT in the Gazebo launch


def test_reached_by_distance():
    w = WaypointWait(reach_m=THR)
    w.hold((10.0, 0.0), t=0.0)
    assert w.status((5.0, 0.0), t=1.0) is None
    assert w.status((8.5, 0.0), t=2.0) == "reached"


def test_indoor_deadlock_with_the_real_splitter():
    """indoor_bounded2, 2026-12-17: the planner's save-mode waypoint came within the splitter's
    same_waypoint_tol of the target it was already driving to, so the splitter kept its target, reached it
    and went idle 2.3 m short of the planner's waypoint. The old hold (distance only) waited forever."""
    from interface.splitter_core import SubgoalSplitter, SplitterParams
    sp = SubgoalSplitter(SplitterParams())
    robot = np.array([56.0, 12.0])
    w_a = np.array([62.8, 5.6])                       # what the navigator drives to
    d = (w_a - robot) / np.linalg.norm(w_a - robot)
    w_b = w_a + 1.9 * d                               # planner's next waypoint, 1.9 m beyond (< 2 m tol)
    assert sp.on_waypoint(w_a, robot, None)
    assert not sp.on_waypoint(w_b, robot + 2.0 * d, None)   # swallowed: within same_waypoint_tol
    np.testing.assert_allclose(sp.plan.waypoint, w_a)

    wait = WaypointWait(reach_m=THR)
    wait.hold(w_b, t=0.0)                             # the planner holds w_b
    stop = w_a - 0.4 * d                              # robot stops 0.4 m short of w_a: 2.3 m from w_b
    event, t = None, 0.0
    while event is None:                              # navigator walks its sub-goals to w_a
        t += 2.0
        _, event = sp.on_outcome("reached", stop)
        assert wait.status(stop, t) is None or event is not None
    assert event["outcome"] == "reached" and sp.plan is None          # navigator idle
    assert np.hypot(*(stop - w_b)) > THR                               # old hold: waits forever
    wait.on_navigator_reached(event["waypoint"])
    assert wait.status(stop, t + 0.4) == "navigator_reached"


def test_reached_event_for_another_waypoint_is_ignored():
    w = WaypointWait(reach_m=THR)
    w.hold((10.0, 0.0), t=0.0)
    w.on_navigator_reached((30.0, 0.0))
    assert w.status((5.0, 0.0), t=1.0) is None


def test_stall_after_no_progress():
    w = WaypointWait(reach_m=THR, stall_s=60.0, progress_m=0.5)
    w.hold((50.0, 0.0), t=0.0)
    assert w.status((0.0, 0.0), t=0.0) is None
    assert w.status((10.0, 0.0), t=30.0) is None      # progress resets the clock
    assert w.status((10.2, 0.0), t=85.0) is None      # 55 s without 0.5 m progress
    assert w.status((10.2, 0.0), t=91.0) == "stalled"


def test_hold_same_waypoint_keeps_state_new_one_resets():
    w = WaypointWait(reach_m=THR, stall_s=60.0)
    w.hold((50.0, 0.0), t=0.0)
    w.status((0.0, 0.0), t=0.0)
    w.hold((50.0, 0.0), t=50.0)                       # same waypoint, re-held every tick: no reset
    assert w.status((0.0, 0.0), t=61.0) == "stalled"
    w.on_navigator_reached((50.0, 0.0))
    w.hold((0.0, 40.0), t=61.0)                       # new waypoint: fresh clock, no stale event
    assert w.status((0.0, 0.0), t=62.0) is None


def test_nothing_held():
    assert WaypointWait(reach_m=THR).status((0.0, 0.0), t=0.0) == "reached"
