"""Gate tests for step 9 (no ROS needed): sub-goal cutting, anti-jitter, outcome state machine.

    cd deployment/interface && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest test -q
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from interface.grid_path import Grid, cut_subgoals, plan_subgoals  # noqa: E402
from interface.monitor_core import (MonitorParams, OutcomeMonitor, heading_error,  # noqa: E402
                                   projected_gravity_z, yaw_from_quat)
from interface.splitter_core import SplitterParams, SubgoalSplitter  # noqa: E402

RES = 0.1


def empty_grid(w=200, h=200):
    return Grid(np.zeros((h, w), np.int16), 0.0, 0.0, RES)  # 20 x 20 m, all free


def wall_grid():
    g = empty_grid()
    g.occ[0:150, 100:103] = 100  # wall at x = 10 m from y = 0 to 15 m, gap above
    return g


def spacing_ok(start, subgoals, max_spacing):
    pts = np.vstack([start, subgoals])
    return np.all(np.hypot(*np.diff(pts, axis=0).T) <= max_spacing + 1e-6)


def test_cut_straight_line():
    sg = cut_subgoals(np.array([[0, 0], [10, 0]]), 3.2)
    assert np.allclose(sg[-1], [10, 0])
    assert len(sg) == 4 and spacing_ok([0, 0], sg, 3.2)


def test_cut_adds_corner_at_sharp_turn():
    sg = cut_subgoals(np.array([[0, 0], [2, 0], [2, 2]]), 10.0, turn_split_deg=60)
    assert any(np.allclose(p, [2, 0]) for p in sg)  # 90 deg corner kept
    sg2 = cut_subgoals(np.array([[0, 0], [2, 0], [4, 0.5]]), 10.0, turn_split_deg=60)
    assert len(sg2) == 1  # gentle bend: only the waypoint


def test_plan_detours_around_wall():
    g = wall_grid()
    sg, corners, mode = plan_subgoals(g, (5, 5), (15, 5), robot_radius=0.35, max_spacing=3.2)
    assert mode == "known"
    assert np.allclose(sg[-1], [15, 5])
    assert corners[:, 1].max() > 15.0  # went over the top of the wall
    assert spacing_ok([5, 5], sg, 3.2)


def test_plan_falls_back_to_straight():
    g = empty_grid()
    g.occ[:, 100:103] = 100  # full wall: no path
    sg, _, mode = plan_subgoals(g, (5, 5), (15, 5), 0.35, 3.2)
    assert mode == "straight" and np.allclose(sg[-1], [15, 5])


def test_splitter_anti_jitter_and_aggregation():
    sp = SubgoalSplitter(SplitterParams(reliable_range=4.0))  # spacing 3.2
    g = empty_grid()
    assert sp.on_waypoint((12, 2), (2, 2), g)
    n = len(sp.plan.subgoals)
    assert n == 4
    assert not sp.on_waypoint((13, 2.5), (2, 2), g)  # < 2 m change -> keep plan
    first = sp.current_goal().copy()
    # robot already past half of the first leg -> new waypoint keeps the active sub-goal
    assert sp.on_waypoint((2, 15), (4.0, 2), g)
    assert np.allclose(sp.current_goal(), first)
    # walk through all sub-goals
    events = []
    while sp.current_goal() is not None:
        changed, ev = sp.on_outcome("reached", sp.current_goal())
        if ev:
            events.append(ev)
    assert events and events[-1]["outcome"] == "reached" and events[-1]["waypoint"] == [2, 15]


def test_splitter_blocked_reports_waypoint_and_ignores_repeat():
    sp = SubgoalSplitter(SplitterParams(reliable_range=4.0))
    g = empty_grid()
    sp.on_waypoint((12, 2), (2, 2), g)
    changed, ev = sp.on_outcome("blocked", (3, 2))
    assert ev["outcome"] == "blocked" and ev["edge_from"] == [2, 2] and sp.current_goal() is None
    for _ in range(sp.p.retry_after_msgs):
        assert not sp.on_waypoint((12, 2), (3, 2), g)  # planner re-sent the failed waypoint: ignore
    assert sp.on_waypoint((12, 2), (3, 2), g)  # ...but retry eventually (no deadlock)
    sp.on_outcome("blocked", (3, 2))
    assert sp.on_waypoint((2, 12), (3, 2), g)  # a different waypoint is accepted


def test_monitor_reached_blocked_timeout_fell():
    p = MonitorParams()
    m = OutcomeMonitor(p)
    m.set_goal((3, 0), (0, 0), 0.0)
    for k in range(1, 30):
        ev = m.update((0.1 * k, 0), 0.1 * k)
        if ev:
            break
    assert ev["outcome"] == "reached"

    m.set_goal((5, 0), (0, 0), 0.0)
    ev = None
    t = 0.0
    while ev is None:
        t += 0.05
        ev = m.update((1.0, 0), t)  # stuck at 1 m
    assert ev["outcome"] == "blocked" and 4.0 < ev["t"] < 4.3

    m.set_goal((5, 0), (0, 0), 0.0)  # creeping 0.1 m per 1.5 s... progress every 3 s keeps it alive
    ev, t, x = None, 0.0, 0.0
    while ev is None:
        t += 0.05
        x = min(4.0, 0.21 * int(t / 3.0))
        ev = m.update((x, 0), t)
    assert ev["outcome"] == "timeout" and abs(ev["t"] - (3 * 5 / p.v_nom + 5)) < 0.1

    m.set_goal((5, 0), (0, 0), 0.0)
    ev = m.update((0.1, 0), 0.1, gravity_z=projected_gravity_z(0.7071, 0.7071, 0, 0))  # rolled 90 deg
    assert ev["outcome"] == "fell"
    assert projected_gravity_z(1, 0, 0, 0) == -1.0


def test_monitor_ignores_republished_goal():
    m = OutcomeMonitor()
    assert m.set_goal((3, 0), (0, 0), 0.0)
    assert not m.set_goal((3.01, 0), (0.5, 0), 1.0)
    assert m.goal_id == 1


def test_splitter_follows_route_changes_without_jitter():
    sp = SubgoalSplitter(SplitterParams(reliable_range=4.0))  # spacing 3.2
    g = empty_grid()
    sp.on_waypoint((14, 2), (2, 2), g)  # route along y = 2: sub-goals 5.2, 8.4, 11.6, 14
    active = sp.current_goal().copy()
    assert not sp.on_waypoint((10, 2), (2.5, 2), g)  # nearer node on the same route: truncate
    assert np.allclose(sp.current_goal(), active) and np.allclose(sp.plan.subgoals[-1], [10, 2])
    assert not sp.on_waypoint((14, 2), (2.6, 2), g)  # farther again, same direction: extend
    assert np.allclose(sp.current_goal(), active) and np.allclose(sp.plan.subgoals[-1], [14, 2])
    assert spacing_ok([2, 2], sp.plan.subgoals, 3.2)
    assert sp.on_waypoint((2, 14), (2.7, 2), g)  # a genuinely different direction: replan


def test_clearance_measured_to_obstacle_edge():
    from interface.grid_path import passable_mask
    g = Grid(np.zeros((20, 20), np.int16), 0.0, 0.0, 0.4)
    g.occ[:, 10] = 100  # wall cells x in [4.0, 4.4)
    pm = passable_mask(g, robot_radius=0.35)
    # cell 9 centre x=3.8 is 0.2 m from the wall edge -> not passable; cell 8 (x=3.4) is 0.6 m -> ok
    assert not pm[5, 9] and pm[5, 8]


def test_escape_inflation_zone_first():
    g = wall_grid()  # wall cells x in [10.0, 10.3)
    start = (9.85, 5.0)  # 0.15 m from the wall edge: inside the 0.35 m inflation zone
    sg, corners, mode = plan_subgoals(g, start, (5, 5), robot_radius=0.35, max_spacing=3.2)
    assert mode == "known"
    assert 0.0 < np.hypot(*(sg[0] - np.array(start))) < 0.5 and sg[0][0] < 9.7  # step away from the wall
    assert np.allclose(sg[-1], [5, 5])


def test_monitor_turning_in_place_is_not_blocked():
    """Goal 3 m behind the robot: a 180 deg turn at 0.8 rad/s takes ~4 s without distance progress."""
    m = OutcomeMonitor(MonitorParams())
    m.set_goal((-3.0, 0.0), (0.0, 0.0), 0.0)
    ev, t, yaw, x = None, 0.0, 0.0, 0.0
    while ev is None and t < 20.0:
        t += 0.05
        if yaw < np.pi - 0.05:
            yaw = min(np.pi, yaw + 0.8 * 0.05)       # turn first (no translation)
        else:
            x -= 0.5 * 0.05                          # then walk to the goal
        ev = m.update((x, 0.0), t, yaw=yaw)
    assert ev["outcome"] == "reached"

    m.set_goal((-3.0, 0.0), (0.0, 0.0), 0.0)         # without yaw: the old rule calls it blocked
    ev, t, yaw = None, 0.0, 0.0
    while ev is None:
        t += 0.05
        ev = m.update((0.0, 0.0), t)
    assert ev["outcome"] == "blocked"

    m.set_goal((-3.0, 0.0), (0.0, 0.0), 0.0)         # facing the goal and not moving: still blocked
    ev, t = None, 0.0
    while ev is None:
        t += 0.05
        ev = m.update((0.0, 0.0), t, yaw=np.pi)
    assert ev["outcome"] == "blocked" and 4.0 < ev["t"] < 4.3


def test_heading_helpers():
    assert abs(heading_error((1, 0), (0, 0), 0.0)) < 1e-9
    assert abs(heading_error((-1, 0), (0, 0), 0.0) - np.pi) < 1e-9
    assert abs(heading_error((0, 1), (0, 0), -np.pi / 2) - np.pi) < 1e-9
    assert abs(yaw_from_quat(np.cos(0.5), 0, 0, np.sin(0.5)) - 1.0) < 1e-9


def test_direct_mode_sends_the_waypoint_itself():
    """Direct mode: no A* (the default mode detours over the wall), REASAN gets the waypoint as is."""
    sp = SubgoalSplitter(SplitterParams(reliable_range=4.0, direct=True))
    g = wall_grid()
    assert sp.on_waypoint((15, 5), (5, 5), g)
    assert sp.plan.mode == "direct" and len(sp.plan.subgoals) == 1
    assert np.allclose(sp.current_goal(), [15, 5])
    assert not sp.on_waypoint((15.5, 5.5), (5, 5), g)          # anti-jitter still applies
    changed, ev = sp.on_outcome("reached", (15, 5))
    assert ev["outcome"] == "reached" and ev["waypoint"] == [15, 5] and sp.current_goal() is None


def test_direct_mode_reports_blocked():
    sp = SubgoalSplitter(SplitterParams(direct=True))
    sp.on_waypoint((15, 5), (5, 5), None)
    changed, ev = sp.on_outcome("blocked", (9, 5))
    assert ev["outcome"] == "blocked" and ev["edge_from"] == [5, 5]
    assert sp.on_waypoint((5, 15), (9, 5), None) and np.allclose(sp.current_goal(), [5, 15])
