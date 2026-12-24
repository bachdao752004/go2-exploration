"""Revisit frontier filter (no ROS needed).

    cd src/rl_planner && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest test/test_revisit_frontier.py -q
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_planner.revisit_frontier import RevisitFrontierFilter  # noqa: E402
from rl_planner.utils import frontier_down_sample  # noqa: E402

SEEN = lambda a, b: True      # noqa: E731
HIDDEN = lambda a, b: False   # noqa: E731
GHOST, REAL = (10.1, 0.3), (60.0, 0.0)


def make():
    return RevisitFrontierFilter(cell=0.8, radius=2.0, max_visits=3)


def walk(f, path, frontiers=(GHOST, REAL), visible=SEEN):
    for p in path:
        f.update(set(frontiers), p, 0.0, visible)


def there_and_back(times):
    """Robot passes the ghost frontier (1 m away) and goes 6 m off, `times` times."""
    out = []
    for _ in range(times):
        out += [(4.0, 0.0), (9.0, 0.0), (10.0, 1.0), (9.0, 0.0), (4.0, 0.0)]
    return out


def test_dropped_after_three_visits():
    f = make()
    walk(f, there_and_back(2))
    assert f.filter({GHOST, REAL}) == {GHOST, REAL}
    walk(f, there_and_back(1))
    assert f.filter({GHOST, REAL}) == {REAL}        # the far frontier is untouched
    assert f.visits[f.key(GHOST)] == 3


def test_staying_near_is_one_visit():
    f = make()
    walk(f, [(9.0, 0.0), (10.0, 1.0)] * 20)        # the robot hangs around next to it
    assert f.visits[f.key(GHOST)] == 1
    assert f.filter({GHOST, REAL}) == {GHOST, REAL}


def test_hysteresis_needs_leaving_twice_the_radius():
    f = make()
    # in and out between 2 m and 4 m: still the same visit
    walk(f, [(9.0, 0.0), (7.0, 0.0), (9.0, 0.0), (7.0, 0.0), (9.0, 0.0), (7.0, 0.0), (9.0, 0.0)])
    assert f.visits[f.key(GHOST)] == 1


def test_no_line_of_sight_no_visit():
    """A frontier behind a wall (a room the robot has not entered yet) is not counted when passing by."""
    f = make()
    walk(f, there_and_back(5), visible=HIDDEN)
    assert f.visits.get(f.key(GHOST), 0) == 0
    assert f.filter({GHOST, REAL}) == {GHOST, REAL}


def test_resolved_frontier_is_not_counted():
    """Visits only count while the voxel is a frontier: one the robot resolved and that came back later
    (map update) starts from the visits it had."""
    f = make()
    walk(f, there_and_back(2))
    walk(f, there_and_back(3), frontiers=(REAL,))   # resolved meanwhile
    assert f.visits[f.key(GHOST)] == 2
    assert f.filter({GHOST, REAL}) == {GHOST, REAL}


def test_state_follows_the_robot_while_the_voxel_is_out_of_the_local_map():
    """The planner's frontier set is local: a voxel can drop out of it while the robot drives away. The
    robot leaving must still re-arm it, or the next return would not count."""
    f = make()
    walk(f, [(9.0, 0.0), (10.0, 1.0)])                     # visit 1
    walk(f, [(30.0, 0.0), (50.0, 0.0)], frontiers=(REAL,))  # far away, ghost not in the local set
    walk(f, [(9.0, 0.0)])                                  # back: visit 2
    assert f.visits[f.key(GHOST)] == 2


def test_dropped_for_good():
    f = make()
    walk(f, there_and_back(3))
    walk(f, there_and_back(2), frontiers=(REAL,))
    assert f.filter({GHOST, REAL}) == {REAL}


def test_key_matches_the_frontier_downsample():
    import numpy as np
    pts = np.array([[10.05, 0.25], [10.3, 0.7], [10.75, 0.05]])   # one 0.8 m voxel
    rep = frontier_down_sample(pts, 0.8)
    f = make()
    assert {f.key(p) for p in rep} == {f.key(p) for p in pts}
