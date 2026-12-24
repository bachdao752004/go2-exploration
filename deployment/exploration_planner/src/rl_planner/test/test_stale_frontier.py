"""Unresolvable-frontier filter (no ROS needed).

    cd src/rl_planner && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest test/test_stale_frontier.py -q
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_planner.stale_frontier import StaleFrontierFilter  # noqa: E402

SEEN = lambda a, b: True      # noqa: E731
HIDDEN = lambda a, b: False   # noqa: E731


def run(f, frontiers, robot, t0, t1, dt=0.4, visible=SEEN):
    t = t0
    while t <= t1 + 1e-9:
        f.update(frontiers, robot, t, visible)
        t += dt


def test_persistent_frontier_in_view_becomes_stale():
    f = StaleFrontierFilter(cell=0.8, near_dist=8.0, max_exposure_s=10.0)
    ghost, real = (4.1, 0.3), (30.0, 0.0)
    run(f, {ghost, real}, (0.0, 0.0), 0.0, 9.0)
    assert f.filter({ghost, real}) == {ghost, real}     # not yet
    run(f, {ghost, real}, (0.0, 0.0), 9.4, 11.0)
    assert f.filter({ghost, real}) == {real}            # far frontier untouched


def test_resolved_frontier_resets_exposure():
    f = StaleFrontierFilter(cell=0.8, max_exposure_s=10.0)
    p = (2.0, 2.0)
    run(f, {p}, (0.0, 0.0), 0.0, 8.0)
    f.update(set(), (0.0, 0.0), 8.4, SEEN)              # resolved once
    run(f, {p}, (0.0, 0.0), 8.8, 16.0)                  # reappears: counts again from zero
    assert f.filter({p}) == {p}


def test_far_or_occluded_frontier_never_stale():
    f = StaleFrontierFilter(cell=0.8, near_dist=8.0, max_exposure_s=10.0)
    far, behind = (12.0, 0.0), (3.0, 0.0)
    run(f, {far}, (0.0, 0.0), 0.0, 60.0)
    run(f, {behind}, (0.0, 0.0), 60.4, 120.0, visible=HIDDEN)
    assert f.filter({far, behind}) == {far, behind}


def test_key_is_the_downsample_voxel():
    """The downsampled representative of a voxel moves between frames; exposure must follow the voxel."""
    f = StaleFrontierFilter(cell=0.8, max_exposure_s=10.0)
    t = 0.0
    for i in range(30):
        rep = (4.0 + 0.05 * (i % 3), -2.5 + 0.05 * (i % 2))   # same voxel (5, -3)
        f.update({rep}, (0.0, 0.0), t, SEEN)
        t += 0.4
    assert f.key((4.1, -2.45)) in f.stale
    assert f.filter({(4.15, -2.5), (9.0, 9.0)}) == {(9.0, 9.0)}


def test_planner_gap_is_capped():
    f = StaleFrontierFilter(cell=0.8, max_exposure_s=10.0, max_dt=1.0)
    p = (1.0, 1.0)
    f.update({p}, (0.0, 0.0), 0.0, SEEN)
    f.update({p}, (0.0, 0.0), 50.0, SEEN)               # 50 s gap counts as 1 s
    assert f.filter({p}) == {p}
