"""Reachable frontier filter (no ROS needed).

    cd src/rl_planner && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest test/test_reachable_frontier.py -q
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_planner.reachable_frontier import ReachableFrontierFilter  # noqa: E402
from rl_planner.revisit_frontier import RevisitFrontierFilter  # noqa: E402
from rl_planner.utils import MapInfo  # noqa: E402

FREE, OCC, UNK = 0, 100, -1
CELL = 0.4


def xy(r, c):
    return (c * CELL, r * CELL)


def corridor_with_fan(gap_cells):
    """Corridor rows 20..29 (4 m) open to unknown at its east end (column 80); a wall at rows 30..31 with a
    gap of `gap_cells` cells at columns 40.., behind it a free 'fan' rows 32..49 whose far edge is unknown."""
    g = np.full((60, 100), OCC, dtype=np.int8)
    g[20:30, 1:80] = FREE
    g[20:30, 80:99] = UNK
    g[32:50, 30:60] = FREE
    g[50:55, 30:60] = UNK
    g[30:32, 40:40 + gap_cells] = FREE
    return MapInfo(g, 0.0, 0.0, CELL)


def frontiers(m):
    g = m.map
    out = set()
    for r in range(1, g.shape[0] - 1):
        for c in range(1, g.shape[1] - 1):
            if g[r, c] == FREE and (g[r - 1:r + 2, c - 1:c + 2] == UNK).sum() > 1:
                out.add(xy(r, c))
    return out


def split(fr):
    fan = {p for p in fr if p[1] > 31 * CELL}
    return fan, fr - fan


def test_fan_behind_a_narrow_gap_is_dropped_corridor_end_kept():
    m = corridor_with_fan(gap_cells=1)            # 0.4 m: free in the map, impassable for the Go2
    fr = frontiers(m)
    fan, corridor = split(fr)
    assert fan and corridor
    f = ReachableFrontierFilter()
    f.set_map(m, xy(25, 10))
    kept = f.filter(fr)
    assert kept == corridor
    assert f.dropped_last == len(fan)


def test_fan_behind_a_wide_opening_is_kept():
    m = corridor_with_fan(gap_cells=6)            # 2.4 m door: the fan is a reachable room
    fr = frontiers(m)
    f = ReachableFrontierFilter()
    f.set_map(m, xy(25, 10))
    assert f.filter(fr) == fr


def test_robot_against_a_wall_filters_nothing():
    m = corridor_with_fan(gap_cells=1)
    m.map[:, :] = OCC
    m.map[25, 10] = FREE                          # no passable cell within 1 m
    fr = {xy(25, 11), xy(40, 40)}
    f = ReachableFrontierFilter()
    f.set_map(m, xy(25, 10))
    assert f.filter(fr) == fr


def test_wraps_the_revisit_filter():
    m = corridor_with_fan(gap_cells=1)
    fr = frontiers(m)
    _, corridor = split(fr)
    inner = RevisitFrontierFilter(cell=0.8)
    victim = next(iter(corridor))
    inner.stale.add(inner.key(victim))            # as if visited 3 times without resolving
    f = ReachableFrontierFilter(inner=inner)
    f.set_map(m, xy(25, 10))
    kept = f.filter(fr)
    assert victim not in kept and kept < corridor
    assert f.stale is inner.stale and f.exposure is inner.exposure
    assert f.update(fr, xy(25, 10), 0.0, lambda a, b: True) == []


def test_recomputed_every_step():
    """Not permanent: once the gap is opened (map update), the fan's frontiers count again."""
    m = corridor_with_fan(gap_cells=1)
    fr = frontiers(m)
    f = ReachableFrontierFilter()
    f.set_map(m, xy(25, 10))
    assert len(f.filter(fr)) < len(fr)
    m2 = corridor_with_fan(gap_cells=6)
    fr2 = frontiers(m2)
    f.set_map(m2, xy(25, 10))
    assert f.filter(fr2) == fr2
