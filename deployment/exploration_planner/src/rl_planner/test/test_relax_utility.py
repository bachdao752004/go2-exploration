"""Narrow-tunnel completion fallback (Agent.relax_utility), no ROS needed.

    cd src/rl_planner && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest test/test_relax_utility.py -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_planner import parameter  # noqa: E402

LAUNCH = dict(CELL_SIZE=0.4, NODE_RESOLUTION=4.0, SENSOR_RANGE=16.0, UTILITY_RANGE=12.8, MIN_UTILITY=2,
              FRONTIER_CELL_SIZE=0.8, FREE=0, OCCUPIED=100, UNKNOWN=-1)


@pytest.fixture
def params():
    saved = {k: getattr(parameter, k) for k in list(LAUNCH) + ['UPDATING_MAP_SIZE']}
    for k, v in LAUNCH.items():
        setattr(parameter, k, v)
    parameter.UPDATING_MAP_SIZE = 4 * parameter.SENSOR_RANGE + 4 * parameter.NODE_RESOLUTION
    yield
    for k, v in saved.items():
        setattr(parameter, k, v)


def tunnel_map(half_width, known_to=24.0):
    """Known room x in [-8, 0] plus a straight tunnel |y| < half_width up to x = known_to, unknown beyond."""
    from rl_planner.utils import MapInfo
    res, ox, oy = 0.4, -20.0, -20.0
    n = 120  # 48 m x 48 m
    xs = ox + (np.arange(n) + 0.5) * res
    X, Y = np.meshgrid(xs, xs)  # rows = y
    grid = np.full((n, n), parameter.UNKNOWN, dtype=np.int16)
    room = (X > -8) & (X < 0.2) & (np.abs(Y) < 3)
    tunnel = (X > -0.2) & (X < known_to) & (np.abs(Y) < half_width)
    free = room | tunnel
    # walls: known cells next to free cells but not free themselves, except the open tunnel end
    near = np.zeros_like(free)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            near |= np.roll(np.roll(free, dy, 0), dx, 1)
    wall = near & ~free & (X < known_to - 0.2)
    grid[wall] = parameter.OCCUPIED
    grid[free] = parameter.FREE
    return MapInfo(grid, ox, oy, res)


def plan_once(map_info, location):
    from rl_planner.agent import Agent
    a = Agent(policy_net=None)
    a.update_planning_state(map_info, np.array([0.0, 0.0]))  # the planner starts the graph at the origin
    a.update_planning_state(map_info, np.array(location))
    return a


def test_narrow_tunnel_scores_zero_then_relaxes(params):
    a = plan_once(tunnel_map(half_width=0.8), [8.0, 0.0])
    assert sum(a.key_utility) == 0  # what made the planner stop at ER 13 % in tunnel_bounded
    assert a.relax_utility(0)
    assert sum(a.key_utility) > 0
    assert parameter.MIN_UTILITY == 2  # threshold restored
    # the node with utility is towards the open end of the tunnel
    best = a.key_node_coords[int(np.argmax(a.key_utility))]
    assert best[0] > 8.0


def test_wide_tunnel_unaffected(params):
    a = plan_once(tunnel_map(half_width=3.0), [8.0, 0.0])
    assert sum(a.key_utility) > 0


def test_no_frontier_means_done(params):
    from rl_planner.utils import MapInfo
    m = tunnel_map(half_width=0.8)
    grid = m.map.copy()
    grid[grid == parameter.UNKNOWN] = parameter.OCCUPIED  # fully known map
    a = plan_once(MapInfo(grid, m.map_origin_x, m.map_origin_y, m.cell_size), [8.0, 0.0])
    assert sum(a.key_utility) == 0
    assert not a.relax_utility(0)
