"""Blocked-edge masking in the ROS agent (no ROS needed).

    cd src/rl_planner && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest test/test_blocked_mask.py -q
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_planner import parameter  # noqa: E402
from rl_planner.agent import Agent  # noqa: E402
from rl_planner.utils import edge_key  # noqa: E402


def make_agent():
    a = Agent(policy_net=None)
    # star graph: node 0 at origin connected to 3 neighbours
    a.key_node_coords = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [-4.0, 0.0]])
    a.key_utility = np.array([0, 5, 5, 5])
    a.key_guidepost = np.array([1, 0, 0, 0])
    adj = np.ones((4, 4), int)
    for j in range(4):
        adj[0, j] = adj[j, 0] = 0
        adj[j, j] = 0
    a.key_adjacent_matrix = adj
    a.key_current_index = 0
    a.key_neighbor_indices = np.array([0, 1, 2, 3])
    return a


def test_mask_one_edge():
    a = make_agent()
    obs = a.get_observation(np.array([0.0, 0.0]), {edge_key((0, 0), (4, 0))})
    assert obs[5].tolist() == [[[1, 1, 0, 0]]]


def test_no_mask_without_blocked():
    a = make_agent()
    assert a.get_observation(np.array([0.0, 0.0]))[5].tolist() == [[[1, 0, 0, 0]]]


def test_never_mask_all():
    a = make_agent()
    blocked = {edge_key((0, 0), c) for c in [(4, 0), (0, 4), (-4, 0)]}
    assert a.get_observation(np.array([0.0, 0.0]), blocked)[5].tolist() == [[[1, 0, 0, 0]]]


def test_utility_norm_range():
    a = make_agent()
    parameter.UTILITY_NORM_RANGE = None
    u_default = a.get_observation(np.array([0.0, 0.0]))[0][0, 1, 2].item()
    parameter.UTILITY_NORM_RANGE = 2 * parameter.UTILITY_RANGE
    u_wide = a.get_observation(np.array([0.0, 0.0]))[0][0, 1, 2].item()
    parameter.UTILITY_NORM_RANGE = None
    assert u_wide < u_default
