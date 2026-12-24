"""Waypoint commitment (no ROS needed).

    cd src/rl_planner && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest test/test_waypoint_commit.py -q
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_planner.waypoint_commit import WaypointCommitment  # noqa: E402


def test_first_proposal_is_committed():
    c = WaypointCommitment()
    assert np.allclose(c.choose((24, 4), (24, -2), 0.0), (24, 4))


def test_reversal_is_ignored_until_reached():
    """The flip seen in Gazebo: (24,4) north, then (24,-8) south, while the robot is still on its way."""
    c = WaypointCommitment(reach_dist=2.0)
    c.choose((24, 4), (24, -2), 0.0)
    assert np.allclose(c.choose((24, -8), (24, -1), 0.4), (24, 4))      # turn back: ignored
    assert np.allclose(c.choose((24, -8), (24, 1), 0.8), (24, 4))
    assert c.rejected == 2
    assert np.allclose(c.choose((24, -8), (24, 2.5), 1.2), (24, -8))   # reached (1.5 m < 2): re-decide


def test_same_direction_and_sideways_are_followed():
    c = WaypointCommitment()
    c.choose((24, 4), (24, -2), 0.0)
    assert np.allclose(c.choose((24, 12), (24, 0), 0.4), (24, 12))     # farther down the corridor
    assert np.allclose(c.choose((32, 0), (24, 0), 0.8), (32, 0))       # 90 deg side branch: allowed


def test_invalid_or_stale_commitment_is_dropped():
    c = WaypointCommitment(max_hold_s=30.0)
    c.choose((24, 4), (24, -2), 0.0)
    # committed node left the graph: follow the new proposal
    assert np.allclose(c.choose((24, -8), (24, -1), 1.0, valid=lambda wp: False), (24, -8))

    c.reset()
    c.choose((24, 4), (24, -2), 10.0)
    assert np.allclose(c.choose((24, -8), (24, -1), 39.0), (24, 4))     # held 29 s
    assert np.allclose(c.choose((24, -8), (24, -1), 41.0), (24, -8))    # held > 30 s: give up


def test_reset_forgets_commitment():
    c = WaypointCommitment()
    c.choose((24, 4), (24, -2), 0.0)
    c.reset()
    assert np.allclose(c.choose((24, -8), (24, -1), 0.4), (24, -8))
