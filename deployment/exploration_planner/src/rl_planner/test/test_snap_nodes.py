"""Node snapping for passages narrower than the node lattice (parameter.SNAP_NODES), no ROS needed.

    cd src/rl_planner && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest test/test_snap_nodes.py -q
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
    keys = list(LAUNCH) + ['UPDATING_MAP_SIZE', 'SNAP_NODES']
    saved = {k: getattr(parameter, k) for k in keys}
    for k, v in LAUNCH.items():
        setattr(parameter, k, v)
    parameter.UPDATING_MAP_SIZE = 4 * parameter.SENSOR_RANGE + 4 * parameter.NODE_RESOLUTION
    yield
    for k, v in saved.items():
        setattr(parameter, k, v)


def corridor_map(y_center=2.0, half_width=0.8, known_to=24.0, room_to=2.0):
    """Room x in [-6, room_to], |y| < 3 at the start, then a corridor |y - y_center| < half_width up to
    x = known_to (unknown beyond). y_center = 2 puts the corridor between lattice rows y = 0 and y = 4."""
    from rl_planner.utils import MapInfo
    res, ox, oy = 0.4, -20.0, -20.0
    n = 120
    xs = ox + np.arange(n) * res  # cell i is at ox + i * res (utils.get_coords_from_cell_position)
    X, Y = np.meshgrid(xs, xs)
    grid = np.full((n, n), parameter.UNKNOWN, dtype=np.int16)
    room = (X > -6) & (X < room_to) & (np.abs(Y) < 3)
    corridor = (X > -0.2) & (X < known_to) & (np.abs(Y - y_center) < half_width)
    free = room | corridor
    near = np.zeros_like(free)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            near |= np.roll(np.roll(free, dy, 0), dx, 1)
    grid[near & ~free & (X < known_to - 0.2)] = parameter.OCCUPIED
    grid[free] = parameter.FREE
    return MapInfo(grid, ox, oy, res)


def build(map_info, snap, path=((0.0, 0.0),)):
    from rl_planner.agent import Agent
    parameter.SNAP_NODES = snap
    a = Agent(policy_net=None)
    for p in path:
        a.update_planning_state(map_info, np.array(p))
    return a


def nodes(a):
    return [n.data for n in a.node_manager.nodes_dict.__iter__()]


def test_corridor_between_lattice_rows_gets_nodes(params):
    m = corridor_map()
    off = build(m, snap=False)
    assert not [n for n in nodes(off) if n.coords[0] > 4.5]  # upstream: no node in the corridor

    on = build(m, snap=True)
    in_corridor = [n for n in nodes(on) if n.coords[0] > 4.5]
    xs = sorted({n.coords[0] for n in in_corridor})
    assert xs and max(xs) >= 20.0  # a node in every lattice column along the corridor
    from rl_planner.utils import lattice_key, is_free
    for n in in_corridor:
        assert abs(n.coords[1] - 2.0) < 0.8 and is_free(n.coords, m)
        key = lattice_key(n.coords)
        assert abs(n.coords[0] - key[0]) < 2.0 and abs(n.coords[1] - key[1]) < 2.0  # stays in its own cell
        assert on.node_manager.cell_nodes[key] is n
    # one row of nodes, not one from each lattice row next to the corridor (min spacing NODE_RESOLUTION / 2)
    c = np.array([n.coords for n in nodes(on)])
    d = np.linalg.norm(c[:, None] - c[None], axis=-1) + np.eye(len(c)) * 99
    assert d.min() >= 2.0 - 1e-6
    # the corridor nodes are connected to the start (remove_unconnected_nodes keeps only those)
    # and the open end of the corridor gives utility
    assert sum(on.key_utility) > 0 or on.relax_utility(0)


def test_open_space_unchanged(params):
    """Where every lattice point is free, snapping adds nothing: same nodes, all on the lattice."""
    m = corridor_map(y_center=0.0, half_width=3.0)
    off = sorted(tuple(n.coords) for n in nodes(build(m, snap=False)))
    on = sorted(tuple(n.coords) for n in nodes(build(m, snap=True)))
    on_lattice = [c for c in on if c[0] % 4 == 0 and c[1] % 4 == 0]
    assert set(off) <= set(on_lattice)


def test_snapped_node_moves_back_when_lattice_point_frees(params):
    a = build(corridor_map(), snap=True)
    nm = a.node_manager
    key = next(k for k in ((8.0, 0.0), (8.0, 4.0)) if k in nm.cell_nodes)
    snapped = nm.cell_nodes[key]
    assert tuple(snapped.coords) != key
    # the corridor turns out to be wider: lattice points (8, 0) and (8, 4) are now free and connected
    wide = corridor_map(half_width=2.6)
    a.update_planning_state(wide, snapped.coords)
    node = nm.cell_nodes[key]
    assert tuple(node.coords) == key
    assert nm.nodes_dict.find(list(snapped.coords)) is None
    # one node per lattice cell
    keys = [k for k, n in nm.cell_nodes.items()]
    assert len(keys) == len(nodes(a))



@pytest.mark.parametrize("snap", [False, True])
@pytest.mark.parametrize("connectivity", [False, True])
def test_no_free_lattice_point(params, snap, connectivity):
    """Spawn in a 2.4 m corridor between lattice rows: no lattice point is free yet, which used to raise
    IndexError (empty float index array) on the very first map."""
    from rl_planner.utils import MapInfo, get_updating_node_coords
    parameter.SNAP_NODES = snap
    res, n = 0.4, 100                                   # 40 x 40 m, origin (-20, -20)
    m = np.full((n, n), parameter.OCCUPIED, dtype=np.int8)
    # corridor y in [1.0, 3.4), x in [-10, 10): free; lattice rows are y = 0 and y = 4
    m[int((1.0 + 20) / res):int((3.4 + 20) / res), int((-10 + 20) / res):int((10 + 20) / res)] = parameter.FREE
    info = MapInfo(m, -20.0, -20.0, res)
    nodes, _ = get_updating_node_coords(np.array([0.0, 2.2]), info, check_connectivity=connectivity)
    assert nodes.shape[1] == 2
    if not snap:
        assert len(nodes) == 0
