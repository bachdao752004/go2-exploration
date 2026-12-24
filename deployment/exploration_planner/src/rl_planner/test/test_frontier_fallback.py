"""No false 'Exploration Completed' while the map has a reachable frontier (frontier_fallback.py), no ROS.

    cd src/rl_planner && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest test/test_frontier_fallback.py -q
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
# the navigator side, interface/subgoal_splitter's grid (deployment/interface)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "interface")))

from rl_planner.frontier_fallback import FrontierFallback  # noqa: E402

FREE, OCC, UNK = 0, 100, -1
CELL = 0.4


def make(**kw):
    # Gazebo launch values: robot_radius 0.35, NODE_RESOLUTION 4, MIN_UTILITY 2, frontier cell 2 * 0.4
    args = dict(robot_radius=0.35, support_radius=4.0, min_support=3, frontier_cell=0.8)
    args.update(kw)
    return FrontierFallback(**args)


def xy(r, c):
    return np.array([c * CELL, r * CELL])


def corridor_map():
    """60 x 100 cells: free corridor rows 20..29 (4 m wide), walls around, unknown east of column 80."""
    g = np.full((60, 100), OCC, dtype=np.int8)
    g[20:30, 1:80] = FREE
    g[20:30, 80:99] = UNK
    return g


def frontier_cells(g):
    out = []
    for r in range(1, g.shape[0] - 1):
        for c in range(1, g.shape[1] - 1):
            if g[r, c] == FREE and (g[r - 1:r + 2, c - 1:c + 2] == UNK).any():
                out.append(xy(r, c))
    return out


def test_indoor_bounded3_real_dump():
    """Campaign 19, indoor_bounded3: planner state at the false completion (ER 0.08). Robot at the west end of
    a ~2 m corridor, the only frontier cells at its north-east turn (91-94, 20), no graph node in sight of
    them. The fallback must send the robot there, on a cell the sub-goal splitter can plan to."""
    from interface.grid_path import Grid, passable_mask, plan_subgoals
    d = np.load(os.path.join(HERE, "data", "indoor_bounded3_false_done.npz"))
    m, (ox, oy), cell = d["map"], d["origin"], float(d["cell"])
    hit = make().target(m, ox, oy, cell, d["robot"], d["frontier"])
    assert hit is not None
    goal, frontier, dist = hit
    assert 91.0 <= frontier[0] <= 94.5 and abs(frontier[1] - 20.0) < 0.5
    assert np.hypot(*(goal - frontier)) <= 1.6 + 1e-6
    assert 6.0 < dist < 12.0                       # robot (83.4, 19.0): along the corridor
    # the splitter (cell centres at origin + (k + 0.5) * res) plans to it through known space
    grid = Grid(m, ox - 0.5 * cell, oy - 0.5 * cell, cell)
    assert passable_mask(grid, 0.35)[grid.to_cell(goal)]
    _, _, mode = plan_subgoals(grid, d["robot"], goal, 0.35, 3.2)
    assert mode == "known"


def test_goes_to_the_corridor_end():
    g = corridor_map()
    hit = make().target(g, 0.0, 0.0, CELL, xy(25, 5), frontier_cells(g))
    assert hit is not None
    goal, frontier, dist = hit
    assert abs(frontier[0] - 79 * CELL) < 1e-6
    assert 79 * CELL - 1.6 - 1e-6 <= goal[0] <= 79 * CELL
    assert abs(dist - (goal[0] - 5 * CELL)) < 1.0   # straight corridor: path ~ x difference


def test_nothing_left():
    g = corridor_map()
    g[20:30, 80:99] = FREE
    g[20:30, 99] = OCC
    assert make().target(g, 0.0, 0.0, CELL, xy(25, 5), frontier_cells(g)) is None
    assert make().target(g, 0.0, 0.0, CELL, xy(25, 5), []) is None


def test_unreachable_frontier():
    """The only frontier is in a free pocket the robot cannot get to (wall across the corridor)."""
    g = corridor_map()
    g[20:30, 40] = OCC
    assert make().target(g, 0.0, 0.0, CELL, xy(25, 5), frontier_cells(g)) is None


def test_too_small_to_count():
    """A frontier fewer cells than a graph node needs (MIN_UTILITY + 1 within NODE_RESOLUTION) does not
    keep the exploration going, the same rule the planner's own completion uses."""
    g = corridor_map()
    g[20:30, 80:99] = OCC
    g[25:27, 80] = UNK                               # a 0.8 m gap of unknown in the end wall
    fr = [xy(25, 79), xy(26, 79)]                    # 2 frontier cells (< MIN_UTILITY + 1)
    assert make().target(g, 0.0, 0.0, CELL, xy(25, 5), fr) is None
    assert make(min_support=1).target(g, 0.0, 0.0, CELL, xy(25, 5), fr) is not None


def test_nearest_along_the_path():
    """A: 6 m away in a straight line but behind a wall (long way round); B: farther in a straight line,
    shorter to drive. B is chosen."""
    g = np.full((80, 80), OCC, dtype=np.int8)
    g[1:79, 1:79] = FREE
    g[40, 1:70] = OCC                                # wall between the robot (south) and A (north)
    g[55:70, 75:79] = UNK                            # B: unknown pocket in the east, south of the wall
    g[46:52, 1:4] = UNK                              # A: unknown pocket in the west, north of the wall
    robot = xy(30, 5)
    hit = make().target(g, 0.0, 0.0, CELL, robot, frontier_cells(g))
    assert hit is not None
    goal, frontier, dist = hit
    assert frontier[0] > 20.0                         # B (east), not A (west)


def test_finish_and_abandon():
    g = corridor_map()
    fr = frontier_cells(g)
    ff = make()
    assert ff.target(g, 0.0, 0.0, CELL, xy(25, 5), fr) is not None
    ff.finish(fr)                                    # got there, frontier still there: unresolvable
    assert ff.target(g, 0.0, 0.0, CELL, xy(25, 75), fr) is None

    ff = make()
    assert ff.target(g, 0.0, 0.0, CELL, xy(25, 5), fr) is not None
    ff.finish([])                                    # got there and it was gone (resolved, or a flickering speck)
    assert ff.given_up                               # ... it is not chosen again if it comes back
    assert ff.target(g, 0.0, 0.0, CELL, xy(25, 5), fr) is None

    ff = make()
    assert ff.target(g, 0.0, 0.0, CELL, xy(25, 5), fr) is not None
    ff.abandon()                                     # could not get there
    assert ff.target(g, 0.0, 0.0, CELL, xy(25, 5), fr) is None


def test_cancel_keeps_the_target():
    g = corridor_map()
    fr = frontier_cells(g)
    ff = make()
    first = ff.target(g, 0.0, 0.0, CELL, xy(25, 5), fr)
    assert first is not None
    ff.cancel()                                      # the robot fell: says nothing about the frontier
    assert not ff.given_up and not ff.pending
    again = ff.target(g, 0.0, 0.0, CELL, xy(25, 5), fr)
    assert again is not None and np.allclose(again[1], first[1])


def test_given_up_frontier_does_not_hide_a_new_one():
    """Only the voxels around the target are given up; a frontier opening elsewhere is still taken."""
    g = corridor_map()
    ff = make()
    assert ff.target(g, 0.0, 0.0, CELL, xy(25, 5), frontier_cells(g)) is not None
    ff.finish(frontier_cells(g))
    g[30:40, 10:14] = FREE                           # side door opens south, unknown behind it
    g[40:50, 10:14] = UNK
    g[40:50, 9] = OCC
    g[40:50, 14] = OCC
    hit = ff.target(g, 0.0, 0.0, CELL, xy(25, 75), frontier_cells(g))
    assert hit is not None
    assert hit[1][0] < 6.0                           # the side door (x ~ 4-5.6 m)


def _route_ok(ff, g, start, route, max_step):
    """Consecutive waypoints within max_step and in line of sight through passable cells, goal last."""
    passable = ff._last[0]
    pts = [np.asarray(start, dtype=float)] + list(route)
    for a, b in zip(pts[:-1], pts[1:]):
        assert np.hypot(*(b - a)) <= max_step + CELL + 1e-6     # start snaps to a passable cell (< 1 m)
        ra, ca = int(round(a[1] / CELL)), int(round(a[0] / CELL))
        rb, cb = int(round(b[1] / CELL)), int(round(b[0] / CELL))
        if passable[ra, ca]:
            assert FrontierFallback._line_clear(passable, (ra, ca), (rb, cb))


def test_route_straight_corridor():
    g = corridor_map()
    ff = make()
    goal, _, dist = ff.target(g, 0.0, 0.0, CELL, xy(25, 5), frontier_cells(g))
    route = ff.route(3.2)
    assert np.allclose(route[-1], goal)
    assert len(route) == int(np.ceil(dist / 3.2)) or len(route) == int(np.ceil(dist / 3.2)) + 1
    _route_ok(ff, g, xy(25, 5), route, 3.2)


def test_route_goes_round_the_wall():
    """Goal behind a wall: every waypoint is in sight of the previous one, so none is behind the wall."""
    g = np.full((80, 80), OCC, dtype=np.int8)
    g[1:79, 1:79] = FREE
    g[40, 1:70] = OCC                                # wall with a gap at the east end
    g[70:79, 1:5] = UNK                              # unknown pocket north-west, behind the wall
    robot = xy(30, 5)
    ff = make()
    hit = ff.target(g, 0.0, 0.0, CELL, robot, frontier_cells(g))
    assert hit is not None
    route = ff.route(3.2)
    assert np.allclose(route[-1], hit[0])
    assert max(p[0] for p in route) > 69 * CELL      # through the gap in the east
    _route_ok(ff, g, robot, route, 3.2)


def test_route_without_target():
    assert make().route() == []


def test_support_from_the_whole_map():
    """garage_bounded2 spawn1 (campaign 33): the reachable-frontier filter left 3 scattered candidates next to the
    robot; counted among themselves none had support and the planner stopped at ER 0.09. Support counts every
    frontier cell of the map (support_from), the candidates only say where the robot may go."""
    g = corridor_map()
    fr = frontier_cells(g)                             # the corridor end: a column of 10 frontier cells
    few = [fr[0], fr[5]]                               # 2 candidates: fewer than 3 cells among themselves
    assert make().target(g, 0.0, 0.0, CELL, xy(25, 5), few) is None
    hit = make().target(g, 0.0, 0.0, CELL, xy(25, 5), few, support_from=fr)
    assert hit is not None
    assert any(np.allclose(hit[1], f) for f in few)   # the target is one of the candidates


def test_flickering_specks_are_not_chased():
    """indoor_fullmap (campaign 34): wall specks vanish while the robot is next to them and come back once it
    leaves. A target the robot reached is given up even if it was gone on arrival, so the next trip goes
    somewhere else and the chain reaches the real frontier (the corridor end) instead of hopping between specks."""
    g = corridor_map()
    g[19, 10:14] = UNK                               # speck A in the north wall near the robot
    g[19, 30:34] = UNK                               # speck B a bit further
    fr = frontier_cells(g)
    ff = make(min_support=1)
    targets, pos = [], xy(25, 5)
    for _ in range(6):
        hit = ff.target(g, 0.0, 0.0, CELL, pos, fr)
        if hit is None:
            break
        goal, f, _ = hit
        targets.append(round(float(f[0]), 1))
        pos = goal
        present = [h for h in fr if np.hypot(*(h - goal)) > 3.0]     # around the goal: gone on arrival
        ff.finish(present)
    assert len(targets) == len(set(targets))         # never the same target twice
    assert any(abs(t - 79 * CELL) < 1e-6 for t in targets)          # the corridor end is reached
