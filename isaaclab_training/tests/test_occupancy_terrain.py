"""CPU tests for go2_lidar/terrain/occupancy_terrain.py (no Isaac needed).

    cd isaaclab_training && PYTHONPATH=go2_lidar PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -q
"""
import glob
import os

import numpy as np

from go2_lidar.terrain import occupancy_terrain as ot

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EVAL = os.path.join(ROOT, "datasets", "cogniplan_maps", "maps_eval")


def _cover(free, boxes):
    cov = np.zeros_like(free)
    for cx, cy, sx, sy in boxes:
        c0, c1 = int(round((cx - sx / 2) / ot.CELL)), int(round((cx + sx / 2) / ot.CELL))
        r0, r1 = int(round((cy - sy / 2) / ot.CELL)), int(round((cy + sy / 2) / ot.CELL))
        assert not cov[r0:r1, c0:c1].any(), "boxes overlap"
        cov[r0:r1, c0:c1] = True
    return cov


def test_boxes_cover_obstacles_exactly():
    rng = np.random.default_rng(0)
    free = rng.uniform(size=(40, 50)) > 0.3
    boxes = ot.obstacle_boxes(free, border=False)
    assert (_cover(free, boxes) == ~free).all()
    assert len(ot.obstacle_boxes(free, border=True)) == len(boxes) + 4


def test_astar_and_features():
    free = np.ones((30, 30), bool)
    free[:25, 15] = False  # wall with a gap at the bottom
    clear = ot.clearance_grid(free)
    passable = clear >= 0.35
    path = ot.astar(passable, (2, 5), (2, 25))
    assert path is not None and path[0] == (2, 5) and path[-1] == (2, 25)
    f = ot.path_features(passable, clear, path)
    assert f["d_path"] > 20 * ot.CELL  # must detour around the wall
    assert f["n_turns"] >= 2 and f["min_clearance"] >= 0.35
    assert ot.astar(passable, (2, 5), (2, 15)) is None  # goal inside the wall


def test_layout_on_eval_maps():
    maps = sorted(glob.glob(os.path.join(EVAL, "*", "*_1.png")))
    assert maps, "eval maps missing"
    layout = ot.build_layout(maps, max_crops=3, n_per_bin=5)
    assert layout
    for crop in layout:
        assert (_cover(crop["free"], crop["boxes"][:-4]) == ~crop["free"]).all()
        d = np.array([p["d_euclid"] for p in crop["pairs"]])
        assert (np.histogram(d, bins=range(1, 11))[0] == 5).all()
        for p in crop["pairs"]:
            assert p["d_path"] >= p["d_euclid"] - 1e-6 - ot.CELL
            assert p["min_clearance"] >= 0.35 - 1e-6
