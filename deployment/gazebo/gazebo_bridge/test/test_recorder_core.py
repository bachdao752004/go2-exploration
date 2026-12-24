"""CPU tests for the recorder cores (no ROS).

    cd deployment/gazebo/gazebo_bridge && python -m pytest -q test/test_recorder_core.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from gazebo_bridge.recorder_core import (Coverage, Trajectory, er_milestones, gif_frames,  # noqa: E402
                                         grid_to_image, image_to_bgr, render)


def test_trajectory_distance_ignores_jitter_and_teleports():
    tr = Trajectory()
    assert tr.add(0, 0, 0.0, 0.0)
    assert not tr.add(1, 1, 0.01, 0.0)          # jitter below 3 cm: not recorded
    assert tr.add(2, 2, 1.0, 0.0)
    assert tr.add(3, 3, 1.0, 1.0)
    assert tr.add(4, 4, 20.0, 20.0)             # reset jump: recorded, not counted
    assert tr.dist == pytest.approx(2.0)
    xy = tr.xy_with_breaks()
    assert np.isnan(xy[-1]).all() and not np.isnan(xy[:-1]).any()


def test_coverage_counts_ground_truth_cells_seen_free():
    free = np.zeros((10, 10), dtype=bool)
    free[2:8, 2:8] = True                       # 36 GT free cells, origin (0, 0), res 0.4
    cov = Coverage(free, 0.0, 0.0, 0.4)
    grid = np.full((5, 5), -1, dtype=np.int8)   # a map at 0.8 m resolution, origin (0.8, 0.8)
    grid[0:2, 0:2] = 0                          # 4 free map cells -> their centres hit 4 GT cells
    rate = cov.update(grid, 0.8, 0.8, 0.8)
    assert rate == pytest.approx(4 / 36)
    grid[:] = 100                               # cells seen free once stay covered
    assert cov.update(grid, 0.8, 0.8, 0.8) == pytest.approx(4 / 36)


def test_coverage_ignores_cells_outside_the_ground_truth():
    cov = Coverage(np.ones((4, 4), dtype=bool), 0.0, 0.0, 1.0)
    grid = np.zeros((2, 2), dtype=np.int8)
    assert cov.update(grid, -10.0, -10.0, 1.0) == 0.0


def test_grid_to_image_values():
    img = grid_to_image(np.array([[-1, 0, 100, 25]], dtype=np.int8))
    np.testing.assert_allclose(img, [[0.6, 1.0, 0.0, 0.75]])


def test_gif_frames_subsampled_keeps_ends():
    paths = [f"f{i}" for i in range(500)]
    sel = gif_frames(paths, max_frames=50)
    assert len(sel) <= 50 and sel[0] == "f0" and sel[-1] == "f499"
    assert gif_frames(paths[:10], max_frames=50) == paths[:10]


def test_render_writes_png(tmp_path):
    tr = Trajectory()
    for k in range(20):
        tr.add(k, k, 0.2 * k, 0.1 * k)
    data = np.full((40, 40), -1, dtype=np.int8)
    data[5:35, 5:35] = 0
    data[20, 5:35] = 100
    out = tmp_path / "f.png"
    render(str(out), (data, -2.0, -2.0, 0.2), tr, title="test", waypoint=(3.0, 1.0), subgoal=(1.5, 0.5),
           subgoal_path=np.array([[0, 0], [1.5, 0.5], [3.0, 1.0]]),
           nodes=np.array([[1.0, 1.0], [2.0, 2.0]]), frontiers=np.array([[4.0, 4.0]]))
    assert out.exists() and out.stat().st_size > 10_000


def test_er_milestones():
    samples = [(None, 0.05), (0.0, 0.10), (50.0, 0.40), (100.0, 0.55), (250.0, 0.81), (320.0, 0.84)]
    m = er_milestones(samples, thresholds=(0.5, 0.8, 0.9), checkpoints=(60, 120, 300, 600))
    assert m["t_to_er"] == {"0.50": 100.0, "0.80": 250.0, "0.90": None}
    assert m["er_at_s"] == {"60": 0.40, "120": 0.55, "300": 0.81, "600": None}   # run ended at 320 s
    assert m["explore_s"] == 320.0


def test_er_milestones_empty():
    m = er_milestones([])
    assert all(v is None for v in m["t_to_er"].values()) and all(v is None for v in m["er_at_s"].values())


def test_image_to_bgr():
    rgb = np.array([[[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)          # 1x2: red, green
    bgr = image_to_bgr("rgb8", 1, 2, rgb.tobytes())
    assert bgr.shape == (1, 2, 3) and tuple(bgr[0, 0]) == (0, 0, 255) and tuple(bgr[0, 1]) == (0, 255, 0)
    assert tuple(image_to_bgr("bgr8", 1, 2, rgb.tobytes())[0, 0]) == (255, 0, 0)
    assert image_to_bgr("mono8", 1, 2, bytes([7, 9])).shape == (1, 2, 3)
