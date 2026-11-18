"""Go2 ray reduction + profiles (no ROS): matches the go2_lidar measure rig conventions."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim_reasan import ray_preprocess as rp  # noqa: E402
from sim_reasan.profiles import PROFILES  # noqa: E402


def go2_rays(pts):
    return rp.points_to_actor_rays(np.asarray(pts, float), height_band_m=rp.GO2_HEIGHT_BAND_M, bin_centered=True)


def test_wall_ahead_and_band():
    rays = go2_rays([[1.0, 0.0, 0.1], [1.0, 0.0, 0.6], [0.5, 0.0, -0.3]])  # only the first is in band
    assert np.isclose(rays[90], np.sqrt(1.0 + 0.01) / 3.0)  # 3-D distance from base origin
    assert np.sum(rays < 1.0) == 1


def test_ray_centred_bins_wrap():
    # azimuth -179.5 and +179.5 deg both belong to ray 0 (pointing at -180 deg)
    a = np.radians([-179.5, 179.5])
    rays = go2_rays(np.stack([np.cos(a), np.sin(a), np.full(2, 0.1)], 1) * [2.0, 2.0, 1.0])
    assert rays[0] < 1.0 and rays[179] == 1.0
    # left (+90 deg) -> ray 135, right (-90 deg) -> ray 45
    assert go2_rays([[0.0, 1.0, 0.0]])[135] < 1.0 and go2_rays([[0.0, -1.0, 0.0]])[45] < 1.0


def test_profiles_point_to_existing_go2_models():
    go2 = PROFILES["go2"]
    assert go2["base_frame"] == "base" and go2["yaw_only_rays"]
    for k in ("nav_policy", "filter_policy"):
        assert os.path.exists(go2[k]), go2[k]
