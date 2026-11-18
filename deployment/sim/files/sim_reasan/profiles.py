"""Per-robot settings for the sim_reasan nodes (select with --robot g1|go2).

g1  : the original setup (pelvis frame, 6 rings -0.6..+0.4 m, vm_isaac G1 loco on /cmd_vel).
go2 : project 1 -- REASAN go2_lidar loco_1/filter_1/nav_1 (vm_isaac Go2NavigationLocoPolicy on /cmd_vel),
      rays from the `base` frame, 3 rings 0.0/0.1/0.2 m, yaw-only ring frame like training.
The proprio layouts (nav 11, filter 12) and the yaw-only goal frame are identical for both robots.
"""
import os

from sim_reasan import ray_preprocess

CHECKPOINTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")

PROFILES = {
    "g1": {
        "base_frame": "pelvis",
        "ray_height_band": ray_preprocess.HEIGHT_BAND_M,
        "ray_bin_centered": False,
        "yaw_only_rays": False,
        "nav_policy": os.path.join(CHECKPOINTS_DIR, "nav_1_policy.onnx"),
        "filter_policy": os.path.join(CHECKPOINTS_DIR, "filter_1_policy.onnx"),
    },
    "go2": {
        "base_frame": "base",
        "ray_height_band": ray_preprocess.GO2_HEIGHT_BAND_M,
        "ray_bin_centered": True,
        "yaw_only_rays": True,
        "nav_policy": os.path.join(CHECKPOINTS_DIR, "go2", "nav_1.onnx"),
        "filter_policy": os.path.join(CHECKPOINTS_DIR, "go2", "filter_1.onnx"),
    },
}
ROBOTS = tuple(PROFILES)
