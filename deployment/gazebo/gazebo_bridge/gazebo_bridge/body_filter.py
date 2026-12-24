"""Remove LiDAR returns that hit the robot's own body (pure numpy, no ROS).

Gazebo's ray sensor sees the Go2's own links. rl_sar hid them with a 0.9 m minimum range, which
also hides every obstacle closer than 0.9 m from the REASAN rays (max range 3 m around the body).
The overlay lowers the minimum range (deployment/gazebo/rl_sar/lidar.patch) and this filter drops
the points that fall inside a box around the body instead.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BodyBox:
    """Axis-aligned box in the base frame (m). Defaults cover a standing Go2 incl. legs."""
    x_min: float = -0.42
    x_max: float = 0.42
    y_min: float = -0.22
    y_max: float = 0.22
    z_min: float = -0.45
    z_max: float = 0.20

    def __post_init__(self):
        if not (self.x_min < self.x_max and self.y_min < self.y_max and self.z_min < self.z_max):
            raise ValueError(f"empty body box: {self}")


def keep_mask(points_sensor: np.ndarray, rot: np.ndarray, trans: np.ndarray, box: BodyBox) -> np.ndarray:
    """Boolean mask over N sensor-frame points: True = finite and outside the body box.

    rot (3x3), trans (3,) map a sensor-frame point p to the base frame: rot @ p + trans.
    """
    pts = np.asarray(points_sensor, dtype=np.float64).reshape(-1, 3)
    finite = np.isfinite(pts).all(axis=1)
    pts = np.where(finite[:, None], pts, 0.0)   # transform only finite rows (no NaN warnings)
    base = pts @ np.asarray(rot, dtype=np.float64).T + np.asarray(trans, dtype=np.float64)
    inside = (
        (base[:, 0] >= box.x_min) & (base[:, 0] <= box.x_max)
        & (base[:, 1] >= box.y_min) & (base[:, 1] <= box.y_max)
        & (base[:, 2] >= box.z_min) & (base[:, 2] <= box.z_max)
    )
    return finite & ~inside


def quat_xyzw_to_rot(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Rotation matrix from a unit quaternion (ROS order x, y, z, w)."""
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        raise ValueError("zero quaternion")
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])
