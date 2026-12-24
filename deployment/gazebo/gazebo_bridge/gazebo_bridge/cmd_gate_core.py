"""Velocity gate between the REASAN filter and rl_sar's locomotion policy (pure Python, no ROS).

- Zero until the robot is up and in navigation mode (`ready`, set by go2_bringup).
- Clamp to the range the Gazebo locomotion policy tracks. REASAN nav/filter were trained on top of
  loco_1 with |vx| up to 2.5 m/s; rl_sar's HIMLoco is a different policy with a smaller range.
- Rate-limit changes (accel_lin, accel_yaw). In the first Gazebo run REASAN's commands sat at the
  limits and flipped sign between control ticks (vy +-0.5, wz +-1.0); HIMLoco tipped over.
- Zero at once when not ready or when the input is older than `timeout_s` (navigator stopped).
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GateLimits:
    vx_min: float = -0.4
    vx_max: float = 0.8
    vy_max: float = 0.4
    wz_max: float = 0.8
    accel_lin: float = 1.0      # m/s^2 on vx and vy; inf disables rate limiting
    accel_yaw: float = 2.0      # rad/s^2
    timeout_s: float = 0.5

    def __post_init__(self):
        if not (self.vx_min <= 0.0 <= self.vx_max) or self.vy_max < 0 or self.wz_max < 0:
            raise ValueError(f"invalid limits: {self}")
        if self.timeout_s <= 0 or self.accel_lin <= 0 or self.accel_yaw <= 0:
            raise ValueError("timeout_s, accel_lin and accel_yaw must be positive")


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


class CmdGate:
    MAX_DT = 0.1    # a long gap between outputs must not allow one big jump

    def __init__(self, limits: GateLimits = GateLimits()):
        self.limits = limits
        self.ready = False
        self._cmd = (0.0, 0.0, 0.0)
        self._t_cmd = None
        self._out = (0.0, 0.0, 0.0)
        self._t_out = None
        self.clamped_count = 0

    def set_ready(self, ready: bool) -> None:
        self.ready = bool(ready)

    def update(self, vx: float, vy: float, wz: float, t: float) -> None:
        self._cmd = (float(vx), float(vy), float(wz))
        self._t_cmd = float(t)

    def output(self, t: float) -> tuple[float, float, float]:
        """Command to send at time t."""
        dt = 0.0 if self._t_out is None else _clip(t - self._t_out, 0.0, self.MAX_DT)
        self._t_out = t
        if not self.ready or self._t_cmd is None or t - self._t_cmd > self.limits.timeout_s:
            self._out = (0.0, 0.0, 0.0)
            return self._out
        lim = self.limits
        vx, vy, wz = self._cmd
        target = (_clip(vx, lim.vx_min, lim.vx_max), _clip(vy, -lim.vy_max, lim.vy_max),
                  _clip(wz, -lim.wz_max, lim.wz_max))
        if target != self._cmd:
            self.clamped_count += 1
        accels = (lim.accel_lin, lim.accel_lin, lim.accel_yaw)
        self._out = tuple(
            tgt if math.isinf(acc) else prev + _clip(tgt - prev, -acc * dt, acc * dt)
            for prev, tgt, acc in zip(self._out, target, accels)
        )
        return self._out
