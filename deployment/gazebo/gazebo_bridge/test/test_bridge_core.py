"""CPU tests for the Gazebo glue cores (no ROS needed).

    cd deployment/gazebo/gazebo_bridge && python -m pytest -q test/test_bridge_core.py
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from gazebo_bridge.body_filter import BodyBox, keep_mask, quat_xyzw_to_rot  # noqa: E402
from gazebo_bridge.bringup_core import A, DPAD_Y, RB, X, Bringup, BringupParams, joy_arrays  # noqa: E402
from gazebo_bridge.cmd_gate_core import CmdGate, GateLimits  # noqa: E402

# rl_sar Go2: lidar_link at (0.28, 0, 0.18) on the trunk (= base), no rotation
LIDAR_ROT = np.eye(3)
LIDAR_T = np.array([0.28, 0.0, 0.18])


# ------------------------------------------------------------------------------- body filter
def test_body_points_dropped_obstacles_kept():
    base_pts = np.array([
        [-0.30, 0.10, 0.05],   # rear of the trunk
        [0.10, -0.15, -0.30],  # a leg
        [0.60, 0.00, 0.10],    # obstacle 0.6 m ahead, inside the REASAN ray band
        [0.00, 0.50, 0.00],    # obstacle 0.5 m to the side
        [2.00, 0.00, -0.30],   # ground far away (outside the box)
    ])
    sensor_pts = base_pts - LIDAR_T            # inverse of rot=I, trans=LIDAR_T
    keep = keep_mask(sensor_pts, LIDAR_ROT, LIDAR_T, BodyBox())
    assert keep.tolist() == [False, False, True, True, True]


def test_non_finite_points_dropped():
    pts = np.array([[np.inf, 0, 0], [np.nan, 1, 1], [3.0, 0.0, 0.0]])
    assert keep_mask(pts, LIDAR_ROT, LIDAR_T, BodyBox()).tolist() == [False, False, True]


def test_rotation_is_applied():
    # sensor yawed by +90 deg: a point 1 m along sensor x is 1 m along base +y
    rot = quat_xyzw_to_rot(0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
    np.testing.assert_allclose(rot @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)
    pts = np.array([[0.1, 0.0, 0.0]])          # -> base (0, 0.1, 0) + t: inside the box
    assert keep_mask(pts, rot, np.zeros(3), BodyBox()).tolist() == [False]


def test_empty_box_rejected():
    with pytest.raises(ValueError):
        BodyBox(x_min=0.5, x_max=0.1)


# ------------------------------------------------------------------------------- cmd gate
INF = float("inf")


def test_gate_zero_until_ready_then_clamped():
    gate = CmdGate(GateLimits(vx_min=-0.5, vx_max=1.0, vy_max=0.5, wz_max=1.0, timeout_s=0.5,
                              accel_lin=INF, accel_yaw=INF))
    gate.update(2.5, -1.2, 3.0, t=10.0)
    assert gate.output(10.1) == (0.0, 0.0, 0.0)
    gate.set_ready(True)
    assert gate.output(10.1) == (1.0, -0.5, 1.0)
    assert gate.clamped_count == 1
    gate.update(-2.0, 0.2, -0.3, t=10.2)
    assert gate.output(10.3) == (-0.5, 0.2, -0.3)


def test_gate_stale_input_stops():
    gate = CmdGate(GateLimits(timeout_s=0.5, accel_lin=INF, accel_yaw=INF))
    gate.set_ready(True)
    assert gate.output(0.0) == (0.0, 0.0, 0.0)        # nothing received yet
    gate.update(0.4, 0.0, 0.0, t=1.0)
    assert gate.output(1.4) == (0.4, 0.0, 0.0)
    assert gate.output(1.6) == (0.0, 0.0, 0.0)


def test_gate_not_ready_again_stops():
    gate = CmdGate()
    gate.set_ready(True)
    gate.update(0.5, 0.0, 0.0, t=0.0)
    gate.output(0.0)
    gate.set_ready(False)
    assert gate.output(0.02) == (0.0, 0.0, 0.0)       # stop is immediate, not rate-limited


def test_gate_rate_limits_sign_flips():
    gate = CmdGate(GateLimits(vy_max=0.5, wz_max=1.0, accel_lin=1.0, accel_yaw=2.0, timeout_s=1.0))
    gate.set_ready(True)
    t, outs = 0.0, []
    for k in range(50):                               # 50 Hz, command flips sign every tick
        s = 1 if k % 2 == 0 else -1
        gate.update(0.8, 0.5 * s, 1.0 * s, t)
        outs.append(gate.output(t))
        t += 0.02
    vy = np.array([o[1] for o in outs])
    wz = np.array([o[2] for o in outs])
    assert np.abs(np.diff(vy)).max() <= 1.0 * 0.02 + 1e-9
    assert np.abs(np.diff(wz)).max() <= 2.0 * 0.02 + 1e-9
    assert np.abs(vy).max() < 0.05 and np.abs(wz).max() < 0.05   # flips average out instead of hitting limits
    vx = np.array([o[0] for o in outs])
    assert vx[-1] == pytest.approx(0.8) and vx[1] - vx[0] <= 0.02 + 1e-9   # ramps to the steady command


def test_gate_long_gap_does_not_jump():
    gate = CmdGate(GateLimits(accel_lin=1.0))
    gate.set_ready(True)
    gate.update(0.8, 0.0, 0.0, 0.0)
    gate.output(0.0)
    gate.update(0.8, 0.0, 0.0, 5.0)
    assert gate.output(5.0)[0] <= 1.0 * CmdGate.MAX_DT + 1e-9


# ------------------------------------------------------------------------------- bring-up
def test_joy_messages_only_safe_combos():
    axes, buttons = joy_arrays("getup")
    assert buttons[A] == 1 and sum(buttons) == 1 and not any(axes)
    axes, buttons = joy_arrays("rl")
    assert buttons[RB] == 1 and sum(buttons) == 1 and axes[DPAD_Y] > 0 and sum(axes) == 1.0
    axes, buttons = joy_arrays("nav")
    assert buttons[X] == 1 and sum(buttons) == 1 and not any(axes)   # X alone, never RB+X (pause)
    axes, buttons = joy_arrays("release")
    assert not any(buttons) and not any(axes)
    assert len(buttons) == 11 and len(axes) == 8                     # rl_sim indexes up to 10 / 7
    with pytest.raises(ValueError):
        joy_arrays("reset")


def run(core, schedule, dt=0.05, t_end=30.0):
    """schedule(t) -> (z, upright); returns [(t, press)] for non-None presses."""
    out, t = [], 0.0
    while t < t_end:
        z, up = schedule(t)
        press = core.step(t, z, up)
        if press is not None:
            out.append((round(t, 2), press))
        t += dt
    return out


def test_bringup_happy_path():
    p = BringupParams(settle_s=1.0, getup_min_s=4.0, getup_s=8.0, rl_s=2.0)
    core = Bringup(p)
    # lying (z 0.10) until the GetUp press at t=1, standing (0.30) from t=3
    presses = run(core, lambda t: (0.10 if t < 3.0 else 0.30, 1.0), t_end=12.0)
    names = [name for _, name in presses]
    assert names == ["getup", "release", "rl", "release", "nav", "release"]
    assert core.ready
    t_getup, t_rl, t_nav = (dict((n, t) for t, n in presses)[k] for k in ("getup", "rl", "nav"))
    assert t_rl - t_getup >= p.getup_min_s - 1e-6     # not before GetUp's interpolation is done
    assert t_nav - t_rl >= p.rl_s - 1e-6


def test_bringup_standing_early_still_waits_getup_min():
    core = Bringup(BringupParams(settle_s=0.5, getup_min_s=4.0, getup_s=8.0))
    presses = run(core, lambda t: (0.30, 1.0), t_end=4.0)       # standing at once
    assert [name for _, name in presses] == ["getup", "release"]


def test_bringup_waits_for_odometry():
    core = Bringup(BringupParams(settle_s=1.0))
    presses = run(core, lambda t: (None, None) if t < 5.0 else (0.1, 1.0), t_end=6.5)
    # nothing before odometry arrives at t=5, GetUp settle_s after it
    assert presses[0][1] == "getup" and 5.9 <= presses[0][0] <= 6.1


def test_bringup_retries_then_fails():
    core = Bringup(BringupParams(settle_s=0.5, getup_min_s=1.0, getup_s=2.0, retries=2))
    presses = run(core, lambda t: (0.10, 1.0), t_end=20.0)        # never stands up
    assert [name for _, name in presses].count("getup") == 3
    assert core.state == "failed" and not core.ready


def test_bringup_detects_fall():
    core = Bringup(BringupParams(settle_s=0.5, getup_min_s=3.0, getup_s=6.0, rl_s=1.0, fall_hold_s=1.0))
    run(core, lambda t: (0.10 if t < 2.0 else 0.30, 1.0), t_end=8.0)
    assert core.ready
    assert core.step(8.1, 0.30, 0.2) is None                       # tipped over ...
    assert core.ready                                              # ... not yet a fall
    core.step(8.6, 0.30, 0.2)
    core.step(9.2, 0.30, 0.2)                                      # still tipped after > 1 s
    assert core.state == "fallen" and not core.ready


def test_bringup_tolerates_switch_transient():
    """loco_1 in Gazebo: right after RB+DPadUp the base bounces to 0.54 m and tilts, then stands."""
    p = BringupParams(settle_s=0.5, getup_min_s=3.0, getup_s=6.0, rl_s=4.0)
    core = Bringup(p)

    def posture(t):
        if t < 2.0:
            return 0.10, 1.0                   # lying
        if 4.0 <= t < 5.5:
            return 0.54, 0.67                  # jolt after the switch (rl pressed at ~3.5 s)
        return 0.30, 1.0
    presses = run(core, posture, t_end=12.0)
    assert [name for _, name in presses].count("nav") == 1 and core.ready


def test_bringup_transient_tilt_in_ready_is_not_a_fall():
    core = Bringup(BringupParams(settle_s=0.5, getup_min_s=3.0, getup_s=6.0, rl_s=1.0, fall_hold_s=1.0))
    run(core, lambda t: (0.10 if t < 2.0 else 0.30, 1.0), t_end=8.0)
    core.step(8.1, 0.30, 0.5)
    core.step(8.4, 0.30, 0.5)                                      # 0.3 s tilt
    core.step(8.5, 0.30, 1.0)                                      # recovered
    core.step(9.5, 0.30, 1.0)
    assert core.ready


def test_bringup_fails_when_rl_never_settles():
    p = BringupParams(settle_s=0.5, getup_min_s=3.0, getup_s=6.0, rl_s=2.0)
    core = Bringup(p)
    run(core, lambda t: (0.10, 1.0) if t < 2.0 else ((0.30, 1.0) if t < 4.0 else (0.50, 0.5)), t_end=12.0)
    assert core.state == "failed"


def ready_core(**kw):
    p = BringupParams(settle_s=0.5, getup_min_s=3.0, getup_s=6.0, rl_s=1.0, fall_hold_s=1.0, **kw)
    core = Bringup(p)
    run(core, lambda t: (0.10 if t < 2.0 else 0.30, 1.0), t_end=8.0)
    assert core.ready
    return core


def drive(core, posture, t0, t1, dt=0.05):
    out, t = [], t0
    while t < t1:
        z, up = posture(t)
        a = core.step(t, z, up)
        if a is not None:
            out.append((round(t, 2), a))
        t += dt
    return out


def test_fall_recovery_teleports_and_returns_to_ready_without_x():
    core = ready_core(max_recoveries=3)
    # tipped over at 8 s; after the teleport (base upright again) the robot stands
    state = {"down": True}

    def posture(t):
        return (0.10, 0.0) if state["down"] else (0.30, 1.0)
    acts = []
    t = 8.0
    while t < 30.0:
        a = core.step(t, *posture(t))
        if a is not None:
            acts.append(a)
            if a == "teleport":
                state["down"] = False
        t += 0.05
    assert acts == ["getup", "release", "teleport", "rl", "release"]   # A, teleport, RB+DPadUp; no X
    assert core.ready and core.recoveries == 1


def test_not_ready_while_recovering():
    core = ready_core(max_recoveries=1)
    drive(core, lambda t: (0.10, 0.0), 8.0, 9.5)        # fall confirmed after 1 s
    assert core.state == "recover_getup" and not core.ready


def test_recovery_retries_teleport_then_gives_up():
    core = ready_core(max_recoveries=2, retries=1)
    acts = [a for _, a in drive(core, lambda t: (0.10, 0.0), 8.0, 40.0)]   # never stands again
    assert acts.count("teleport") == 2                  # first try + 1 retry
    assert core.state == "fallen" and not core.ready


def test_recoveries_are_capped():
    core = ready_core(max_recoveries=1)
    flip = {"down": True}

    def posture(t):
        return (0.10, 0.0) if flip["down"] else (0.30, 1.0)
    t = 8.0
    while t < 25.0:                                     # first fall: recovered
        if core.step(t, *posture(t)) == "teleport":
            flip["down"] = False
        t += 0.05
    assert core.ready and core.recoveries == 1
    drive(core, lambda t: (0.10, 0.0), 25.0, 27.0)      # second fall: no recovery left
    assert core.state == "fallen"


def test_default_is_no_recovery():
    core = ready_core()
    drive(core, lambda t: (0.10, 0.0), 8.0, 10.0)
    assert core.state == "fallen" and core.recoveries == 0
