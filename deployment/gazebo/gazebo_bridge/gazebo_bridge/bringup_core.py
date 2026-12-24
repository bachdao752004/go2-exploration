"""Go2 bring-up sequence for rl_sar's FSM, driven through /joy (pure Python, no ROS).

rl_sar (rl_sim.cpp, fsm_go2.hpp, rl_sdk.cpp) reads an F710-style /joy message:
    A                  Passive -> GetUp
    RB + DPadUp        GetUp   -> RL locomotion
    X                  toggle navigation mode (then rl_sim follows /cmd_vel)
Other combos do things we must never send: RB+X pauses physics, RB+Y resets the world, LB+X /
B / A in RL mode leave locomotion. So the sequence only ever sends these three presses, each
followed by an all-zero "release" message, and X exactly once (it is a toggle).

Sequence: wait for odometry and `settle_s` -> A -> wait at least `getup_min_s` and until the base is
up (z >= stand_z and upright) -> RB+DPadUp -> wait `rl_s` and until standing -> X -> READY. GetUp is retried
`retries` times. In READY the robot counts as fallen when it stays tipped over or below `fallen_z` for `fall_hold_s`.

Fall recovery (`max_recoveries` > 0, sim only): instead of ending in FALLEN, press A (RL locomotion -> GetUp:
the legs interpolate to the standing pose), ask the node to 'teleport' the base upright where it lies
(gazebo set_entity_state), wait as in bring-up, RB+DPadUp, and back to READY. X is not pressed again:
navigation mode is a toggle that rl_sar keeps across FSM states. A recovery that does not stand up within
getup_s is teleported again (`retries` times); after `max_recoveries` recoveries a fall is final (FALLEN).
"""
from dataclasses import dataclass

NUM_BUTTONS = 11
NUM_AXES = 8
A, X, RB = 0, 2, 5
DPAD_Y = 7


def joy_arrays(press: str) -> tuple[list[float], list[int]]:
    """(axes, buttons) for one press: 'getup' | 'rl' | 'nav' | 'release'."""
    axes = [0.0] * NUM_AXES
    buttons = [0] * NUM_BUTTONS
    if press == "getup":
        buttons[A] = 1
    elif press == "rl":
        buttons[RB] = 1
        axes[DPAD_Y] = 1.0
    elif press == "nav":
        buttons[X] = 1
    elif press != "release":
        raise ValueError(f"unknown press {press!r}")
    return axes, buttons


@dataclass(frozen=True)
class BringupParams:
    settle_s: float = 3.0       # after the first odometry, let the spawned robot come to rest
    # GetUp from Passive interpolates 1 s + 2 s (fsm_go2.hpp) and accepts RB+DPadUp only once that
    # finishes; the base reaches standing height earlier. A press sent too early is ignored and the
    # robot would stay in GetUp. Sim time >= wall time here (Gazebo real-time factor <= 1).
    getup_min_s: float = 4.0
    getup_s: float = 8.0        # time allowed for GetUp before retrying
    # time in RL locomotion before enabling navigation. The first steps of a recurrent policy (cold
    # LSTM state) can jolt the robot: REASAN loco_1 in Gazebo bounced to z 0.39-0.54 m and tilted for
    # ~2 s, then stood still. Posture is only judged after this window; navigation is enabled at the
    # first standing sample after it, and bring-up fails if the robot is not standing by 2 * rl_s.
    rl_s: float = 4.0
    stand_z: float = 0.22       # base height (m) that counts as standing (Go2 stands at ~0.3)
    fallen_z: float = 0.15
    upright_min: float = 0.7    # -projected gravity z; 1 = upright
    fall_hold_s: float = 1.0    # a fall must persist this long (single tilted samples are transients)
    retries: int = 2
    release_after_s: float = 0.3
    max_recoveries: int = 0     # falls in READY recovered by a teleport + GetUp (0 = a fall ends the run)

    def __post_init__(self):
        if (min(self.settle_s, self.getup_min_s, self.rl_s, self.release_after_s) <= 0 or self.retries < 0
                or self.max_recoveries < 0):
            raise ValueError(f"invalid bring-up params: {self}")
        if self.getup_s <= self.getup_min_s:
            raise ValueError("getup_s must be longer than getup_min_s")


class Bringup:
    """step(t, z, upright) -> press to publish now ('getup' | 'rl' | 'nav' | 'release'), 'teleport' (the node
    sets the base upright in place), or None."""

    def __init__(self, params: BringupParams = BringupParams()):
        self.p = params
        self.state = "wait_odom"
        self._t_state = None
        self._release_at = None
        self._attempts = 0
        self._t_down = None
        self._teleport_next = False
        self.recoveries = 0

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    def _enter(self, state: str, t: float) -> None:
        self.state = state
        self._t_state = t

    def _press(self, press: str, t: float) -> str:
        self._release_at = t + self.p.release_after_s
        return press

    def step(self, t: float, z: float | None, upright: float | None) -> str | None:
        if self._release_at is not None and t >= self._release_at:
            self._release_at = None
            return "release"
        if self._release_at is not None:
            return None
        if self._teleport_next:
            self._teleport_next = False
            self._t_state = t           # recovery timers start once the base is back on its feet
            return "teleport"
        if z is None or upright is None:
            return None
        if self._t_state is None:
            self._t_state = t
        elapsed = t - self._t_state
        standing = z >= self.p.stand_z and upright >= self.p.upright_min

        if self.state == "wait_odom":
            if elapsed >= self.p.settle_s:
                self._attempts = 1
                self._enter("getup", t)
                return self._press("getup", t)
        elif self.state == "getup":
            if standing and elapsed >= self.p.getup_min_s:
                self._enter("rl", t)
                return self._press("rl", t)
            if elapsed >= self.p.getup_s:
                if self._attempts > self.p.retries:
                    self._enter("failed", t)
                    return None
                self._attempts += 1
                self._enter("getup", t)
                return self._press("getup", t)
        elif self.state == "rl":
            if elapsed >= self.p.rl_s and standing:
                self._enter("ready", t)
                return self._press("nav", t)
            if elapsed >= 2.0 * self.p.rl_s:       # never settled
                self._enter("failed", t)
                return None
        elif self.state == "ready":
            if z < self.p.fallen_z or upright < self.p.upright_min:
                if self._t_down is None:
                    self._t_down = t
                elif t - self._t_down >= self.p.fall_hold_s:
                    self._t_down = None
                    return self._fall(t)
            else:
                self._t_down = None
        elif self.state == "recover_getup":
            if standing and elapsed >= self.p.getup_min_s:
                self._enter("recover_rl", t)
                return self._press("rl", t)
            if elapsed >= self.p.getup_s:
                if self._attempts > self.p.retries:
                    self._enter("fallen", t)
                    return None
                self._attempts += 1
                self._teleport_next = True
                self._enter("recover_getup", t)
                return self._press("getup", t)   # harmless in GetUp; puts rl_sar there if A was missed
        elif self.state == "recover_rl":
            if elapsed >= self.p.rl_s and standing:
                self._enter("ready", t)          # navigation mode is still on: no X
                return None
            if elapsed >= 2.0 * self.p.rl_s:
                return self._fall(t)
        return None

    def _fall(self, t: float) -> str | None:
        if self.recoveries >= self.p.max_recoveries:
            self._enter("fallen", t)
            return None
        self.recoveries += 1
        self._attempts = 1
        self._teleport_next = True
        self._enter("recover_getup", t)
        return self._press("getup", t)
