"""Unitree Go2 + REASAN ``loco_1`` (Isaac Lab, ONNX with LSTM state) as a vm_isaac controller.

Everything here is copied from the training env, not from the hardware node:
navigation/go2_lidar/go2_lidar/tasks/go2_loco_env.py (+ the loco call inside go2_nav_env.py).

Observation (45), policy rate 50 Hz (physics 200 Hz, decimation 4):
    root ang vel (body) * 0.25            3
    projected gravity (body)              3
    cmd vx, vy * 2.0                      2   (cmd clamped to +-[2.5, 1.5, 3.0] like go2_nav_env)
    cmd wz * 0.25                         1
    joint pos - default (training order)  12
    joint vel * 0.05                      12
    last raw policy output                12
Action: a' = 0.8 a + 0.2 a_prev ; a' * 0.25 ; hip joints * 0.5 ; target = default + a'.
PD (what the policy actually trained with): the env __init__ overrides the cfg's 25.0 to
kp = 35 * U(0.9, 1.1), kd = 0.5 * U(0.9, 1.1) -> use kp 35, kd 0.5. Effort limit 23.5 Nm.
ONNX: obs [1,45], h_in/c_in [1,1,256] -> actions [1,12], h_out, c_out (state kept across calls).
NOTE: loco_1 was trained with vx in [0, 2.5] only (|vx| sampling); backward commands are off-dist.
"""
from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np
from isaacsim.core.utils.rotations import quat_to_rot_matrix
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.policy.examples.controllers import PolicyController

from policies.shared.onnx import load_onnx_session
from policies.shared.paths import PROJECT_ROOT, asset_path

CHECKPOINT_PATH = asset_path("go2", "navigation", "checkpoints", "loco_1.onnx")
LOCAL_USD = os.path.join(PROJECT_ROOT, "robots_usd", "go2", "go2.usd")
NUCLEUS_USD_SUFFIX = "/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd"

# Isaac Lab articulation order used in training (= locomotion_node.cpp sim_joint_names).
TRAIN_JOINT_ORDER = (
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
)
DEFAULT_JOINT_POS = {  # isaaclab_assets UNITREE_GO2_CFG.init_state
    "FL_hip_joint": 0.1, "RL_hip_joint": 0.1, "FR_hip_joint": -0.1, "RR_hip_joint": -0.1,
    "FL_thigh_joint": 0.8, "FR_thigh_joint": 0.8, "RL_thigh_joint": 1.0, "RR_thigh_joint": 1.0,
    "FL_calf_joint": -1.5, "FR_calf_joint": -1.5, "RL_calf_joint": -1.5, "RR_calf_joint": -1.5,
}
KP, KD = 35.0, 0.5
EFFORT_LIMIT = 23.5
VEL_LIMIT = 30.0
ACTION_SCALE = 0.25
CMD_LIMIT = np.array([2.5, 1.5, 3.0])
CMD_SCALE = np.array([2.0, 2.0, 0.25])
LSTM_SHAPE = (1, 1, 256)


def resolve_go2_usd() -> str:
    """GO2_USD_PATH env > robots_usd/go2/go2.usd > Isaac assets server (needs network)."""
    env = os.getenv("GO2_USD_PATH")
    if env:
        return env
    if os.path.exists(LOCAL_USD):
        return LOCAL_USD
    from isaacsim.storage.native import get_assets_root_path

    return get_assets_root_path() + NUCLEUS_USD_SUFFIX


def _find_articulation_root(prim_path: str) -> Optional[str]:
    from pxr import UsdPhysics
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(prim_path)
    if not root.IsValid():
        return None
    from pxr import Usd

    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            return str(prim.GetPath())
    return None


class Go2NavigationLocoPolicy(PolicyController):
    """Go2 velocity-command locomotion with REASAN loco_1 (consumes vm_isaac's /cmd_vel)."""

    def __init__(
        self,
        prim_path: str,
        root_path: Optional[str] = None,
        name: str = "go2",
        usd_path: Optional[str] = None,
        position: Optional[np.ndarray] = None,
        orientation: Optional[np.ndarray] = None,  # (w, x, y, z)
        **_ignored: Any,
    ) -> None:
        usd_path = usd_path or resolve_go2_usd()
        # Reference the USD first so the articulation root can be located (Isaac Lab's go2.usd
        # carries ArticulationRootAPI on a child prim, not on the referencing Xform).
        from isaacsim.core.utils.prims import define_prim, get_prim_at_path

        prim = get_prim_at_path(prim_path)
        if not prim.IsValid():
            prim = define_prim(prim_path, "Xform")
            prim.GetReferences().AddReference(usd_path)
        root_path = root_path or _find_articulation_root(prim_path)
        super().__init__(name, prim_path, root_path, usd_path, position, orientation)

        self.policy = load_onnx_session(os.getenv("GO2_LOCO_POLICY_PATH", CHECKPOINT_PATH))
        self._decimation = 4
        self._startup_hold_steps = int(os.getenv("GO2_STARTUP_HOLD_STEPS", "100"))
        self._reset_state()

    # ------------------------------------------------------------------ state
    def _reset_state(self) -> None:
        self._policy_counter = 0
        self._h = np.zeros(LSTM_SHAPE, dtype=np.float32)
        self._c = np.zeros(LSTM_SHAPE, dtype=np.float32)
        self._action = np.zeros(12, dtype=np.float32)  # last raw output (obs term)
        self._prev_action = np.zeros(12, dtype=np.float32)  # output before that (smoothing)
        self._target = None

    def initialize(self, physics_sim_view=None):
        """Own init (no Isaac Lab env.yaml): name-based joint map, training PD gains and limits."""
        self.robot.initialize(physics_sim_view=physics_sim_view)
        ctrl = self.robot.get_articulation_controller()
        ctrl.set_effort_modes("force")
        ctrl.switch_control_mode("position")

        dof_names = list(self.robot.dof_names)
        missing = [n for n in TRAIN_JOINT_ORDER if n not in dof_names]
        if missing:
            raise RuntimeError(f"Go2 USD is missing joints {missing}; dof_names={dof_names}")
        self._idx = np.array([dof_names.index(n) for n in TRAIN_JOINT_ORDER])
        self._hip = np.array(["hip" in n for n in TRAIN_JOINT_ORDER])
        n = len(dof_names)
        self.default_pos = np.zeros(n)
        for i, name in enumerate(dof_names):
            self.default_pos[i] = DEFAULT_JOINT_POS.get(name, 0.0)
        self._default_train = self.default_pos[self._idx]

        view = self.robot._articulation_view
        view.set_gains(np.full((1, n), KP, np.float32), np.full((1, n), KD, np.float32))
        view.set_max_efforts(np.full((1, n), EFFORT_LIMIT, np.float32))
        view.set_max_joint_velocities(np.full((1, n), VEL_LIMIT, np.float32))
        self._reset_state()
        print(f"[Go2NavigationLocoPolicy] dof order {dof_names} -> training order map {self._idx.tolist()}")

    def post_reset(self) -> None:
        super().post_reset()
        self._reset_state()

    # ------------------------------------------------------------------ policy
    def _observation(self, command) -> np.ndarray:
        _, q_IB = self.robot.get_world_pose()
        R_BI = quat_to_rot_matrix(q_IB).T
        ang_vel_b = R_BI @ self.robot.get_angular_velocity()
        gravity_b = R_BI @ np.array([0.0, 0.0, -1.0])
        cmd = np.clip(np.asarray(command, dtype=np.float64), -CMD_LIMIT, CMD_LIMIT) * CMD_SCALE
        q = self.robot.get_joint_positions()[self._idx]
        dq = self.robot.get_joint_velocities()[self._idx]
        return np.concatenate([
            ang_vel_b * 0.25, gravity_b, cmd, q - self._default_train, dq * 0.05, self._action,
        ]).astype(np.float32)

    def _run(self, obs: np.ndarray) -> np.ndarray:
        actions, self._h, self._c = self.policy.run(
            ["actions", "h_out", "c_out"], {"obs": obs.reshape(1, -1), "h_in": self._h, "c_in": self._c})
        a = np.nan_to_num(np.asarray(actions, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(a, -100.0, 100.0)

    def forward(self, dt, command):
        if self._policy_counter < self._startup_hold_steps:
            self.robot.apply_action(ArticulationAction(joint_positions=self.default_pos.copy()))
            self._policy_counter += 1
            return
        if self._target is None or self._policy_counter % self._decimation == 0:
            obs = self._observation(command)
            self._prev_action = self._action
            self._action = self._run(obs)
            smoothed = 0.8 * self._action + 0.2 * self._prev_action
            scaled = smoothed * ACTION_SCALE
            scaled[self._hip] *= 0.5
            self._target = self._default_train + scaled
        self.robot.apply_action(ArticulationAction(joint_positions=self._target, joint_indices=self._idx))
        self._policy_counter += 1
