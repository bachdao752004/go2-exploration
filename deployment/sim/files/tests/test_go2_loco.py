"""Go2NavigationLocoPolicy without Isaac Sim: isaacsim modules are stubbed, the ONNX path is real.

    cd deployment/isaacsim/vm_isaac && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -q
Checks: name-based joint mapping, 45-d observation layout/scales, action smoothing + hip scaling,
LSTM state threading (ONNX via the controller == exported TorchScript policy.pt step by step).
"""
import os
import sys
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
NAVIGATION_DIR = os.environ.get("NAVIGATION_DIR", os.path.join(ROOT, "..", "..", "..", "navigation"))
LOGS = os.path.join(NAVIGATION_DIR, "logs", "rsl_rl", "go2_lidar", "loco_1", "exported")


def _install_stubs():
    def quat_to_rot_matrix(q):
        w, x, y, z = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    class ArticulationAction:
        def __init__(self, joint_positions=None, joint_indices=None):
            self.joint_positions, self.joint_indices = joint_positions, joint_indices

    class PolicyController:
        def __init__(self, *a, **k):
            pass

        def post_reset(self):
            pass

    mods = {
        "isaacsim": types.ModuleType("isaacsim"),
        "isaacsim.core": types.ModuleType("isaacsim.core"),
        "isaacsim.core.utils": types.ModuleType("isaacsim.core.utils"),
        "isaacsim.core.utils.rotations": types.SimpleNamespace(quat_to_rot_matrix=quat_to_rot_matrix),
        "isaacsim.core.utils.types": types.SimpleNamespace(ArticulationAction=ArticulationAction),
        "isaacsim.robot": types.ModuleType("isaacsim.robot"),
        "isaacsim.robot.policy": types.ModuleType("isaacsim.robot.policy"),
        "isaacsim.robot.policy.examples": types.ModuleType("isaacsim.robot.policy.examples"),
        "isaacsim.robot.policy.examples.controllers": types.SimpleNamespace(PolicyController=PolicyController),
    }
    sys.modules.update(mods)


_install_stubs()
pytest.importorskip("onnxruntime")
from policies.platforms.go2.navigation.controllers import loco  # noqa: E402

# Isaac Sim DOF order differs from training order on purpose (leg-major) to exercise the mapping.
SIM_ORDER = ["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
             "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint", "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint"]


class FakeView:
    def set_gains(self, kp, kd):
        self.kp, self.kd = kp, kd

    def set_max_efforts(self, e):
        self.eff = e

    def set_max_joint_velocities(self, v):
        self.vel = v


class FakeRobot:
    def __init__(self, rng):
        self.dof_names = SIM_ORDER
        self._articulation_view = FakeView()
        self.rng = rng
        self.applied = []
        self.step()

    def step(self):
        self.q = np.array([loco.DEFAULT_JOINT_POS[n] for n in SIM_ORDER]) + self.rng.normal(0, 0.05, 12)
        self.dq = self.rng.normal(0, 1.0, 12)
        self.w = self.rng.normal(0, 0.3, 3)
        yaw = self.rng.uniform(-3, 3)
        self.quat = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])

    def initialize(self, physics_sim_view=None):
        pass

    def get_articulation_controller(self):
        return types.SimpleNamespace(set_effort_modes=lambda m: None, switch_control_mode=lambda m: None)

    def get_world_pose(self):
        return np.zeros(3), self.quat

    def get_angular_velocity(self):
        return self.w

    def get_joint_positions(self):
        return self.q

    def get_joint_velocities(self):
        return self.dq

    def apply_action(self, a):
        self.applied.append(a)


def make_controller(rng):
    c = loco.Go2NavigationLocoPolicy.__new__(loco.Go2NavigationLocoPolicy)
    c.robot = FakeRobot(rng)
    c.policy = loco.load_onnx_session(loco.CHECKPOINT_PATH)
    c._decimation = 4
    c._startup_hold_steps = 0
    c._reset_state()
    c.initialize()
    return c


def test_mapping_gains_and_obs_layout():
    c = make_controller(np.random.default_rng(0))
    assert [SIM_ORDER[i] for i in c._idx] == list(loco.TRAIN_JOINT_ORDER)
    assert np.allclose(c.robot._articulation_view.kp, 35.0) and np.allclose(c.robot._articulation_view.kd, 0.5)
    obs = c._observation([3.0, -2.0, 1.0])  # vx, vy beyond limits -> clamped
    assert obs.shape == (45,)
    assert np.allclose(obs[6:9], [2.5 * 2.0, -1.5 * 2.0, 1.0 * 0.25])
    assert np.allclose(obs[9:21], c.robot.q[c._idx] - c._default_train, atol=1e-6)
    assert np.allclose(obs[21:33], c.robot.dq[c._idx] * 0.05, atol=1e-6)
    assert np.allclose(obs[3:6], [0, 0, -1], atol=1e-6)  # level base, any yaw


def test_action_smoothing_and_hip_scale():
    c = make_controller(np.random.default_rng(1))
    c.forward(0.005, [0.5, 0, 0])
    a1 = c._action.copy()
    c.forward(0.005, [0.5, 0, 0])  # not a policy tick: same target re-applied
    c.forward(0.005, [0.5, 0, 0])
    c.forward(0.005, [0.5, 0, 0])
    c.forward(0.005, [0.5, 0, 0])  # 5th physics step -> new policy tick
    a2 = c._action
    expect = 0.8 * a2 + 0.2 * a1
    expect = expect * 0.25
    expect[c._hip] *= 0.5
    assert np.allclose(c._target, c._default_train + expect, atol=1e-6)
    last = c.robot.applied[-1]
    assert np.array_equal(last.joint_indices, c._idx)


def test_onnx_matches_torchscript_with_lstm_state():
    torch = pytest.importorskip("torch")
    pt = os.path.join(LOGS, "policy.pt")
    if not os.path.exists(pt):
        pytest.skip("exported policy.pt not present")
    ts = torch.jit.load(pt)
    ts.eval()
    rng = np.random.default_rng(2)
    c = make_controller(rng)
    if hasattr(ts, "hidden_state"):
        ts.hidden_state = torch.zeros(1, 1, 256)
        ts.cell_state = torch.zeros(1, 1, 256)
    for _ in range(20):
        c.robot.step()
        obs = c._observation(rng.uniform(-1, 1, 3))
        a_onnx = c._run(obs)
        with torch.no_grad():
            a_ts = ts(torch.from_numpy(obs).reshape(1, -1)).numpy().reshape(-1)
        assert np.allclose(a_onnx, a_ts, atol=1e-4), (a_onnx - a_ts)
