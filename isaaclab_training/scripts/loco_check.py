"""P1 step 2 — how well does REASAN loco_1 track fixed velocity commands?

All envs receive the same scripted command sequence (each held SEG_S seconds). Per segment and env:
    error over the last MEASURE_S seconds (body-frame vx, vy, wz vs command)
    time until the main axis first reaches 90 % of the command
    stop distance (segment 'stop_from_1.5': distance travelled after the command drops to 0)
    falls (base contact / tilt -> the env resets; that env is marked fallen for the segment)
Run from 1_project/isaaclab_training:

    python scripts/loco_check.py --load_run loco_1 --num_envs 64 --headless

Outputs (--out_dir, default ../results): loco_check.csv (one row per segment, env-averaged),
loco_limits.yaml (largest commands per axis/direction with relative error < 15 % and no falls).
"""

import argparse
import os

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="P1: locomotion command-tracking check.")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--out_dir", type=str, default="../results")
parser.add_argument("--seg_s", type=float, default=5.0)
parser.add_argument("--measure_s", type=float, default=3.0)
parser.add_argument("--max_rel_err", type=float, default=0.15)
parser.add_argument("--disable_fabric", action="store_true", default=False)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest after the app is launched."""

import csv  # noqa: E402

import go2_lidar.tasks  # noqa: E402, F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from go2_lidar.tasks.go2_loco_env import Go2LocoEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunnerLoco  # noqa: E402

TASK = "Unitree-Go2-Locomotion"

# (name, vx, vy, wz, main axis index 0/1/2). A zero-command 'settle' is inserted before each segment.
SCHEDULE = [
    ("fwd_0.5", 0.5, 0.0, 0.0, 0), ("fwd_1.0", 1.0, 0.0, 0.0, 0), ("fwd_1.5", 1.5, 0.0, 0.0, 0),
    ("fwd_2.0", 2.0, 0.0, 0.0, 0), ("back_0.5", -0.5, 0.0, 0.0, 0), ("back_1.0", -1.0, 0.0, 0.0, 0),
    ("left_0.5", 0.0, 0.5, 0.0, 1), ("left_1.0", 0.0, 1.0, 0.0, 1),
    ("right_0.5", 0.0, -0.5, 0.0, 1), ("right_1.0", 0.0, -1.0, 0.0, 1),
    ("yaw+1.0", 0.0, 0.0, 1.0, 2), ("yaw+2.0", 0.0, 0.0, 2.0, 2),
    ("yaw-1.0", 0.0, 0.0, -1.0, 2), ("yaw-2.0", 0.0, 0.0, -2.0, 2),
    ("combo_1.0_0_1.0", 1.0, 0.0, 1.0, 0),
    ("pre_stop_1.5", 1.5, 0.0, 0.0, 0), ("stop_from_1.5", 0.0, 0.0, 0.0, 0),
]
SETTLE_S = 2.0


class LocoCheckEnv(Go2LocoEnv):
    """Commands come from self.fixed_cmd instead of random resampling."""

    def _reset_commands(self, masks=None):
        if not hasattr(self, "fixed_cmd"):
            self.fixed_cmd = torch.zeros(3, device=self.device)
        if masks is None:
            masks = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        masks = masks.squeeze()
        self._cmd_lin_vel[masks, :2] = self.fixed_cmd[:2]
        self._cmd_ang_vel[masks, 0] = self.fixed_cmd[2]
        self._cmd_resample_intervals[masks] = 1e9
        self._cmd_resample_accums[masks] = 0.0

    def set_command(self, vx, vy, wz):
        self.fixed_cmd = torch.tensor([vx, vy, wz], device=self.device)
        self._reset_commands()


def main():
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=args_cli.num_envs,
                            use_fabric=not args_cli.disable_fabric)
    agent_cfg = cli_args.parse_rsl_rl_cfg(TASK, args_cli)
    env_cfg.is_play_env = False
    env_cfg.episode_length_s = 1e5  # no time-outs during the schedule
    env_cfg.cmd_resample_interval = (1e9, 1e9)
    env_cfg.events.push_robot = None
    env_cfg.events.base_external_force_torque = None

    env = RslRlVecEnvWrapper(LocoCheckEnv(env_cfg), clip_actions=agent_cfg.clip_actions)
    base = env.unwrapped

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    resume_path = get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[loco_check] loading {resume_path}")
    runner = OnPolicyRunnerLoco(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path, load_optimizer=False)
    policy = runner.get_inference_policy(device=base.device)
    memory = getattr(runner.alg.policy, "memory_a", None)

    dt = base.step_dt
    obs = env.get_observations()["policy"]

    def run(seconds, record=False):
        nonlocal obs
        n = int(round(seconds / dt))
        vel = torch.zeros(n, base.num_envs, 3, device=base.device)
        pos = torch.zeros(n, base.num_envs, 2, device=base.device)
        fell = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
        for k in range(n):
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy(obs))
                obs = obs["policy"]
                if memory is not None:
                    memory.reset(dones)
            fell |= dones.bool()
            if record:
                vel[k, :, :2] = base._robot.data.root_com_lin_vel_b[:, :2]
                vel[k, :, 2] = base._robot.data.root_ang_vel_b[:, 2]
                pos[k] = base._robot.data.root_pos_w[:, :2]
        return vel, pos, fell

    rows = []
    for name, vx, vy, wz, axis in SCHEDULE:
        if not name.startswith("stop"):  # 'stop' must follow 'pre_stop' directly
            base.set_command(0.0, 0.0, 0.0)
            run(SETTLE_S)
        base.set_command(vx, vy, wz)
        vel, pos, fell = run(args_cli.seg_s, record=True)
        cmd = torch.tensor([vx, vy, wz], device=base.device)
        ok = ~fell
        m = int(round(args_cli.measure_s / dt))
        mean_v = vel[-m:].mean(0)  # (envs, 3)
        err = (mean_v - cmd).abs()
        c_main = abs([vx, vy, wz][axis])
        row = {"segment": name, "vx": vx, "vy": vy, "wz": wz, "n_envs": int(ok.sum()),
               "fall_rate": round(fell.float().mean().item(), 3)}
        for i, ax in enumerate(("vx", "vy", "wz")):
            row[f"meas_{ax}"] = round(mean_v[ok, i].mean().item(), 3) if ok.any() else float("nan")
            row[f"abs_err_{ax}"] = round(err[ok, i].mean().item(), 3) if ok.any() else float("nan")
        row["rel_err_main"] = round(err[ok, axis].mean().item() / c_main, 3) if (c_main > 0 and ok.any()) else ""
        if c_main > 0:
            reached = (vel[:, :, axis] * np.sign([vx, vy, wz][axis])) >= 0.9 * c_main
            first = torch.where(reached.any(0), reached.float().argmax(0).float() * dt,
                                torch.full_like(fell, float("nan"), dtype=torch.float))
            row["t90_s"] = round(torch.nanmean(first[ok]).item(), 2) if ok.any() else float("nan")
        else:
            row["t90_s"] = ""
        if name.startswith("stop"):
            speed = vel[:, :, :2].norm(dim=-1)
            still = speed < 0.1
            k_stop = torch.where(still.any(0), still.float().argmax(0), torch.full_like(still[0], speed.shape[0] - 1,
                                                                                         dtype=torch.long))
            stop_pos = pos[k_stop, torch.arange(base.num_envs, device=base.device)]
            stop_dist = (stop_pos - pos[0]).norm(dim=-1)
            row["stop_dist_m"] = round(stop_dist[ok].mean().item(), 3) if ok.any() else float("nan")
        else:
            row["stop_dist_m"] = ""
        rows.append(row)
        print(row)

    os.makedirs(args_cli.out_dir, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(args_cli.out_dir, "loco_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    def good(r):
        return r["fall_rate"] == 0 and r["rel_err_main"] != "" and r["rel_err_main"] < args_cli.max_rel_err

    limits = {}
    for ax, idx in (("vx", 0), ("vy", 1), ("wz", 2)):
        single = [r for r in rows if r["segment"].split("_")[0] in ("fwd", "back", "left", "right")
                  or r["segment"].startswith("yaw")]
        pos_ok = [r[ax] for r in single if r[ax] > 0 and [r["vx"], r["vy"], r["wz"]].count(0.0) == 2 and good(r)]
        neg_ok = [r[ax] for r in single if r[ax] < 0 and [r["vx"], r["vy"], r["wz"]].count(0.0) == 2 and good(r)]
        limits[ax] = [min(neg_ok) if neg_ok else 0.0, max(pos_ok) if pos_ok else 0.0]
    stop = [r for r in rows if r["segment"].startswith("stop")]
    with open(os.path.join(args_cli.out_dir, "loco_limits.yaml"), "w") as f:
        f.write(f"# from scripts/loco_check.py, {resume_path}\n")
        f.write(f"# tracked = relative error < {args_cli.max_rel_err:.0%} over the last {args_cli.measure_s}s"
                f" of a {args_cli.seg_s}s hold, no falls, {base.num_envs} envs\n")
        for ax, (lo, hi) in limits.items():
            f.write(f"{ax}: [{lo}, {hi}]\n")
        if stop:
            f.write(f"stop_distance_from_1.5: {stop[0]['stop_dist_m']}\n")
        f.write(f"any_falls: {any(r['fall_rate'] > 0 for r in rows)}\n")
    print("limits:", limits)
    print("saved", os.path.join(args_cli.out_dir, "loco_check.csv"), "and loco_limits.yaml")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
