"""P1 step 3b — measure REASAN nav_1 (-> filter_1 -> loco_1) on CogniPlan-map crops.

Each env repeatedly: spawn at a sampled start (random yaw), drive to the paired goal, end with
    reached   distance to goal < 0.5 m
    blocked   no 0.2 m improvement of the best distance for 4 s
    timeout   t > T_max = 3 * d_path / 1.0 m/s + 5 s
    collision undesired body contact (thigh/calf/hip/base/head) -- terminates, as in training
    fell      base contact or tilt (projected gravity z > -0.75)
and appends one row to the CSV. Run from 1_project/isaaclab_training:

    python scripts/nav_eval.py --load_run nav_1 --num_envs 256 --n_runs 6000 --headless

Outputs (--out_dir, default ../results): nav_runs.csv, nav_pairs.csv, nav_layout.npz
Then: python scripts/fit_outcome_model.py ../results/nav_runs.csv
"""

import argparse
import glob
import os

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="P1: evaluate the Go2 nav stack on occupancy-map crops.")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--n_runs", type=int, default=6000, help="stop after this many finished episodes")
parser.add_argument("--maps", type=str, default="../datasets/cogniplan_maps/maps_eval",
                    help="dir with room/ tunnel/ outdoor/ subdirs (EVAL maps only)")
parser.add_argument("--max_crops", type=int, default=33)
parser.add_argument("--n_per_bin", type=int, default=20, help="pairs per 1 m distance band per crop")
parser.add_argument("--layout_seed", type=int, default=0)
parser.add_argument("--out_dir", type=str, default="../results")
parser.add_argument("--blocked_window", type=float, default=4.0, help="s without 0.2 m progress -> blocked")
parser.add_argument("--disable_fabric", action="store_true", default=False)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest after the app is launched."""

import csv  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import go2_lidar.tasks  # noqa: E402, F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from go2_lidar.tasks.go2_nav_env import Go2NavEnv  # noqa: E402
from go2_lidar.terrain import occupancy_nav_generator as ong  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

TASK = "Unitree-Go2-Navigation"
REACH_DIST = 0.5
PROGRESS_EPS = 0.2
CSV_FIELDS = ["run_id", "env_id", "pair_id", "crop_id", "map", "d_euclid", "d_path", "min_clearance",
              "max_turn_deg", "n_turns", "los", "init_turn_deg", "outcome", "t_elapsed", "t_max",
              "final_dist", "n_contacts", "fell"]


class NavEvalEnv(Go2NavEnv):
    """Go2NavEnv with fixed start/goal pairs, per-pair time limits and outcome logging."""

    def __init__(self, cfg, blocked_window, **kwargs):
        super().__init__(cfg, **kwargs)  # builds the terrain -> fills ong.LAST_LAYOUT
        pairs = self._eval_pairs = ong.LAST_LAYOUT["pairs"]
        assert len(pairs) == self._flat_patches_1.shape[0]
        self._env_type[:] = 1  # every env uses the 'general' patches (= our pairs)
        d_path = torch.tensor([p["d_path"] for p in pairs], device=self.device)
        self._eval_tmax = 3.0 * d_path / 1.0 + 5.0
        self._eval_blocked_window = blocked_window
        n = self.num_envs
        self._eval_pair = torch.zeros(n, dtype=torch.long, device=self.device)
        self._eval_best = torch.full((n,), 1e9, device=self.device)
        self._eval_last_improve = torch.zeros(n, device=self.device)
        self._eval_init_turn = torch.zeros(n, device=self.device)
        self.eval_rows: list[dict] = []

    def _reset_robot_and_cmd(self, env_ids):
        super()._reset_robot_and_cmd(env_ids)
        if not hasattr(self, "_eval_pair"):  # called during super().__init__? keep upstream behaviour
            return
        env_ids = env_ids.flatten()
        pair = self._goal_idx_general[env_ids]
        self._eval_pair[env_ids] = pair
        self._cmd_goal_w[env_ids, :2] = self._flat_patches_1_goals[pair, :2]  # exact goal (no +-0.25 noise)
        self._episode_length_sec_per_env[env_ids] = self._eval_tmax[pair]
        self._eval_best[env_ids] = 1e9
        self._eval_last_improve[env_ids] = 0.0

    def _get_dones(self):
        t = self.episode_length_buf.float() * self.step_dt
        dist = torch.norm(self._cmd_goal_w[:, :2] - self._robot.data.root_pos_w[:, :2], dim=-1)

        first = self.episode_length_buf == 1  # heading error at the start of the episode
        self._eval_init_turn[first] = self._cmd_goal_heading_b[first, 0]

        improved = dist < self._eval_best - PROGRESS_EPS
        self._eval_best = torch.where(improved, dist, self._eval_best)
        self._eval_last_improve = torch.where(improved, t, self._eval_last_improve)

        net = self._contact_sensor.data.net_forces_w_history
        fell = torch.any(torch.max(torch.norm(net[:, :, self._base_id_cs], dim=-1), dim=1)[0] > 1.0, dim=1)
        fell |= -self._robot.data.projected_gravity_b[:, 2] < 0.75
        collided = torch.any(torch.norm(
            self._contact_sensor.data.net_forces_w[:, self._undesired_contact_body_ids_cs, :], dim=-1) > 1.0, dim=1)
        reached = dist < REACH_DIST
        blocked = (t - self._eval_last_improve) > self._eval_blocked_window
        time_out = t >= self._episode_length_sec_per_env

        outcome = torch.full_like(self.episode_length_buf, -1)
        for code, mask in ((4, time_out), (3, blocked), (2, reached), (1, collided), (0, fell)):  # priority: last wins
            outcome[mask] = code
        done = outcome >= 0
        done &= self.episode_length_buf > 1  # ignore the reset step itself

        if done.any():
            names = ("fell", "collision", "reached", "blocked", "timeout")
            for i in torch.nonzero(done).flatten().tolist():
                p = self._eval_pairs[self._eval_pair[i].item()]
                self.eval_rows.append({
                    "env_id": i, "pair_id": self._eval_pair[i].item(), "crop_id": p["crop_id"],
                    "map": os.path.basename(p["map"]), "d_euclid": round(p["d_euclid"], 3),
                    "d_path": round(p["d_path"], 3), "min_clearance": round(p["min_clearance"], 3),
                    "max_turn_deg": round(p["max_turn_deg"], 1), "n_turns": p["n_turns"], "los": int(p["los"]),
                    "init_turn_deg": round(math.degrees(self._eval_init_turn[i].item()), 1),
                    "outcome": names[outcome[i].item()], "t_elapsed": round(t[i].item(), 2),
                    "t_max": round(self._episode_length_sec_per_env[i].item(), 2),
                    "final_dist": round(dist[i].item(), 3), "n_contacts": int(collided[i].item()),
                    "fell": int(fell[i].item()),
                })

        terminated = done & (outcome != 4)
        timed_out = done & (outcome == 4)
        self._reset_buf[:] = done
        self._timeout_buf[:] = timed_out
        return terminated, timed_out


def default_map_paths(root):
    per_type = [sorted(glob.glob(os.path.join(root, k, "*.png")),
                       key=lambda s: int(os.path.splitext(s)[0].rsplit("_", 1)[-1]))
                for k in ("room", "tunnel", "outdoor")]
    assert all(per_type), f"missing maps under {root}"
    return [p for trio in zip(*per_type) for p in trio]  # interleave types


def main():
    ong.LAYOUT_SPEC.update(map_paths=default_map_paths(args_cli.maps), max_crops=args_cli.max_crops,
                           n_per_bin=args_cli.n_per_bin, seed=args_cli.layout_seed)

    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=args_cli.num_envs,
                            use_fabric=not args_cli.disable_fabric)
    agent_cfg = cli_args.parse_rsl_rl_cfg(TASK, args_cli)
    env_cfg.is_play_env = False  # no UI / camera tracking; actor rays keep the training noise
    env_cfg.events.push_robot = None
    env_cfg.data_collection_type = "none"
    env_cfg.use_predicted_rays = False
    env_cfg.use_dynamic_obstacle = False
    env_cfg.wait_for_key = False
    env_cfg.set_raycaster_measure_pattern("1x")  # as in train_nav.py
    env_cfg.terrain.terrain_generator = ong.make_terrain_cfg()

    env = NavEvalEnv(env_cfg, args_cli.blocked_window)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    resume_path = get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[nav_eval] loading {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device, use_ray=True)
    runner.load(resume_path, load_optimizer=False)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    memory = runner.alg.policy.memory_a

    os.makedirs(args_cli.out_dir, exist_ok=True)
    runs_csv = os.path.join(args_cli.out_dir, "nav_runs.csv")
    base = env.unwrapped
    with open(os.path.join(args_cli.out_dir, "nav_pairs.csv"), "w", newline="") as f:
        keys = ["pair_id", "crop_id", "map", "d_euclid", "d_path", "min_clearance", "max_turn_deg", "n_turns", "los"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for i, p in enumerate(ong.LAST_LAYOUT["pairs"]):
            w.writerow({k: (i if k == "pair_id" else p[k]) for k in keys})
    layout = ong.LAST_LAYOUT["layout"]
    np.savez_compressed(os.path.join(args_cli.out_dir, "nav_layout.npz"),
                        maps=np.array([c["map"] for c in layout]), rc=np.array([c["rc"] for c in layout]),
                        origin=np.array([c["origin"] for c in layout]),
                        offset=np.array(ong.LAST_LAYOUT["offset"]),
                        **{f"free_{k}": c["free"] for k, c in enumerate(layout)},
                        **{f"boxes_{k}": c["boxes"] for k, c in enumerate(layout)})

    obs = env.get_observations()["policy"]
    written, next_print = 0, 0
    t0 = time.time()
    with open(runs_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        while simulation_app.is_running() and written < args_cli.n_runs:
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                obs = obs["policy"]
                memory.reset(dones)  # fresh LSTM state for envs that just reset
            if base.eval_rows:
                for row in base.eval_rows:
                    if written >= args_cli.n_runs:
                        break
                    writer.writerow({"run_id": written, **row})
                    written += 1
                base.eval_rows.clear()
                f.flush()
                if written >= next_print:
                    next_print += 200
                    print(f"[nav_eval] {written}/{args_cli.n_runs} runs, {time.time() - t0:.0f}s")

    print(f"[nav_eval] wrote {written} runs to {runs_csv}")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
