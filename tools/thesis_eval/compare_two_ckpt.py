"""Overlay the trajectories of two CogniPlan checkpoints on the SAME map to show
which exploration policy is better. cogniplan_exp_go2 (K=4) vs cogniplan_exp_pred7
(K=7). Same env, same sensor & action space; only the trained policy differs."""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
REPO = "/media/bach/bach/nav_expl/CogniPlan_exploration"
os.chdir(REPO)
sys.path.insert(0, REPO)

import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from planner.env import Env
from planner.agent import Agent
from planner.model import PolicyNet
from planner.parameter import (generator_path, NODE_INPUT_DIM, EMBEDDING_DIM)
from mapinpaint.networks import Generator
from mapinpaint.evaluator import Evaluator

EPISODE = int(sys.argv[1]) if len(sys.argv) > 1 else 100
MAX_STEPS = 256
device = torch.device("cpu")
CKPTS = [("cogniplan_exp_go2", 4, "#12a58a", "CogniPlan (K=4)"),
         ("cogniplan_exp_pred7", 7, "#d0392b", "CogniPlan-pred7 (K=7)")]


def load(folder, ksample):
    policy = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM).to(device)
    policy.load_state_dict(torch.load(f"checkpoints/{folder}/checkpoint.pth",
                                      weights_only=True, map_location=device)["policy_model"])
    with open(f"{generator_path}/config.yaml") as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)
    gen_file = [x for x in os.listdir(generator_path) if x.startswith("gen") and x.endswith(".pt")][0]
    gen = Generator(cfg["netG"], False)
    gen.load_state_dict(torch.load(os.path.join(generator_path, gen_file), map_location=device))
    return policy, Evaluator(cfg, gen, False, ksample)


def run(policy, predictor):
    env = Env(EPISODE, plot=False)
    robot = Agent(policy, predictor, device, plot=False)
    robot.update_planning_state(env.belief_info, env.robot_location)
    traj = [env.robot_location.copy()]
    curve = [(0.0, env.explored_rate)]
    for _ in range(MAX_STEPS):
        obs = robot.get_observation()
        if not (robot.utility > 0).any():
            break
        nxt, _ = robot.select_next_waypoint(obs, greedy=True)
        env.step(nxt)
        robot.update_planning_state(env.belief_info, env.robot_location)
        traj.append(env.robot_location.copy())
        curve.append((env.travel_dist, env.explored_rate))
        if env.explored_rate > 0.9999 or not (robot.utility > 0).any():
            break
    return env, np.array(traj), np.array(curve)


results = []
for folder, k, color, label in CKPTS:
    pol, pred = load(folder, k)
    env, traj, curve = run(pol, pred)
    results.append((env, traj, curve, color, label))
    print(f"{label}: dist={curve[-1,0]:.1f}m  ER={curve[-1,1]:.3f}  steps={len(traj)-1}")

NAVY = "#12325b"
env0 = results[0][0]
m = env0.robot_belief
bg = np.full(m.shape, 0.78); bg[m == 255] = 1.0; bg[m == 1] = 0.0
ex, ey, cs = env0.belief_origin_x, env0.belief_origin_y, env0.cell_size

fig = plt.figure(figsize=(13, 6))
ax1 = fig.add_subplot(1, 2, 1)
ax1.imshow(bg, cmap="gray", origin="lower", vmin=0, vmax=1)
for env, traj, curve, color, label in results:
    tx = (traj[:, 0] - ex) / cs; ty = (traj[:, 1] - ey) / cs
    ax1.plot(tx, ty, "-", color=color, lw=2.2, zorder=3,
             label=f"{label}  ·  {curve[-1,0]:.0f} m")
    ax1.plot(tx[0], ty[0], "o", color=color, ms=9, mec="white", zorder=5)
    ax1.plot(tx[-1], ty[-1], "s", color=color, ms=8, mec="white", zorder=5)
ax1.axis("off")
ax1.set_title("Exploration trajectories (same map)", fontsize=14, weight="bold", color=NAVY)
ax1.legend(fontsize=10, loc="lower right", framealpha=0.9)

ax2 = fig.add_subplot(1, 2, 2)
for env, traj, curve, color, label in results:
    ax2.plot(curve[:, 0], curve[:, 1] * 100, "-", color=color, lw=2.6, label=label)
ax2.set_xlabel("Travel distance (m)", fontsize=12)
ax2.set_ylabel("Explored rate (%)", fontsize=12)
ax2.set_title("Coverage vs. travel distance", fontsize=14, weight="bold", color=NAVY)
ax2.grid(alpha=0.3); ax2.legend(fontsize=11, loc="lower right")
ax2.spines[["top", "right"]].set_visible(False)
fig.suptitle("Checkpoint comparison — same map, same sensor & action space",
             fontsize=15, weight="bold", color=NAVY, y=1.02)
fig.tight_layout()
out = f"/media/bach/bach/nav_expl/CogniPlan_humble/go2_path_viz/ckpt_compare_ep{EPISODE}.png"
fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
print("saved", out)
