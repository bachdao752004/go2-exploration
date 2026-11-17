"""Same checkpoint, two behaviours on the SAME map: greedy (smooth, direct) vs
stochastic sampling (sharper turns + longer hops -> zig-zag). Overlaid to show
the efficient direction."""
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from planner.env import Env
from planner.agent import Agent
from planner.model import PolicyNet
from planner.parameter import (model_path, generator_path, N_GEN_SAMPLE, NODE_INPUT_DIM, EMBEDDING_DIM)
from mapinpaint.networks import Generator
from mapinpaint.evaluator import Evaluator

EPISODE = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 3
MAX_STEPS = 300
device = torch.device("cpu")

policy = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM).to(device)
ckpt = "/media/bach/bach/nav_expl/CogniPlan_exploration/checkpoints/cogniplan_exp_go2/checkpoint.pth"

policy.load_state_dict(
    torch.load(
        ckpt,
        weights_only=True,
        map_location=device,
    )["policy_model"]
)
with open(f"{generator_path}/config.yaml") as f:
    cfg = yaml.load(f, Loader=yaml.SafeLoader)
gen_file = [x for x in os.listdir(generator_path) if x.startswith("gen") and x.endswith(".pt")][0]
gen = Generator(cfg["netG"], False)
gen.load_state_dict(torch.load(os.path.join(generator_path, gen_file), map_location=device))
predictor = Evaluator(cfg, gen, False, N_GEN_SAMPLE)


def run(greedy):
    if not greedy:
        torch.manual_seed(SEED)
    env = Env(EPISODE, plot=False)
    robot = Agent(policy, predictor, device, plot=False)
    robot.update_planning_state(env.belief_info, env.robot_location)
    traj = [env.robot_location.copy()]
    curve = [(0.0, env.explored_rate)]
    for _ in range(MAX_STEPS):
        obs = robot.get_observation()
        if not (robot.utility > 0).any():
            break
        nxt, _ = robot.select_next_waypoint(obs, greedy=greedy)
        env.step(nxt)
        robot.update_planning_state(env.belief_info, env.robot_location)
        traj.append(env.robot_location.copy())
        curve.append((env.travel_dist, env.explored_rate))
        if env.explored_rate > 0.9999 or not (robot.utility > 0).any():
            break
    return env, np.array(traj), np.array(curve)


env_g, traj_g, curve_g = run(True)
print(f"greedy   : dist={curve_g[-1,0]:.1f}m  ER={curve_g[-1,1]:.3f}  steps={len(traj_g)-1}")
env_z, traj_z, curve_z = run(False)
print(f"zig-zag  : dist={curve_z[-1,0]:.1f}m  ER={curve_z[-1,1]:.3f}  steps={len(traj_z)-1}")

NAVY, TEAL, RED = "#12325b", "#12a58a", "#d0392b"
m = env_g.robot_belief
bg = np.full(m.shape, 0.80); bg[m == 255] = 1.0; bg[m == 1] = 0.0
ex, ey, cs = env_g.belief_origin_x, env_g.belief_origin_y, env_g.cell_size


def cells(t):
    return (t[:, 0] - ex) / cs, (t[:, 1] - ey) / cs


fig = plt.figure(figsize=(13, 6))
ax1 = fig.add_subplot(1, 2, 1)
ax1.imshow(bg, cmap="gray", origin="lower", vmin=0, vmax=1)
zx, zy = cells(traj_z); gx, gy = cells(traj_g)
ax1.plot(zx, zy, "-", color=RED, lw=2.0, zorder=3, label=f"No quadruped-aware  ·  {curve_z[-1,0]:.0f} m")
ax1.plot(gx, gy, "-", color=TEAL, lw=2.4, zorder=4, label=f"Quadruped aware ·  {curve_g[-1,0]:.0f} m")
for tx, ty, c in [(gx, gy, TEAL), (zx, zy, RED)]:
    ax1.plot(tx[0], ty[0], "o", color=c, ms=9, mec="white", zorder=5)
    ax1.plot(tx[-1], ty[-1], "s", color=c, ms=8, mec="white", zorder=5)
ax1.axis("off")
ax1.set_title(
    "Exploration trajectories (same map)",
    fontsize=13,
    weight="bold",
    color=NAVY,
)
ax1.legend(fontsize=10, loc="lower right", framealpha=0.92)

ax2 = fig.add_subplot(1, 2, 2)
ax2.plot(curve_z[:, 0], curve_z[:, 1] * 100, "-", color=RED, lw=2.6, label="No quadruped-aware")
ax2.plot(curve_g[:, 0], curve_g[:, 1] * 100, "-", color=TEAL, lw=2.6, label="Quadruped aware")
ax2.set_xlabel("Travel distance (m)", fontsize=12)
ax2.set_ylabel("Explored rate (%)", fontsize=12)
ax2.set_title("Coverage vs. travel distance", fontsize=13.5, weight="bold", color=NAVY)
ax2.grid(alpha=0.3); ax2.legend(fontsize=11, loc="lower right")
ax2.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = f"/media/bach/bach/nav_expl/CogniPlan_humble/go2_path_viz/zigzag_vs_drl_ep{EPISODE}.png"
fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
print("saved", out)

from matplotlib.animation import FuncAnimation, PillowWriter

fig = plt.figure(figsize=(13,6))

# ---------- Left ----------
ax1 = fig.add_subplot(1,2,1)
ax1.imshow(bg, cmap="gray", origin="lower", vmin=0, vmax=1)
ax1.axis("off")
ax1.set_title("Exploration trajectories")

line_red, = ax1.plot([], [], color=RED, lw=2,
                     label="No quadruped-aware")
line_green, = ax1.plot([], [], color=TEAL, lw=2.4,
                       label="Quadruped-aware")

dot_red, = ax1.plot([], [], "o", color=RED, ms=8)
dot_green, = ax1.plot([], [], "o", color=TEAL, ms=8)

ax1.legend(loc="lower right")

# ---------- Right ----------
ax2 = fig.add_subplot(1,2,2)

curve_red, = ax2.plot([], [], color=RED, lw=2.4,
                      label="No quadruped-aware")

curve_green, = ax2.plot([], [], color=TEAL, lw=2.4,
                        label="Quadruped-aware")

ax2.set_xlim(0, max(curve_z[-1,0], curve_g[-1,0])*1.02)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

ax2.set_title(
    "Coverage vs. travel distance",
    fontsize=13,
    weight="bold",
    color=NAVY,
)

ax2.set_xlabel("Travel distance (m)")
ax2.set_ylabel("Explored rate (%)")
ax2.grid(alpha=0.3)
ax2.legend(loc="lower right")

N = max(len(zx), len(gx))

def update(i):

    ir = min(i, len(zx)-1)
    ig = min(i, len(gx)-1)

    line_red.set_data(zx[:ir+1], zy[:ir+1])
    line_green.set_data(gx[:ig+1], gy[:ig+1])

    dot_red.set_data([zx[ir]], [zy[ir]])
    dot_green.set_data([gx[ig]], [gy[ig]])

    curve_red.set_data(curve_z[:ir+1,0], curve_z[:ir+1,1]*100)
    curve_green.set_data(curve_g[:ig+1,0], curve_g[:ig+1,1]*100)

    return (
        line_red,
        line_green,
        dot_red,
        dot_green,
        curve_red,
        curve_green,
    )

ani = FuncAnimation(
    fig,
    update,
    frames=N+20,
    interval=120,
    blit=True,
)

gif_path = f"/media/bach/bach/nav_expl/CogniPlan_humble/go2_path_viz/trajectory_ep{EPISODE}.gif"

ani.save(
    gif_path,
    writer=PillowWriter(fps=8)
)

print("saved", gif_path)
