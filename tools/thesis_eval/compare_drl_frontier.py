"""Run CogniPlan DRL vs a nearest-frontier baseline on the SAME map and compare
their real trajectories + coverage-vs-distance. Both use the identical belief
graph / sensor model / action space (one hop to a neighbour node); only the
waypoint choice differs (policy vs greedy nearest frontier)."""
import os
import sys
import heapq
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
from planner.parameter import (model_path, generator_path, N_GEN_SAMPLE,
                               NODE_INPUT_DIM, EMBEDDING_DIM, MAX_EPISODE_STEP)
from mapinpaint.networks import Generator
from mapinpaint.evaluator import Evaluator

EPISODE = int(sys.argv[1]) if len(sys.argv) > 1 else 0   # map index
MAX_STEPS = 256
device = torch.device("cpu")

# ---- load DRL policy + inpainting predictor ----
policy = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM).to(device)
policy.load_state_dict(torch.load(f"{model_path}/checkpoint.pth", weights_only=True, map_location=device)["policy_model"])
with open(f"{generator_path}/config.yaml") as f:
    cfg = yaml.load(f, Loader=yaml.SafeLoader)
gen_file = [x for x in os.listdir(generator_path) if x.startswith("gen") and x.endswith(".pt")][0]
gen = Generator(cfg["netG"], False)
gen.load_state_dict(torch.load(os.path.join(generator_path, gen_file), map_location=device))
predictor = Evaluator(cfg, gen, False, N_GEN_SAMPLE)


def has_frontier(node_manager):
    return any(nd.data.utility > 0 for nd in node_manager.nodes_dict.__iter__())


def dijkstra_nearest_frontier(node_manager, start):
    """Nearest-frontier greedy: shortest path over the belief graph to the
    closest node with utility>0; return the first hop (a neighbour of start)."""
    dist, prev, q = {}, {}, []
    nodes = {}
    for nd in node_manager.nodes_dict.__iter__():
        c = nd.data.coords
        key = (c[0], c[1])
        nodes[key] = nd.data
        dist[key] = 1e9
        prev[key] = None
    s = (start[0], start[1])
    if s not in dist:
        return None
    dist[s] = 0.0
    heapq.heappush(q, (0.0, s))
    targets = [k for k, nd in nodes.items() if nd.utility > 0 and k != s]
    while q:
        d, u = heapq.heappop(q)
        if d > dist[u]:
            continue
        for nb in nodes[u].neighbor_set:
            v = (nb[0], nb[1])
            if v not in dist:
                continue
            w = np.hypot(v[0] - u[0], v[1] - u[1])
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                prev[v] = u
                heapq.heappush(q, (dist[v], v))
    reachable = [(dist[t], t) for t in targets if dist[t] < 1e9]
    if not reachable:
        return None
    _, goal = min(reachable)
    # walk back to the first hop from start
    node = goal
    while prev[node] is not None and prev[node] != s:
        node = prev[node]
    return np.array(node)


def run(method):
    env = Env(EPISODE, plot=False)
    robot = Agent(policy, predictor, device, plot=False)
    robot.update_planning_state(env.belief_info, env.robot_location)
    traj = [env.robot_location.copy()]
    curve = [(0.0, env.explored_rate)]
    for i in range(MAX_STEPS):
        if method == "drl":
            obs = robot.get_observation()
            if not (robot.utility > 0).any():
                break
            next_loc, _ = robot.select_next_waypoint(obs, greedy=True)
        else:  # frontier
            if not has_frontier(robot.node_manager):
                break
            next_loc = dijkstra_nearest_frontier(robot.node_manager, robot.location)
            if next_loc is None:
                break
        env.step(next_loc)
        robot.update_planning_state(env.belief_info, env.robot_location)
        traj.append(env.robot_location.copy())
        curve.append((env.travel_dist, env.explored_rate))
        done = env.explored_rate > 0.9999
        done = done or (not (robot.utility > 0).any() if method == "drl" else not has_frontier(robot.node_manager))
        if done:
            break
    return env, np.array(traj), np.array(curve)


print(f"map episode {EPISODE}")
env_d, traj_d, curve_d = run("drl")
print(f"  DRL:      dist={curve_d[-1,0]:.1f}m  ER={curve_d[-1,1]:.3f}  steps={len(traj_d)-1}")
env_f, traj_f, curve_f = run("frontier")
print(f"  Frontier: dist={curve_f[-1,0]:.1f}m  ER={curve_f[-1,1]:.3f}  steps={len(traj_f)-1}")

NAVY, RED, TEAL = "#12325b", "#d0392b", "#12a58a"


def draw_traj(ax, env, traj, color, title):
    m = env.robot_belief
    img = np.full(m.shape, 0.75); img[m == 255] = 1.0; img[m == 1] = 0.0
    ax.imshow(img, cmap="gray", origin="lower", vmin=0, vmax=1)
    ex = env.belief_origin_x; ey = env.belief_origin_y; cs = env.cell_size
    tx = (traj[:, 0] - ex) / cs; ty = (traj[:, 1] - ey) / cs
    ax.plot(tx, ty, "-", color=color, lw=2.0, zorder=3)
    ax.plot(tx[0], ty[0], "o", color=color, ms=10, zorder=5)
    ax.plot(tx[0], ty[0], "o", color="white", ms=4, zorder=6)
    ax.plot(tx[-1], ty[-1], "s", color=color, ms=8, zorder=5)
    ax.axis("off")
    ax.set_title(title, fontsize=14, weight="bold", color=NAVY)


fig = plt.figure(figsize=(15, 6))
ax1 = fig.add_subplot(1, 3, 1)
ax2 = fig.add_subplot(1, 3, 2)
ax3 = fig.add_subplot(1, 3, 3)
draw_traj(ax1, env_f, traj_f, RED,
          f"Frontier-based\ndist {curve_f[-1,0]:.0f} m · {len(traj_f)-1} steps")
draw_traj(ax2, env_d, traj_d, TEAL,
          f"Deep RL\ndist {curve_d[-1,0]:.0f} m · {len(traj_d)-1} steps")
ax3.plot(curve_f[:, 0], curve_f[:, 1] * 100, "-", color=RED, lw=2.4, label="Frontier-based")
ax3.plot(curve_d[:, 0], curve_d[:, 1] * 100, "-", color=TEAL, lw=2.4, label="Deep RL")
ax3.set_xlabel("Travel distance (m)", fontsize=12)
ax3.set_ylabel("Explored rate (%)", fontsize=12)
ax3.set_title("Coverage vs. travel distance", fontsize=14, weight="bold", color=NAVY)
ax3.grid(alpha=0.3); ax3.legend(fontsize=11, loc="lower right")
ax3.spines[["top", "right"]].set_visible(False)
fig.suptitle("Exploration trajectory comparison — same map, same sensor & action space",
             fontsize=15, weight="bold", color=NAVY, y=1.02)
fig.tight_layout()
out = f"/media/bach/bach/nav_expl/CogniPlan_humble/go2_path_viz/drl_vs_frontier_ep{EPISODE}.png"
fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
print("saved", out)

# dump arrays + belief maps so the GIF can be built without re-simulating
np.savez_compressed(
    f"/media/bach/bach/nav_expl/CogniPlan_humble/go2_path_viz/cmp_ep{EPISODE}.npz",
    traj_d=traj_d, curve_d=curve_d, belief_d=env_d.robot_belief,
    traj_f=traj_f, curve_f=curve_f, belief_f=env_f.robot_belief,
    ox=env_d.belief_origin_x, oy=env_d.belief_origin_y, cs=env_d.cell_size)
print("saved cmp_ep{}.npz".format(EPISODE))
