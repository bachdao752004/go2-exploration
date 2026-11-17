"""Step 4 — evaluate ARiADNE+ (greedy argmax) vs frontier baselines on fixed maps, no training.

Same belief graph, sensor and action space (one hop to a neighbour node) for every method.

    python eval_driver.py --ckpt model/ariadne_ros/checkpoint.pth            # 150 CogniPlan eval maps
    python eval_driver.py --n-maps 6 --workers 6 --out ../results/smoke   # quick check

Outputs (in --out): <name>.csv (one row per map x method), <name>_summary.csv,
<name>_curves.npz (coverage vs distance), <name>_coverage.png.
"""
import argparse
import csv
import os
import time
import zlib
from multiprocessing import Pool

import numpy as np
import torch

import agent as agent_module
from agent import Agent
from baselines import frontier_next_waypoint
from env import Env, list_map_files
from model import PolicyNet
from nav_outcome import NavOutcomeModel
from parameter import EVAL_MAP_DIRS, MAP_DIRS, NODE_INPUT_DIM, EMBEDDING_DIM, MAX_EPISODE_STEP

# The policy is size-agnostic (attention + masks); padding only matters for batched training.
# CogniPlan outdoor maps can exceed the training pad of 360 nodes, so lift it for evaluation.
agent_module.NODE_PADDING_SIZE = 1000

_POLICY = None


def _init_worker(ckpt):
    global _POLICY
    torch.set_num_threads(1)
    if ckpt is not None:
        _POLICY = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM)
        state = torch.load(ckpt, map_location='cpu', weights_only=False)
        _POLICY.load_state_dict(state['policy_model'])
        _POLICY.eval()


def coverage_at(curve, level):
    """Travel distance at which explored_rate first reaches `level` (nan if never)."""
    hit = np.nonzero(curve[:, 1] >= level)[0]
    return float(curve[hit[0], 0]) if len(hit) else float('nan')


def run_episode(job):
    map_file, method, max_steps, lam, nav_json = job
    t0 = time.time()
    seed = zlib.crc32(map_file[0].encode())
    torch.manual_seed(seed)
    # nav_json: None = teleport (upstream); 'default' = placeholder coefficients; else fitted json
    nav_model = False if nav_json is None else (
        NavOutcomeModel() if nav_json == 'default' else NavOutcomeModel.from_json(nav_json))
    env = Env(0, plot=False, map_file=map_file, nav_model=nav_model, seed=seed)
    robot = Agent(_POLICY, 'cpu', plot=False)
    robot.update_planning_state(env.belief_info, env.robot_location)

    curve = [(0.0, env.explored_rate)]
    max_nodes = len(robot.node_coords)
    done = robot.utility.sum() == 0
    done_step = 0 if done else -1
    history = [tuple(robot.location)]
    fallback_er = None  # drl_guard: explored rate when the fallback was triggered
    fallback_steps = 0
    for step in range(max_steps):
        if done:
            break
        if method in ('drl', 'drl_sample', 'drl_guard'):
            # 'drl' = argmax (can lock into a 2-cycle when the remaining frontiers are far away);
            # 'drl_sample' = sample from the policy, as during training, with a per-map fixed seed;
            # 'drl_guard' = argmax + loop guard like the ROS planner's AVOID_OSCILLATION/SAVE_MODE:
            #   on an A-B-A-B cycle, follow nearest-frontier hops until coverage increases again.
            observation = robot.get_observation(env.active_blocked_edges())
            next_location, _ = robot.select_next_waypoint(observation, greedy=(method != 'drl_sample'))
            if method == 'drl_guard':
                if fallback_er is not None and env.explored_rate > fallback_er + 1e-4:
                    fallback_er = None
                cycling = (len(history) >= 3 and tuple(next_location) == history[-2]
                           and history[-1] == history[-3])
                if cycling and fallback_er is None:
                    fallback_er = env.explored_rate
                if fallback_er is not None:
                    hop = frontier_next_waypoint(robot.node_manager, robot.location, 'nearest',
                                                 blocked=env.active_blocked_edges())
                    if hop is not None:
                        next_location = hop
                        fallback_steps += 1
        else:
            next_location = frontier_next_waypoint(robot.node_manager, robot.location, method, lam,
                                                   blocked=env.active_blocked_edges())
            if next_location is None:
                break
        env.step(next_location)
        robot.update_planning_state(env.belief_info, env.robot_location)
        history.append(tuple(robot.location))
        curve.append((env.travel_dist, env.explored_rate))
        max_nodes = max(max_nodes, len(robot.node_coords))
        if robot.utility.sum() == 0:
            done, done_step = True, step + 1

    curve = np.array(curve)
    row = {
        'map': os.path.relpath(map_file[0]),
        'map_type': os.path.basename(os.path.dirname(map_file[0])),
        'method': method,
        'done': int(done),
        f'done_{MAX_EPISODE_STEP}': int(done and done_step <= MAX_EPISODE_STEP),
        'steps': len(curve) - 1,
        'travel_dist': round(float(env.travel_dist), 2),
        'explored_rate': round(float(env.explored_rate), 4),
        'dist_at_90': coverage_at(curve, 0.90),
        'dist_at_99': coverage_at(curve, 0.99),
        'max_nodes': max_nodes,
        'fallback_steps': fallback_steps,
        'failed_calls': env.failed_calls,
        'travel_time': round(float(env.travel_time), 1),
        'wall_s': round(time.time() - t0, 1),
    }
    return row, curve


def summarize(rows, methods):
    out = []
    groups = sorted({r['map_type'] for r in rows}) + ['ALL']
    for g in groups:
        for m in methods:
            rs = [r for r in rows if r['method'] == m and (g == 'ALL' or r['map_type'] == g)]
            if not rs:
                continue
            col = lambda k: np.array([r[k] for r in rs], dtype=float)
            nanmean = lambda a: round(float(np.nanmean(a)), 1) if np.isfinite(a).any() else float('nan')
            out.append({
                'map_type': g, 'method': m, 'n': len(rs),
                'done_rate': round(col('done').mean(), 3),
                f'done_{MAX_EPISODE_STEP}_rate': round(col(f'done_{MAX_EPISODE_STEP}').mean(), 3),
                'explored_rate': round(col('explored_rate').mean(), 4),
                'travel_dist_mean': round(col('travel_dist').mean(), 1),
                'dist_at_90_mean': nanmean(col('dist_at_90')),
                'reached_90': int(np.isfinite(col('dist_at_90')).sum()),
                'dist_at_99_mean': nanmean(col('dist_at_99')),
                'reached_99': int(np.isfinite(col('dist_at_99')).sum()),
                'steps_mean': round(col('steps').mean(), 1),
                'fallback_steps_mean': round(col('fallback_steps').mean(), 1),
                'failed_calls_mean': round(col('failed_calls').mean(), 2),
                'travel_time_mean': round(col('travel_time').mean(), 1),
            })
    return out


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_coverage(path, rows, curves, methods):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    map_types = sorted({r['map_type'] for r in rows})
    # x range: 95th percentile of the distance at which episodes finish (stuck runs would stretch it)
    max_d = float(np.percentile([c[-1, 0] for c in curves], 95)) * 1.1
    grid = np.linspace(0, max_d, 400)
    fig, axes = plt.subplots(1, len(map_types), figsize=(5 * len(map_types), 4), squeeze=False)
    for ax, mt in zip(axes[0], map_types):
        for m in methods:
            ys = []
            for r, c in zip(rows, curves):
                if r['method'] == m and r['map_type'] == mt:
                    # hold the final coverage after the episode ends
                    ys.append(np.interp(grid, c[:, 0], c[:, 1], right=c[-1, 1]))
            if ys:
                ys = np.array(ys) * 100
                ax.plot(grid, ys.mean(0), lw=2, label=f'{m} (n={len(ys)})')
                ax.fill_between(grid, np.percentile(ys, 25, 0), np.percentile(ys, 75, 0), alpha=0.15)
        ax.set_title(mt)
        ax.set_xlabel('travel distance (m)')
        ax.set_ylabel('explored rate (%)')
        ax.grid(alpha=0.3)
        ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default='model/ariadne_ros/checkpoint.pth',
                   help="policy checkpoint; use 'none' to run only frontier baselines")
    p.add_argument('--maps', default='eval', choices=['eval', 'train'],
                   help='eval = parameter.EVAL_MAP_DIRS, train = parameter.MAP_DIRS')
    p.add_argument('--n-maps', type=int, default=0, help='0 = all; otherwise first n per map dir')
    p.add_argument('--methods', default='drl,drl_sample,drl_guard,nearest,utility')
    p.add_argument('--max-steps', type=int, default=2 * MAX_EPISODE_STEP)
    p.add_argument('--lam', type=float, default=0.5, help='utility baseline distance weight (1/m)')
    p.add_argument('--nav-outcome', default=None,
                   help="enable navigator outcome model: 'default' (placeholder) or path to fitted json")
    p.add_argument('--workers', type=int, default=max(1, os.cpu_count() - 1))
    p.add_argument('--out', default='../results')
    p.add_argument('--name', default='explorer_baseline')
    args = p.parse_args()

    methods = args.methods.split(',')
    ckpt = None if args.ckpt == 'none' else args.ckpt
    if ckpt is None:
        methods = [m for m in methods if not m.startswith('drl')]
    map_dirs = EVAL_MAP_DIRS if args.maps == 'eval' else MAP_DIRS
    map_files = []
    for d in map_dirs:
        files = list_map_files([d])
        map_files += files[:args.n_maps] if args.n_maps else files

    jobs = [(mf, m, args.max_steps, args.lam, args.nav_outcome) for mf in map_files for m in methods]
    print(f'{len(map_files)} maps x {len(methods)} methods = {len(jobs)} episodes, {args.workers} workers')
    os.makedirs(args.out, exist_ok=True)

    rows, curves = [], []
    t0 = time.time()
    with Pool(args.workers, initializer=_init_worker, initargs=(ckpt,)) as pool:
        for i, (row, curve) in enumerate(pool.imap(run_episode, jobs)):
            rows.append(row)
            curves.append(curve)
            print(f"[{i + 1}/{len(jobs)} {time.time() - t0:.0f}s] {row['map']} {row['method']}: "
                  f"ER={row['explored_rate']:.3f} dist={row['travel_dist']:.0f} steps={row['steps']} "
                  f"done={row['done']} nodes={row['max_nodes']}", flush=True)

    base = os.path.join(args.out, args.name)
    write_csv(base + '.csv', rows)
    summary = summarize(rows, methods)
    write_csv(base + '_summary.csv', summary)
    np.savez_compressed(base + '_curves.npz', **{f'{i}': c for i, c in enumerate(curves)})
    plot_coverage(base + '_coverage.png', rows, curves, methods)

    for s in summary:
        print(s)
    print('saved', base + '{.csv,_summary.csv,_curves.npz,_coverage.png}')


if __name__ == '__main__':
    main()
