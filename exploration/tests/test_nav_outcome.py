"""Step 5 gate tests (CPU, no GPU needed).

    cd exploration && python -m pytest tests -q

1. p = 1 everywhere -> identical trajectory, rewards and observations to the upstream teleport env.
2. p = 0 -> robot stays on its node, failed_calls counts, the blocked edge is masked in BOTH the
   policy and the critic observation at the same slots, worker asserts still pass.
3. apply_blocked_mask never masks every real neighbour.
"""
import functools
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)  # worker.py / maps use paths relative to the repo root
sys.path.insert(0, REPO)

import numpy as np
import pytest
import torch

import worker as worker_module
from env import Env
from model import PolicyNet
from nav_outcome import NavOutcomeModel, apply_blocked_mask, edge_key
from parameter import NODE_INPUT_DIM, EMBEDDING_DIM, EVAL_MAP_DIRS
from env import list_map_files

MAP_FILE = list_map_files([EVAL_MAP_DIRS[0]])[0]  # a CogniPlan room map (small, fast)
N_STEPS = 12


def forced(p, **kw):
    """Outcome model with constant p and time == distance / v_nom (no overhead, no turn cost)."""
    return NavOutcomeModel(dict(p_min=p, p_max=p, t0=0.0, w_nom=1e12, **kw))


def run_worker(nav_model, n_steps=N_STEPS, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM)  # random weights: we only test the env plumbing
    worker_module.MAX_EPISODE_STEP = n_steps
    worker_module.Env = functools.partial(Env, map_file=MAP_FILE, nav_model=nav_model)
    try:
        torch.manual_seed(seed)
        w = worker_module.Worker(0, policy, 0, save_image=False)
        w.run_episode()  # contains the policy/critic consistency asserts
    finally:
        worker_module.Env = Env
    return w


def test_eval_matches_teleport():
    base = run_worker(nav_model=False)
    navp1 = run_worker(nav_model=forced(1.0))
    assert navp1.env.failed_calls == 0
    assert np.isclose(base.env.travel_dist, navp1.env.travel_dist)
    r0 = torch.cat(base.episode_buffer[7]).flatten()
    r1 = torch.cat(navp1.episode_buffer[7]).flatten()
    assert torch.allclose(r0, r1, atol=1e-5), (r0, r1)
    a0 = torch.cat(base.episode_buffer[6]).flatten()
    a1 = torch.cat(navp1.episode_buffer[6]).flatten()
    assert torch.equal(a0, a1)
    for k in (0, 5, 15, 20):  # policy/critic node inputs and edge padding masks
        assert all(torch.equal(x, y) for x, y in zip(base.episode_buffer[k], navp1.episode_buffer[k])), k


def test_p0_blocks_and_masks():
    w = run_worker(nav_model=forced(0.0), n_steps=6)
    env = w.env
    assert env.failed_calls == len(w.episode_buffer[6]) == 6
    assert np.allclose(env.robot_location, [0.0, 0.0])  # never left the start node
    assert env.travel_dist > 0 and env.travel_time > 0
    # every recorded next-observation has the same padding mask for policy (14) and critic (26)
    for pol, cri in zip(w.episode_buffer[14], w.episode_buffer[26]):
        assert torch.equal(pol, cri)
    # after the first failure, at least one real neighbour slot is masked
    # buffers hold tensors with the leading batch dim stripped (list += tensor)
    first_mask = w.episode_buffer[5][0][0].int()
    next_mask = w.episode_buffer[14][0][0].int()
    assert next_mask.sum() == first_mask.sum() + 1
    # rewards include the fail penalty and no exploration gain
    rewards = torch.cat(w.episode_buffer[7]).flatten()
    assert (rewards < 0).all()


def test_blocked_edge_not_selected():
    """With p = 0 the policy keeps picking different neighbours: no edge is retried within TTL."""
    w = run_worker(nav_model=forced(0.0), n_steps=6)
    edges = []
    for nxt_idx, edge in zip(w.episode_buffer[6], w.episode_buffer[4]):
        edges.append(edge[nxt_idx.item(), 0].item())
    assert len(set(edges)) == len(edges), edges


def test_mask_never_blocks_everything():
    coords = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]])
    current_edge = np.array([0, 1, 2])
    mask = torch.zeros((1, 1, 3), dtype=torch.int16)
    mask[0, 0, 0] = 1  # current node itself
    one = apply_blocked_mask(mask.clone(), current_edge, coords, 0, {edge_key(coords[0], coords[1])})
    assert one.tolist() == [[[1, 1, 0]]]
    both = {edge_key(coords[0], coords[1]), edge_key(coords[0], coords[2])}
    allm = apply_blocked_mask(mask.clone(), current_edge, coords, 0, both)
    assert allm.tolist() == [[[1, 0, 0]]]  # fall back to unmasked rather than getting stuck


def test_outcome_model_monotone():
    m = NavOutcomeModel()
    assert m.p_reached(2, 1.0, 0) > m.p_reached(10, 1.0, 0)      # longer -> riskier
    assert m.p_reached(4, 1.0, 0) > m.p_reached(4, 0.2, 0)       # narrower -> riskier
    assert m.p_reached(4, 1.0, 0) > m.p_reached(4, 1.0, np.pi)   # sharp turn -> riskier
    assert m.travel_time(8, 0) > m.travel_time(4, 0)


def test_clamps_to_fitted_ranges():
    """Outside _meta.feature_ranges the model is evaluated at the range edge unless extrapolate=True."""
    coeffs = {'b0': 0.0, 'b_dist': 0.0, 'b_clear': 5.0, 'clear_cap': 1.5, 'b_turn': 0.0,
              '_meta': {'feature_ranges': {'d_path': [1.0, 10.0], 'min_clearance': [0.6, 8.0]}}}
    clamped = NavOutcomeModel(coeffs, extrapolate=False)
    raw = NavOutcomeModel(coeffs, extrapolate=True)
    assert clamped.p_reached(4.0, 0.2, 0.0) == pytest.approx(clamped.p_reached(4.0, 0.6, 0.0))
    assert raw.p_reached(4.0, 0.2, 0.0) < raw.p_reached(4.0, 0.6, 0.0)
    assert NavOutcomeModel().p_reached(4.0, 0.2, 0.0) < NavOutcomeModel().p_reached(4.0, 0.6, 0.0)  # no _meta


def test_fit_drops_wrong_sign_features():
    """A distance effect with the wrong sign (P(reached) rising with d) is dropped, not kept."""
    sys.path.insert(0, os.path.join(REPO, '..', 'navigation', 'scripts'))
    from fit_outcome_model import fit
    rng = np.random.default_rng(0)
    n = 4000
    d = rng.uniform(1, 10, n)
    clr = rng.uniform(0.6, 3.0, n)
    turn_deg = rng.uniform(0, 180, n)
    logit = -1.0 + 0.4 * d + 2.0 * np.minimum(clr, 1.5)  # wrong-sign distance effect
    reached = rng.uniform(size=n) < 1 / (1 + np.exp(-logit))
    data = {'d_path': d, 'min_clearance': clr, 'init_turn_deg': turn_deg, 'los': np.ones(n),
            'outcome': np.where(reached, 'reached', 'blocked'), 't_elapsed': 1 + d / 0.8}
    model, stats, _ = fit(data)
    assert model['b_dist'] == 0.0 and 'b_dist' in stats['dropped_wrong_sign']
    assert model['b_clear'] > 0 and model['b_turn'] <= 0
