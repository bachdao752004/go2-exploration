"""Step 5 — navigator outcome model for the 2D exploration env.

The 2D env normally teleports the robot to the chosen node (navigation always succeeds). With
parameter.NAV_OUTCOME_MODEL = True, each hop is instead executed by a model of the real local
navigator (REASAN nav_1 on Go2):

    p_reached = sigmoid(b0 + b_dist*d + b_clear*min(clearance, clear_cap) + b_turn*|turn|)
    time      = t0 + d / v_nom + |turn| / w_nom

Features of a hop (current node -> next node), see segment_features():
    d          straight-line length (m)
    clearance  min distance-to-obstacle along the segment on the ground-truth map (m)
    turn       angle between this hop's heading and the previous hop's heading (rad, 0 at start)

DEFAULT_COEFFS are PLACEHOLDERS (plausible guesses), to be replaced by the fit from Isaac Lab
navigator runs (step 3: scripts/nav_eval.py -> fit_outcome_model.py -> outcome_model.json).
"""
import json

import numpy as np
from scipy.ndimage import distance_transform_edt

DEFAULT_COEFFS = {
    'b0': 4.0,          # logit at d=0, clearance=0, turn=0
    'b_dist': -0.15,    # per meter of hop length
    'b_clear': 1.0,     # per meter of clearance (capped at clear_cap)
    'clear_cap': 1.5,   # m, clearance beyond this does not help
    'b_turn': -0.5,     # per radian of heading change
    't0': 0.5,          # s, fixed overhead per hop
    'v_nom': 0.6,       # m/s, nominal forward speed of the navigator
    'w_nom': 1.0,       # rad/s, nominal turn rate
    'p_min': 0.0,       # clamp range for p (tests use p_min = p_max to force an outcome)
    'p_max': 1.0,
}


class NavOutcomeModel:
    def __init__(self, coeffs=None, extrapolate=None):
        """extrapolate: False -> clamp d and clearance to the ranges the model was fitted on
        (coeffs['_meta']['feature_ranges'], written by fit_outcome_model.py) before predicting;
        True -> use the logistic formula as is outside those ranges. None -> parameter.NAV_OUTCOME_EXTRAPOLATE.
        Clamping matters: the step-3 runs have min_clearance >= 0.6 m, while ~24% of 2D graph hops have
        less, and extrapolating the fit there produced most of the simulated navigation failures."""
        if extrapolate is None:
            from parameter import NAV_OUTCOME_EXTRAPOLATE
            extrapolate = NAV_OUTCOME_EXTRAPOLATE
        self.extrapolate = extrapolate
        self.ranges = ((coeffs or {}).get('_meta') or {}).get('feature_ranges') or {}
        self.c = dict(DEFAULT_COEFFS)
        if coeffs:
            coeffs = {k: v for k, v in coeffs.items() if not k.startswith('_')}  # '_meta' etc. = info only
            unknown = set(coeffs) - set(self.c)
            assert not unknown, f'unknown outcome-model keys: {unknown}'
            self.c.update(coeffs)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            return cls(json.load(f))

    def p_reached(self, d, clearance, turn):
        c = self.c
        if not self.extrapolate:
            if 'd_path' in self.ranges:
                d = float(np.clip(d, *self.ranges['d_path']))
            if 'min_clearance' in self.ranges:
                clearance = float(np.clip(clearance, *self.ranges['min_clearance']))
        logit = (c['b0'] + c['b_dist'] * d + c['b_clear'] * min(clearance, c['clear_cap'])
                 + c['b_turn'] * abs(turn))
        p = 1.0 / (1.0 + np.exp(-logit))
        return float(np.clip(p, c['p_min'], c['p_max']))

    def travel_time(self, d, turn):
        c = self.c
        return c['t0'] + d / c['v_nom'] + abs(turn) / c['w_nom']

    @property
    def v_nom(self):
        return self.c['v_nom']


def clearance_map(ground_truth, free_value, cell_size):
    """Distance (m) from every cell centre to the nearest non-free cell's edge (same as occupancy_terrain)."""
    return np.maximum(distance_transform_edt(ground_truth == free_value) * cell_size - 0.5 * cell_size, 0.0)


def segment_features(start, end, prev_heading, clearance, origin_x, origin_y, cell_size):
    """Return (d, min_clearance, turn, heading) for the hop start -> end (world coords, m)."""
    delta = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
    d = float(np.hypot(*delta))
    heading = float(np.arctan2(delta[1], delta[0]))
    if prev_heading is None:
        turn = 0.0
    else:
        turn = float(np.angle(np.exp(1j * (heading - prev_heading))))  # wrap to [-pi, pi]

    n = max(2, int(np.ceil(d / (0.5 * cell_size))) + 1)
    xs = np.linspace(start[0], end[0], n)
    ys = np.linspace(start[1], end[1], n)
    cx = np.clip(np.round((xs - origin_x) / cell_size).astype(int), 0, clearance.shape[1] - 1)
    cy = np.clip(np.round((ys - origin_y) / cell_size).astype(int), 0, clearance.shape[0] - 1)
    min_clear = float(clearance[cy, cx].min())
    return d, min_clear, turn, heading


def edge_key(a, b):
    """Undirected edge key between two node coordinates."""
    return frozenset(((float(a[0]), float(a[1])), (float(b[0]), float(b[1]))))


def apply_blocked_mask(edge_padding_mask, current_edge, node_coords, current_index, blocked):
    """Mask (set to 1) pointer slots whose edge current->neighbour is blocked.

    edge_padding_mask: torch int tensor (1, 1, k) BEFORE padding to K_SIZE; current_edge: np array
    (k,) of node indices; blocked: set of edge_key(). If every real neighbour (all except the
    current node itself) would be masked, nothing is masked so the robot cannot get stuck.
    Policy and critic observations must call this with the same arguments' semantics so they
    mask identical slots (their current_edge orderings match, asserted in worker.save_observation).
    """
    if not blocked:
        return edge_padding_mask
    cur = node_coords[current_index]
    hit = [j for j, idx in enumerate(current_edge)
           if idx != current_index and edge_key(cur, node_coords[idx]) in blocked]
    n_real = sum(1 for idx in current_edge if idx != current_index)
    if hit and len(hit) < n_real:
        for j in hit:
            edge_padding_mask[0, 0, j] = 1
    return edge_padding_mask
