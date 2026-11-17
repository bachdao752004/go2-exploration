"""P1 step 3a — indoor occupancy terrain built from CogniPlan maps (pure numpy/scipy; no Isaac).

Pipeline (all in metres, crop-local frame: origin = crop corner, x = column, y = row):
    load_cogniplan_map(png)            -> bool free grid (0.4 m cells)
    select_crops(free, ...)            -> crops of crop_cells x crop_cells with enough free space
    obstacle_boxes(free_crop)          -> merged axis-aligned wall boxes (cx, cy, sx, sy), + border walls
    sample_pairs(free_crop, ...)       -> (start, goal) pairs stratified by straight-line distance,
                                          each with A* path length, min clearance and turn features

The Isaac side (scripts/nav_eval.py) turns boxes into 1 m tall meshes and uses the pairs as
spawn/goal flat patches. Only maps_eval is used here (never maps_train -> no leak into step 6).

Feature definitions match large-scale-DRL-exploration/nav_outcome.py:
    d_path        A* path length on the inflated grid (m)
    min_clearance min distance-to-obstacle along the A* path (m)
    los           straight start-goal line is collision free on the inflated grid (= a 2D graph hop)
    max_turn_deg  largest heading change between consecutive path segments (after simplification)
    n_turns       number of path corners with heading change > 20 deg
"""
from __future__ import annotations

import heapq

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, label

CELL = 0.4  # m, CogniPlan map resolution
START_VALUE = 208


def load_cogniplan_map(path: str) -> np.ndarray:
    """Return bool grid, True = free. Same convention as the 2D env: >150 free, 50..80 free, 208 start."""
    img = np.asarray(Image.open(path).convert("L")).astype(int)
    return (img > 150) | ((img <= 80) & (img >= 50))


def clearance_grid(free: np.ndarray, cell: float = CELL) -> np.ndarray:
    """Distance (m) from each cell centre to the nearest non-free cell's edge (crop border = wall)."""
    padded = np.pad(free, 1, constant_values=False)
    return np.maximum(distance_transform_edt(padded)[1:-1, 1:-1] * cell - 0.5 * cell, 0.0)


def select_crops(free: np.ndarray, crop_cells: int = 62, stride: int = 31, min_free: float = 0.35,
                 max_free: float = 0.8, max_crops: int = 4,
                 rng: np.random.Generator | None = None) -> list[tuple[int, int]]:
    """Top-left (row, col) of random crops whose largest connected free region covers
    [min_free, max_free] of the crop (too open = unrepresentative, too closed = few pairs)."""
    rng = rng or np.random.default_rng(0)
    cands = []
    H, W = free.shape
    for r in range(0, H - crop_cells + 1, stride):
        for c in range(0, W - crop_cells + 1, stride):
            sub = free[r:r + crop_cells, c:c + crop_cells]
            lab, n = label(sub)
            if n == 0:
                continue
            biggest = np.bincount(lab.ravel())[1:].max() / sub.size
            if min_free <= biggest <= max_free:
                cands.append((biggest, r, c))
    rng.shuffle(cands)
    chosen = []
    for _, r, c in cands:  # avoid heavily overlapping crops from the same map
        if all(abs(r - r2) >= crop_cells // 2 or abs(c - c2) >= crop_cells // 2 for r2, c2 in chosen):
            chosen.append((r, c))
        if len(chosen) >= max_crops:
            break
    return chosen


def keep_largest_component(free: np.ndarray) -> np.ndarray:
    lab, n = label(free)
    if n == 0:
        return free
    biggest = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    return lab == biggest


def obstacle_boxes(free: np.ndarray, cell: float = CELL, border: bool = True) -> np.ndarray:
    """Merge non-free cells into axis-aligned rectangles. Returns (N, 4): cx, cy, sx, sy in metres.

    Greedy: horizontal runs per row, then extend each run downwards while the same run repeats.
    Unreachable free pockets should be filled before calling (see keep_largest_component).
    """
    occ = ~free
    H, W = occ.shape
    used = np.zeros_like(occ)
    boxes = []
    for r in range(H):
        c = 0
        while c < W:
            if not occ[r, c] or used[r, c]:
                c += 1
                continue
            c1 = c
            while c1 < W and occ[r, c1] and not used[r, c1]:
                c1 += 1
            r1 = r + 1
            while r1 < H and occ[r1, c:c1].all() and not used[r1, c:c1].any():
                r1 += 1
            used[r:r1, c:c1] = True
            boxes.append(((c + c1) * 0.5 * cell, (r + r1) * 0.5 * cell, (c1 - c) * cell, (r1 - r) * cell))
            c = c1
    if border:  # enclose the crop so the robot cannot walk off it
        L, Wd, t = W * cell, H * cell, cell
        boxes += [(L / 2, -t / 2, L + 2 * t, t), (L / 2, Wd + t / 2, L + 2 * t, t),
                  (-t / 2, Wd / 2, t, Wd), (L + t / 2, Wd / 2, t, Wd)]
    return np.array(boxes, dtype=np.float32).reshape(-1, 4)


_NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def astar(passable: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]] | None:
    """8-connected A* on a bool grid (row, col). No corner cutting. Returns cell path or None."""
    H, W = passable.shape
    if not (passable[start] and passable[goal]):
        return None
    g = {start: 0.0}
    prev = {start: None}
    h = lambda p: np.hypot(p[0] - goal[0], p[1] - goal[1])
    q = [(h(start), 0.0, start)]
    while q:
        _, gc, u = heapq.heappop(q)
        if u == goal:
            path = [u]
            while prev[path[-1]] is not None:
                path.append(prev[path[-1]])
            return path[::-1]
        if gc > g[u]:
            continue
        for dr, dc in _NB8:
            v = (u[0] + dr, u[1] + dc)
            if not (0 <= v[0] < H and 0 <= v[1] < W) or not passable[v]:
                continue
            if dr and dc and not (passable[u[0] + dr, u[1]] and passable[u[0], u[1] + dc]):
                continue
            nv = gc + (1.4142135623730951 if dr and dc else 1.0)
            if nv < g.get(v, np.inf):
                g[v] = nv
                prev[v] = u
                heapq.heappush(q, (nv + h(v), nv, v))
    return None


def _line_free(passable, a, b):
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 2 + 1
    rr = np.round(np.linspace(a[0], b[0], n)).astype(int)
    cc = np.round(np.linspace(a[1], b[1], n)).astype(int)
    return passable[rr, cc].all()


def simplify_path(passable, path):
    """Greedy line-of-sight shortcutting -> corner points (like a taut string)."""
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not _line_free(passable, path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return out


def path_features(passable, clearance, path, cell: float = CELL) -> dict:
    corners = np.array(simplify_path(passable, path), dtype=float)
    seg = np.diff(corners, axis=0)
    d_path = float(np.hypot(seg[:, 0], seg[:, 1]).sum() * cell)
    heads = np.arctan2(seg[:, 0], seg[:, 1])  # rows = y, cols = x
    turns = np.abs(np.angle(np.exp(1j * np.diff(heads)))) if len(heads) > 1 else np.zeros(0)
    cells = np.array(path)
    return {
        "d_path": d_path,
        "min_clearance": float(clearance[cells[:, 0], cells[:, 1]].min()),
        "max_turn_deg": float(np.degrees(turns.max())) if len(turns) else 0.0,
        "n_turns": int((turns > np.radians(20)).sum()),
        "first_heading": float(heads[0]) if len(heads) else 0.0,  # world yaw of the first segment
    }


def sample_pairs(free: np.ndarray, n_per_bin: int = 20, bins=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
                 robot_radius: float = 0.35, min_spawn_clearance: float = 0.5, cell: float = CELL,
                 max_tries: int = 20000, rng: np.random.Generator | None = None) -> list[dict]:
    """Stratified (start, goal) pairs: n_per_bin per [bins[i], bins[i+1]) metre straight-line band.

    Start/goal need >= min_spawn_clearance; the A* runs on the grid inflated by robot_radius.
    Positions are cell centres in crop-local metres (x = col, y = row).
    """
    rng = rng or np.random.default_rng(0)
    clearance = clearance_grid(free, cell)
    passable = clearance >= robot_radius
    spawn = np.argwhere(clearance >= min_spawn_clearance)
    if len(spawn) < 2:
        return []
    pairs = []
    counts = np.zeros(len(bins) - 1, dtype=int)
    for _ in range(max_tries):
        if (counts >= n_per_bin).all():
            break
        s, g = spawn[rng.integers(len(spawn), size=2)]
        d = np.hypot(*(s - g)) * cell
        b = np.searchsorted(bins, d, side="right") - 1
        if b < 0 or b >= len(counts) or counts[b] >= n_per_bin:
            continue
        path = astar(passable, tuple(s), tuple(g))
        if path is None:
            continue
        f = path_features(passable, clearance, path, cell)
        if f["d_path"] > 3.0 * d + 2.0:  # skip extreme detours (not representative of one graph hop)
            continue
        counts[b] += 1
        pairs.append({
            "start": ((s[1] + 0.5) * cell, (s[0] + 0.5) * cell),
            "goal": ((g[1] + 0.5) * cell, (g[0] + 0.5) * cell),
            "d_euclid": float(d), "los": bool(_line_free(passable, tuple(s), tuple(g))), **f,
        })
    return pairs


def build_layout(map_paths: list[str], crop_cells: int = 62, crops_per_map: int = 1, max_crops: int = 48,
                 n_per_bin: int = 20, seed: int = 0) -> list[dict]:
    """List of crops: {map, rc, free, boxes (N,4), pairs [...]}, at most max_crops."""
    rng = np.random.default_rng(seed)
    layout = []
    for path in map_paths:
        free = load_cogniplan_map(path)
        for r, c in select_crops(free, crop_cells, max_crops=crops_per_map, rng=rng):
            sub = keep_largest_component(free[r:r + crop_cells, c:c + crop_cells])
            pairs = sample_pairs(sub, n_per_bin=n_per_bin, rng=rng)
            if not pairs:
                continue
            layout.append({"map": path, "rc": (r, c), "free": sub, "boxes": obstacle_boxes(sub), "pairs": pairs})
            if len(layout) >= max_crops:
                return layout
    return layout
