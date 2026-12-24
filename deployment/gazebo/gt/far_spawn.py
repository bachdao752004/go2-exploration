#!/usr/bin/env python3
"""Spawn at the far end of a bounded region, so exploration sweeps it from one end (same rule everywhere).

    far_spawn.py <gt_region.npz> <pointcloud.ply> [world]

spawn = the region cell farthest from the region's centre along walkable paths (geodesic distance over the
GT region's 8-connected free cells), among cells with >= 1 m clearance (the Go2 is ~0.7 x 0.3 m) whose
ground is within 0.15 m of the region's median (not a ledge or step); z = ground + 0.55 m, as make_region.py.
The centre is the region cell nearest the centroid of its free cells. Prints "x y z  geodesic_m".
world: cells under its box models (bound walls) are not free. The GT grids from make_region.py already leave
them out; the older indoor_bounded GT (go2_path_viz) does not, and a spawn there put the Go2 inside a wall.
A spawn in the middle of a corridor region makes the explorer cover two directions and walk back over
explored ground in between (tunnel_bounded / indoor_bounded2 on 2026-12-17); the far end avoids that.
"""
import re
import sys

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def cloud_ground(ply, ox, oy, res, shape):
    """Per-cell minimum z of the CMU preview point cloud (as make_region.py)."""
    H, W = shape
    with open(ply, "rb") as f:
        h = b""
        while not h.endswith(b"end_header\n"):
            h += f.readline()
        n = int([l for l in h.decode().splitlines() if l.startswith("element vertex")][0].split()[-1])
        pts = np.fromfile(f, dtype="<f4", count=n * 3).reshape(-1, 3)
    ci = np.clip(((pts[:, 1] - oy) / res).astype(int), 0, H - 1)
    cj = np.clip(((pts[:, 0] - ox) / res).astype(int), 0, W - 1)
    flat = ci.astype(np.int64) * W + cj
    order = np.argsort(flat, kind="stable")
    ids, starts = np.unique(flat[order], return_index=True)
    ground = np.zeros(H * W, dtype=np.float32)
    ground[ids] = np.minimum.reduceat(pts[order, 2], starts)
    return ground.reshape(H, W)


def under_boxes(world, ox, oy, res, shape):
    """Cells (centres) inside the footprint of the world's static box models (bound walls)."""
    H, W = shape
    xs = ox + (np.arange(W) + 0.5) * res
    ys = oy + (np.arange(H) + 0.5) * res
    under = np.zeros(shape, dtype=bool)
    txt = open(world).read()
    for body in re.findall(r'<model name=["\']bound_wall[^"\']*["\']>(.*?)</model>', txt, re.S):
        pose = re.search(r"<pose>([^<]+)</pose>", body)
        size = re.search(r"<box>\s*<size>([^<]+)</size>", body)
        if not (pose and size):
            continue
        cx, cy = map(float, pose.group(1).split()[:2])
        sx, sy = map(float, size.group(1).split()[:2])
        under |= (np.abs(xs - cx) <= sx / 2)[None, :] & (np.abs(ys - cy) <= sy / 2)[:, None]
    return under


def geodesic_from(free, src):
    """Geodesic distance (cells) from src over the 8-connected free cells; inf elsewhere."""
    H, W = free.shape
    idx = -np.ones(free.shape, dtype=np.int64)
    cells = np.argwhere(free)
    idx[free] = np.arange(len(cells))
    rows, cols, w = [], [], []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):   # each undirected neighbour pair once
        ia = idx[0:H - di, max(0, -dj):W - max(0, dj)]          # cell (i, j)
        ib = idx[di:H, max(0, dj):W + min(0, dj)]               # its neighbour (i + di, j + dj)
        m = (ia >= 0) & (ib >= 0)
        rows.append(ia[m]); cols.append(ib[m]); w.append(np.full(m.sum(), np.hypot(di, dj)))
    n = len(cells)
    g = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    d = dijkstra(g, directed=False, indices=idx[src])
    out = np.full(free.shape, np.inf)
    out[free] = d
    return out


def main():
    gt_path, ply = sys.argv[1:3]
    d = np.load(gt_path)
    free = d["free"].astype(bool)
    ox, oy, res = float(d["origin_x"]), float(d["origin_y"]), float(d["res"])
    if len(sys.argv) > 3:
        walls = under_boxes(sys.argv[3], ox, oy, res, free.shape)
        free &= ~walls
        lab, _ = ndimage.label(free, structure=np.ones((3, 3)))      # keep the main component
        free = lab == np.bincount(lab.ravel())[1:].argmax() + 1
    ground = cloud_ground(ply, ox, oy, res, free.shape)
    cells = np.argwhere(free)
    centre = tuple(cells[np.hypot(*(cells - cells.mean(0)).T).argmin()])
    geo = geodesic_from(free, centre)
    clear = ndimage.distance_transform_edt(free) * res
    ok = free & (clear >= 1.0) & (np.abs(ground - np.median(ground[free])) <= 0.15) & np.isfinite(geo)
    if not ok.any():
        ok = free & (clear >= min(1.0, clear.max())) & np.isfinite(geo)
    i, j = np.unravel_index(np.where(ok, geo, -1).argmax(), free.shape)
    x, y = ox + (j + 0.5) * res, oy + (i + 0.5) * res
    print(f"{x:.2f} {y:.2f} {float(ground[i, j]) + 0.55:.2f}  {geo[i, j] * res:.1f}")


if __name__ == "__main__":
    main()
