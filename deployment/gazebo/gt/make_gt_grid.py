#!/usr/bin/env python3
"""Build a 2D ground-truth free-space grid from a CMU world's preview pointcloud.ply.

Free = cell has points, no obstacle points within (ground_z+0.45, ground_z+2.0),
and is flood-fill reachable from the robot spawn (0,0).
Saves npz with: free (bool HxW), origin_x, origin_y, res.
"""
import sys

import numpy as np
from scipy import ndimage

PLY = sys.argv[1]
OUT = sys.argv[2]
RES = 0.4

with open(PLY, "rb") as f:
    header = b""
    while not header.endswith(b"end_header\n"):
        header += f.readline()
    n = int([l for l in header.decode().splitlines() if l.startswith("element vertex")][0].split()[-1])
    pts = np.fromfile(f, dtype="<f4", count=n * 3).reshape(-1, 3)

x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
ox, oy = x.min() - RES, y.min() - RES
W = int(np.ceil((x.max() - ox) / RES)) + 2
H = int(np.ceil((y.max() - oy) / RES)) + 2
ci = np.clip(((y - oy) / RES).astype(int), 0, H - 1)
cj = np.clip(((x - ox) / RES).astype(int), 0, W - 1)
flat = ci.astype(np.int64) * W + cj

# per-cell ground height = min z (5th percentile approximation via min after sort trick)
order = np.argsort(flat, kind="stable")
flat_s, z_s = flat[order], z[order]
cell_ids, starts = np.unique(flat_s, return_index=True)
ground = np.full(H * W, np.nan, dtype=np.float32)
ground[cell_ids] = np.minimum.reduceat(z_s, starts)

# obstacle: any point in (ground+0.45, ground+2.0) of its own cell
rel = z - ground[flat]
obstacle = np.zeros(H * W, dtype=bool)
np.logical_or.at(obstacle, flat[(rel > 0.45) & (rel < 2.0)], True)

has_pts = np.zeros(H * W, dtype=bool)
has_pts[cell_ids] = True

candidate = (has_pts & ~obstacle).reshape(H, W)
# close small gaps in candidate free space so flood fill passes door thresholds
candidate = ndimage.binary_closing(candidate, structure=np.ones((3, 3)))
candidate &= ~obstacle.reshape(H, W)

# flood fill from spawn (0,0)
si = int((0.0 - oy) / RES)
sj = int((0.0 - ox) / RES)
labels, _ = ndimage.label(candidate, structure=np.ones((3, 3)))
seed = labels[si, sj]
if seed == 0:  # spawn cell not free -> use nearest free cell
    free_cells = np.argwhere(candidate)
    d = np.abs(free_cells - [si, sj]).sum(1)
    si, sj = free_cells[d.argmin()]
    seed = labels[si, sj]
free = labels == seed

np.savez_compressed(OUT, free=free, origin_x=ox, origin_y=oy, res=RES)
print(f"{PLY}: grid {H}x{W}, GT free cells {free.sum()} = {free.sum() * RES * RES:.0f} m^2, "
      f"extent x[{x.min():.0f},{x.max():.0f}] y[{y.min():.0f},{y.max():.0f}]")
