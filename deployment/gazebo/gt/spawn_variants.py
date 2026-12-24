#!/usr/bin/env python3
"""Two more spawns per region, by fixed rules (same constraints as far_spawn.py), for spawn-robustness runs.

    spawn_variants.py <entries.txt> <out_opposite.txt> <out_middle.txt>

entries.txt: campaign entries (world loco budget x y z) whose spawn is the far-end spawn (far_spawn.py).
- opposite: the walkable cell farthest along paths from that spawn (the other end of the region);
- middle:   the walkable cell minimising max(path distance to the far-end spawn, to the opposite spawn),
            i.e. the middle of the region's longest path (its geodesic centre for corridor-like regions).
Walkable = GT region cell, not under a bound wall, >= 1 m clearance, ground within 0.15 m of the region's
median (far_spawn.py). z = ground + 0.55 m. Writes the two entry files (same world / loco / budget).
"""
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from far_spawn import cloud_ground, geodesic_from, under_boxes  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WORLDS = os.path.join(HERE, "..", "rl_sar", "files", "src", "rl_sar", "worlds")
CMU = os.environ.get("CMU_ENV_DIR", "")   # built CMU autonomous_exploration_development_environment (run.env)


def region(world):
    name = world[:-6]
    d = np.load(os.path.join(HERE, f"gt_{name}.npz"))
    free = d["free"].astype(bool)
    ox, oy, res = float(d["origin_x"]), float(d["origin_y"]), float(d["res"])
    free &= ~under_boxes(os.path.join(WORLDS, world), ox, oy, res, free.shape)
    lab, _ = ndimage.label(free, structure=np.ones((3, 3)))
    free = lab == np.bincount(lab.ravel())[1:].argmax() + 1
    scene = name.split("_")[0]
    ground = cloud_ground(os.path.join(CMU, "src/vehicle_simulator/mesh", scene, "preview/pointcloud.ply"),
                          ox, oy, res, free.shape)
    clear = ndimage.distance_transform_edt(free) * res
    ok = free & (clear >= 1.0) & (np.abs(ground - np.median(ground[free])) <= 0.15)
    return free, ok, ground, ox, oy, res


def main():
    src, out_opp, out_mid = sys.argv[1:4]
    opp_lines, mid_lines = [], []
    for line in open(src):
        f = line.split("#")[0].split()
        if len(f) < 6:
            continue
        world, loco, budget, x, y = f[0], f[1], f[2], float(f[3]), float(f[4])
        free, ok, ground, ox, oy, res = region(world)
        cells = np.argwhere(ok)
        a = tuple(cells[np.hypot(cells[:, 1] - (x - ox) / res + 0.5, cells[:, 0] - (y - oy) / res + 0.5).argmin()])
        da = geodesic_from(free, a)
        b = np.unravel_index(np.where(ok & np.isfinite(da), da, -1).argmax(), free.shape)
        db = geodesic_from(free, b)
        c = np.unravel_index(np.where(ok & np.isfinite(da) & np.isfinite(db), np.maximum(da, db), np.inf).argmin(),
                             free.shape)

        def xyz(cell):
            i, j = cell
            return ox + (j + 0.5) * res, oy + (i + 0.5) * res, float(ground[i, j]) + 0.55
        for cell, out in ((b, opp_lines), (c, mid_lines)):
            px, py, pz = xyz(cell)
            out.append(f"{world:24s} {loco}  {budget}    {px:.2f} {py:.2f} {pz:.2f}")
        bx, by, _ = xyz(b)
        cx, cy, _ = xyz(c)
        print(f"{world:24s} far end ({x:.1f}, {y:.1f}) | opposite ({bx:.1f}, {by:.1f}) {da[b] * res:6.1f} m along paths"
              f" | middle ({cx:.1f}, {cy:.1f}) {da[c] * res:5.1f} / {db[c] * res:5.1f} m", flush=True)
    hdr = "# world                  loco   budget  spawn x y z   ({} spawn, gt/spawn_variants.py)\n"
    open(out_opp, "w").write(hdr.format("opposite-end") + "\n".join(opp_lines) + "\n")
    open(out_mid, "w").write(hdr.format("middle") + "\n".join(mid_lines) + "\n")


if __name__ == "__main__":
    main()
