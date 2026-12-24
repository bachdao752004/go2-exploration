#!/usr/bin/env python3
"""Cut a bounded region (Gazebo world + ground-truth grid) out of a full CMU map.

    make_region.py <seal|fence> <gt_full.npz> <pointcloud.ply> <x0> <x1> <y0> <y1> <seed_x> <seed_y>
                   <world_in> <world_out> <gt_out.npz> [--prune MARGIN] [--floor TOL]

region = free cells of gt_full inside the box [x0, x1] x [y0, y1] that are 8-connected to the seed.
- seal  (corridor worlds: indoor, tunnel): a wall slab across every free strip that leaves the region
        (after go2_path_viz/tools/make_region.py), so the rest of the map stays out of reach;
- fence (open worlds: forest): four walls along the box edges (as the box mode of make_walls.py);
        --prune MARGIN drops every model whose pose is more than MARGIN m outside the box (keeps the
        ground model), which is what makes Gazebo run at a usable real-time factor in the forest.
--floor TOL (multi-level / hilly maps: garage, campus): only cells whose ground is within TOL m of z = 0,
        since the stack's 2-D map is one floor (octomap band 0.45-1.2 m in the world frame);
        ramps and slopes leaving that level are sealed like corridors.
The GT grid leaves out the cells under a wall and re-floods from the seed, so ER 1.0 stays reachable.
Prints the spawn to use: the region cell nearest the seed with >= 1 m clearance, ground height + 0.55 m.
"""
import re
import sys

import numpy as np
from scipy import ndimage

args = sys.argv[1:]
prune = None
if "--prune" in args:
    k = args.index("--prune")
    prune = float(args[k + 1])
    del args[k:k + 2]
floor_tol = None
if "--floor" in args:
    k = args.index("--floor")
    floor_tol = float(args[k + 1])
    del args[k:k + 2]
mode, gt_path, ply = args[0], args[1], args[2]
x0, x1, y0, y1, sx, sy = map(float, args[3:9])
world_in, world_out, gt_out = args[9:12]
assert mode in ("seal", "fence")

d = np.load(gt_path)
free = d["free"]
ox, oy, res = float(d["origin_x"]), float(d["origin_y"]), float(d["res"])
H, W = free.shape
xs = ox + (np.arange(W) + 0.5) * res
ys = oy + (np.arange(H) + 0.5) * res
box = (xs[None, :] >= x0) & (xs[None, :] <= x1) & (ys[:, None] >= y0) & (ys[:, None] <= y1)
eight = np.ones((3, 3))


def seeded(mask):
    labels, _ = ndimage.label(mask, structure=eight)
    si, sj = int((sy - oy) / res), int((sx - ox) / res)
    if labels[si, sj] == 0:
        cells = np.argwhere(mask)
        si, sj = cells[np.abs(cells - [si, sj]).sum(1).argmin()]
    return labels == labels[si, sj], (si, sj)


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
ground = ground.reshape(H, W)

mask = free & box
if floor_tol is not None:
    mask &= np.abs(ground) <= floor_tol   # the octomap band is fixed in the world frame, for a floor at z = 0
region, (si, sj) = seeded(mask)

walls = []  # (cx, cy, cz, size_x, size_y, size_z)
if mode == "seal":
    grown = ndimage.binary_dilation(region, structure=np.ones((5, 5)))
    cut = free & ~region & grown
    labels2, n2 = ndimage.label(cut, structure=eight)
    for k in range(1, n2 + 1):
        cells = np.argwhere(labels2 == k)
        (i0, j0), (i1, j1) = cells.min(0), cells.max(0)
        if len(cells) < 30 or len(cells) >= 0.5 * (i1 - i0 + 1) * (j1 - j0 + 1):
            # a strip across a corridor: one slab over its bounding box, 1 m past each side
            gz = float(ground[i0:i1 + 1, j0:j1 + 1].min())
            walls.append((ox + (j0 + j1 + 1) / 2 * res, oy + (i0 + i1 + 1) / 2 * res, gz + 2.0,
                          max((j1 - j0 + 1) * res + 2.0, 1.2), max((i1 - i0 + 1) * res + 2.0, 1.2), 5.0))
            continue
        # a long or curved boundary on open ground (--floor on a hilly map): its bounding box would cover
        # much of the region, so one thin slab per row run of the cut cells (the cut is 2 cells thick)
        for i in np.unique(cells[:, 0]):
            js = np.sort(cells[cells[:, 0] == i, 1])
            for run in np.split(js, np.where(np.diff(js) > 1)[0] + 1):
                a, b = int(run[0]), int(run[-1])
                gz = float(ground[i, a:b + 1].min())
                walls.append((ox + (a + b + 1) / 2 * res, oy + (i + 0.5) * res, gz + 2.0,
                              (b - a + 1) * res, res, 5.0))
else:
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    lx, ly = x1 - x0 + 2.4, y1 - y0 + 2.4
    gz = float(np.median(ground[region]))
    walls += [(cx, y1 + 0.8, gz + 1.5, lx, 0.8, 3.0), (cx, y0 - 0.8, gz + 1.5, lx, 0.8, 3.0),
              (x1 + 0.8, cy, gz + 1.5, 0.8, ly, 3.0), (x0 - 0.8, cy, gz + 1.5, 0.8, ly, 3.0)]

under = np.zeros_like(free)
for (cx, cy, _, wx, wy, _) in walls:
    under |= ((np.abs(xs - cx) <= wx / 2)[None, :]) & ((np.abs(ys - cy) <= wy / 2)[:, None])
gt_region, _ = seeded(region & ~under)

txt = open(world_in).read()
assert "</world>" in txt
dropped = []
if prune is not None:
    def outside(px, py):
        return px < x0 - prune or px > x1 + prune or py < y0 - prune or py > y1 + prune

    names = set(re.findall(r"""<model name=["']([^"']+)["']>""", txt))
    for name in sorted(names):
        if name == "vrc_driving_terrain":
            continue
        # the model's own pose: the <pose> that follows its </link> (definition) or opens it (state)
        blocks = re.findall(r"""<model name=["']%s["']>(.*?)</model>""" % re.escape(name), txt, re.S)
        pose = None
        for b in blocks:
            m = re.search(r"</link>\s*<pose[^>]*>([^<]+)</pose>", b) or re.match(r"\s*<pose[^>]*>([^<]+)</pose>", b)
            if m:
                pose = list(map(float, m.group(1).split()))
                break
        if pose is not None and outside(pose[0], pose[1]):
            dropped.append(name)
    for name in dropped:
        txt = re.sub(r"""[ \t]*<model name=["']%s["']>.*?</model>\n?""" % re.escape(name), "", txt, flags=re.S)

model_tpl = """    <model name="bound_wall_{idx}">
      <static>true</static>
      <pose>{cx:.2f} {cy:.2f} {cz:.2f} 0 0 0</pose>
      <link name="link">
        <collision name="col"><geometry><box><size>{sx:.2f} {sy:.2f} {sz:.2f}</size></box></geometry></collision>
        <visual name="vis"><geometry><box><size>{sx:.2f} {sy:.2f} {sz:.2f}</size></box></geometry>
          <material><ambient>0.55 0.08 0.08 1</ambient><diffuse>0.55 0.08 0.08 1</diffuse></material>
        </visual>
      </link>
    </model>
"""
# number after the bound walls world_in already has (a second pass, e.g. seal then fence, or cutting a region
# out of a region): Gazebo warns about non-unique model names and the names must stay unique
first = max((int(k) + 1 for k in re.findall(r'<model name=["\']bound_wall_(\d+)["\']>', txt)), default=0)
blocks = "".join(model_tpl.format(idx=first + i, cx=a, cy=b, cz=c, sx=e, sy=f_, sz=g)
                 for i, (a, b, c, e, f_, g) in enumerate(walls))
open(world_out, "w").write(txt.replace("</world>", blocks + "  </world>"))
np.savez_compressed(gt_out, free=gt_region, origin_x=ox, origin_y=oy, res=res)

# spawn: the GT cell nearest the seed with >= 1 m to the nearest non-free cell (the Go2 is ~0.7 x 0.3 m),
# on the region's floor level (not a ledge or a step of a building the GT counts as free)
clear = ndimage.distance_transform_edt(gt_region) * res
ok_mask = clear >= min(1.0, clear.max())
floor = ok_mask & (np.abs(ground - np.median(ground[gt_region])) <= 0.15)
ok = np.argwhere(floor if floor.any() else ok_mask)
si, sj = ok[np.abs(ok - [si, sj]).sum(1).argmin()]
spawn = (ox + (sj + 0.5) * res, oy + (si + 0.5) * res, float(ground[si, sj]) + 0.55)
print(f"{world_out}: {mode}, {len(walls)} walls, {len(dropped)} models pruned | region {region.sum() * res * res:.0f} m2, "
      f"GT {gt_region.sum() * res * res:.0f} m2 ({(region & under).sum() * res * res:.0f} m2 under walls) | "
      f"spawn {spawn[0]:.2f} {spawn[1]:.2f} {spawn[2]:.2f}")
