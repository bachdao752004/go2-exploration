"""P1 step 3a (Isaac side) — NavTerrainGenerator variant whose obstacles are CogniPlan map crops.

Replaces the REASAN curriculum obstacles (general / dead-end / detour) with walls built from
occupancy_terrain.build_layout(). The Go2NavEnv expects the flat-patch keys
{general,dead_end,detour}_{start,goal} and *_guide_generator; all three types get the same
(start, goal) pair arrays, and the guide (used only for privileged critic obs / reward, not by the
actor) is a zero-vector stub.

Usage (before creating the env):
    from go2_lidar.terrain import occupancy_nav_generator as ong
    ong.LAYOUT_SPEC.update(map_paths=[...], max_crops=33, n_per_bin=20, seed=0)
    env_cfg.terrain.terrain_generator = ong.make_terrain_cfg()
    ...
    pairs = ong.LAST_LAYOUT["pairs"]   # list of dicts aligned with flat_patches['general_start']
"""
from __future__ import annotations

import numpy as np
import torch
import trimesh

from go2_lidar.terrain import occupancy_terrain as ot
from go2_lidar.terrain.nav_terrain_generator import NavTerrainGenerator
from go2_lidar.terrain.train_terrain_cfg import GO2_NAV_TERRAIN_CFG

WALL_HEIGHT = 1.0  # m
CROP_GAP = 1.5  # m between crops

LAYOUT_SPEC = dict(map_paths=[], crop_cells=62, max_crops=33, n_per_bin=20, seed=0)
LAST_LAYOUT: dict = {}


class ZeroGuide:
    """Stand-in for MazeGridNavigation: guiding vectors are privileged-only, zero is fine for eval."""

    def __init__(self, device):
        self.device = device

    def get_optimal_direction(self, x, y, goal_index):
        return torch.zeros(x.shape[0], 2, device=x.device if torch.is_tensor(x) else self.device)


class OccupancyNavTerrainGenerator(NavTerrainGenerator):
    def _add_curriculum_obstacles(self):
        spec = LAYOUT_SPEC
        assert spec["map_paths"], "set occupancy_nav_generator.LAYOUT_SPEC['map_paths'] first"
        size_x = self.cfg.size[0] * self.cfg.num_rows  # ground extent before centring (x)
        size_y = self.cfg.size[1] * self.cfg.num_cols  # (y)
        crop_m = spec["crop_cells"] * ot.CELL
        pitch = crop_m + CROP_GAP
        nx, ny = int(size_x // pitch), int(size_y // pitch)
        max_crops = min(spec["max_crops"], nx * ny)
        layout = ot.build_layout(spec["map_paths"], crop_cells=spec["crop_cells"], max_crops=max_crops,
                                 n_per_bin=spec["n_per_bin"], seed=spec["seed"])
        assert layout, "no usable crops"

        starts, goals, pairs = [], [], []
        for k, crop in enumerate(layout):
            ox = (k % nx) * pitch + CROP_GAP * 0.5
            oy = (k // nx) * pitch + CROP_GAP * 0.5
            crop["origin"] = (ox, oy)
            for cx, cy, sx, sy in crop["boxes"]:
                box = trimesh.creation.box(extents=(float(sx), float(sy), WALL_HEIGHT))
                box.apply_translation((ox + float(cx), oy + float(cy), WALL_HEIGHT * 0.5))
                self.terrain_meshes.append(box)
            for p in crop["pairs"]:
                starts.append((ox + p["start"][0], oy + p["start"][1], 0.0))
                goals.append((ox + p["goal"][0], oy + p["goal"][1], 0.0))
                pairs.append({**p, "crop_id": k, "map": crop["map"], "crop_rc": crop["rc"]})

        start_t = torch.tensor(starts, dtype=torch.float32, device=self.device)
        goal_t = torch.tensor(goals, dtype=torch.float32, device=self.device)
        for name in ("general", "dead_end", "detour"):
            self.flat_patches[name] = start_t.clone()
            self.flat_patches[f"{name}_start"] = start_t.clone()
            self.flat_patches[f"{name}_goal"] = goal_t.clone()
            self.flat_patches[f"{name}_guide_generator"] = ZeroGuide(self.device)

        LAST_LAYOUT.clear()
        LAST_LAYOUT.update(layout=layout, pairs=pairs,
                           offset=(-size_x * 0.5, -size_y * 0.5))  # world = local + offset (centring)
        print(f"[occupancy terrain] {len(layout)} crops, {len(pairs)} start/goal pairs, "
              f"{sum(len(c['boxes']) for c in layout)} wall boxes")


def make_terrain_cfg():
    return GO2_NAV_TERRAIN_CFG.replace(class_type=OccupancyNavTerrainGenerator, use_cache=False)


def pairs_to_numpy(pairs):
    keys = ("d_euclid", "d_path", "min_clearance", "max_turn_deg", "n_turns", "first_heading", "los")
    return {k: np.array([p[k] for p in pairs], dtype=np.float32) for k in keys}
