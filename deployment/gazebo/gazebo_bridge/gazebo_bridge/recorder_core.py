"""Exploration recorder cores (no ROS): trajectory, explored rate vs. ground truth, rendering.

Same outputs as nav_expl/CogniPlan_humble/go2_path_viz/tools/path_recorder.py (frames, final
figure, progress GIF, trajectory.csv, er.txt), extended with what this stack has on top of the
explorer: the REASAN sub-goal (/navigation_goal) and the splitter's sub-goal path.
"""
import math
from dataclasses import dataclass, field

import numpy as np

TELEPORT_M = 5.0      # an odometry jump larger than this is a reset, not motion
MIN_STEP_M = 0.03     # ignore jitter when accumulating travel distance


def grid_to_image(data: np.ndarray) -> np.ndarray:
    """OccupancyGrid data (H, W int8: -1 unknown, 0 free, 1..100 occupied) -> gray image 0..1."""
    img = np.full(data.shape, 0.6)
    img[data == 0] = 1.0
    img[data > 50] = 0.0
    partial = (data > 0) & (data <= 50)
    img[partial] = 1.0 - data[partial] / 100.0
    return img


@dataclass
class Trajectory:
    points: list = field(default_factory=list)   # (t_sim, t_wall, x, y)
    dist: float = 0.0
    _last: tuple | None = None

    def add(self, t_sim: float, t_wall: float, x: float, y: float) -> bool:
        """Append a pose; returns False when the step is below MIN_STEP_M (not recorded)."""
        if self._last is not None:
            step = math.hypot(x - self._last[0], y - self._last[1])
            if step < MIN_STEP_M:
                return False
            if step < TELEPORT_M:
                self.dist += step
        self._last = (x, y)
        self.points.append((t_sim, t_wall, x, y))
        return True

    def xy_with_breaks(self) -> np.ndarray:
        """(N, 2) array with NaN rows at teleports, so plots do not draw reset jumps."""
        if not self.points:
            return np.zeros((0, 2))
        xy = np.array([(p[2], p[3]) for p in self.points], dtype=float)
        if len(xy) > 1:
            jumps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            xy[1:][jumps > TELEPORT_M] = np.nan
        return xy


class Coverage:
    """Explored rate = ground-truth free cells ever seen free in /projected_map / all GT free cells."""

    def __init__(self, free: np.ndarray, origin_x: float, origin_y: float, res: float):
        self.free = np.asarray(free, dtype=bool)
        self.ox, self.oy, self.res = float(origin_x), float(origin_y), float(res)
        self.total = int(self.free.sum())
        self.covered = np.zeros_like(self.free)
        self.rate = 0.0

    @classmethod
    def from_npz(cls, path: str) -> "Coverage":
        d = np.load(path)
        return cls(d["free"], float(d["origin_x"]), float(d["origin_y"]), float(d["res"]))

    def update(self, data: np.ndarray, origin_x: float, origin_y: float, res: float) -> float:
        ii, jj = np.nonzero(data == 0)
        if ii.size:
            xs = origin_x + (jj + 0.5) * res
            ys = origin_y + (ii + 0.5) * res
            gi = np.floor((ys - self.oy) / self.res).astype(int)
            gj = np.floor((xs - self.ox) / self.res).astype(int)
            ok = (gi >= 0) & (gi < self.free.shape[0]) & (gj >= 0) & (gj < self.free.shape[1])
            self.covered[gi[ok], gj[ok]] = True
        self.rate = float((self.covered & self.free).sum()) / max(self.total, 1)
        return self.rate

    def view(self, margin: float = 4.0) -> tuple:
        """(x0, x1, y0, y1): the ground-truth region's bounding box plus margin, the frame view."""
        ii, jj = np.nonzero(self.free)
        return (self.ox + jj.min() * self.res - margin, self.ox + (jj.max() + 1) * self.res + margin,
                self.oy + ii.min() * self.res - margin, self.oy + (ii.max() + 1) * self.res + margin)

    def outline(self) -> tuple:
        """(free, xs, ys) cropped to the region, for drawing its outline."""
        ii, jj = np.nonzero(self.free)
        i0, i1, j0, j1 = max(ii.min() - 1, 0), ii.max() + 2, max(jj.min() - 1, 0), jj.max() + 2
        free = self.free[i0:i1, j0:j1].astype(float)
        xs = self.ox + (np.arange(j0, j0 + free.shape[1]) + 0.5) * self.res
        ys = self.oy + (np.arange(i0, i0 + free.shape[0]) + 0.5) * self.res
        return free, xs, ys


ER_THRESHOLDS = (0.5, 0.8, 0.9, 0.95)
ER_CHECKPOINTS_S = (60, 120, 300, 600, 1200)


def er_milestones(samples, thresholds=ER_THRESHOLDS, checkpoints=ER_CHECKPOINTS_S) -> dict:
    """Benchmark numbers from (t_explore_s, er) samples in time order (t from the start of exploration).

    t_to_er[x]: first time the explored rate reached x (None if never).
    er_at_s[T]: explored rate at T seconds (last sample at or before T; None if the run ended before T).
    """
    pts = [(float(t), float(er)) for t, er in samples if t is not None and t >= 0.0]
    t_end = pts[-1][0] if pts else 0.0
    t_to = {}
    for x in thresholds:
        t_to[f"{x:.2f}"] = next((round(t, 1) for t, er in pts if er >= x), None)
    er_at = {}
    for cp in checkpoints:
        before = [er for t, er in pts if t <= cp]
        er_at[str(cp)] = round(before[-1], 4) if before and t_end >= cp else None
    return {"t_to_er": t_to, "er_at_s": er_at, "explore_s": round(t_end, 1)}


def image_to_bgr(encoding: str, height: int, width: int, data) -> np.ndarray:
    """sensor_msgs/Image (rgb8 / bgr8 / rgba8 / bgra8 / mono8) -> HxWx3 uint8 BGR (OpenCV order)."""
    a = np.frombuffer(bytes(data), dtype=np.uint8)
    if encoding == "mono8":
        return np.repeat(a.reshape(height, width, 1), 3, axis=2)
    ch = 4 if encoding in ("rgba8", "bgra8") else 3
    a = a.reshape(height, width, ch)[:, :, :3]
    return a[:, :, ::-1].copy() if encoding.startswith("rgb") else a.copy()


def gif_frames(paths: list, max_frames: int = 80) -> list:
    """Evenly subsample frame paths (always keeping the last) so the GIF stays small and quick."""
    if len(paths) <= max_frames:
        return list(paths)
    idx = np.unique(np.linspace(0, len(paths) - 1, max_frames).round().astype(int))
    return [paths[i] for i in idx]


SNAPSHOT_KEYS = ("waypoint", "subgoal", "subgoal_path", "nodes", "frontiers")


def save_snapshot(path: str, grid, n_traj: int, title: str, **overlays) -> None:
    """What a frame was drawn from (map, overlays, number of trajectory.csv rows so far), so frames can be
    redrawn later (rerender_frames.py) after a change to render()."""
    data, ox, oy, res = grid
    arrs = {"data": np.asarray(data, dtype=np.int8), "origin": np.array([ox, oy, res], dtype=float),
            "n_traj": np.array(int(n_traj)), "title": np.array(title)}
    for k in SNAPSHOT_KEYS:
        if overlays.get(k) is not None:
            arrs[k] = np.asarray(overlays[k], dtype=float)
    np.savez_compressed(path, **arrs)


def load_snapshot(path: str) -> dict:
    """-> dict(grid=..., n_traj=..., title=..., waypoint=..., ...) for render()."""
    d = np.load(path)
    ox, oy, res = d["origin"]
    out = {"grid": (d["data"], float(ox), float(oy), float(res)), "n_traj": int(d["n_traj"]), "title": str(d["title"])}
    for k in SNAPSHOT_KEYS:
        out[k] = d[k] if k in d else None
    return out


def frame_size(view=None) -> tuple:
    """Figure size (in): the view's aspect (long side 8.5 in) plus a legend column on the right.
    Constant for a run (the view is the GT region), so every frame and the GIF have one size."""
    if view is None:
        return (10.1, 7.5)
    w, h = view[1] - view[0], view[3] - view[2]
    k = 8.5 / max(w, h)
    return (max(w * k, 4.5) + 2.6, max(h * k, 4.5) + 1.0)


def render(path: str, grid, traj: Trajectory, *, title: str, waypoint=None, subgoal=None,
           subgoal_path=None, nodes=None, frontiers=None, view=None, outline=None, dpi: int = 110) -> None:
    """grid: (data HxW int8, origin_x, origin_y, res) of /projected_map.
    view: (x0, x1, y0, y1) to show (Coverage.view: the bounded region), else the map's extent;
    outline: Coverage.outline(), the region drawn as a green contour."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data, ox, oy, res = grid
    h, w = data.shape
    fig, ax = plt.subplots(1, 1, figsize=frame_size(view))
    ax.set_facecolor((0.6, 0.6, 0.6))   # outside the map = unknown, same gray as unknown cells
    ax.imshow(grid_to_image(data), cmap="gray", origin="lower", vmin=0, vmax=1,
              extent=[ox, ox + w * res, oy, oy + h * res])
    if outline is not None:
        free, xs, ys = outline
        ax.contour(xs, ys, free, levels=[0.5], colors="#2ca02c", linewidths=0.7, zorder=2)
        ax.plot([], [], "-", color="#2ca02c", lw=1.0, label="bounded region (GT)")
    if frontiers is not None and len(frontiers):
        ax.scatter(frontiers[:, 0], frontiers[:, 1], c="r", s=2, zorder=4, label="frontier")
    if nodes is not None and len(nodes):
        ax.scatter(nodes[:, 0], nodes[:, 1], c="purple", s=6, alpha=0.5, zorder=3, label="graph nodes")
    xy = traj.xy_with_breaks()
    if len(xy) > 1:
        ax.plot(xy[:, 0], xy[:, 1], "b-", lw=1.5, zorder=5, label="trajectory")
        ax.plot(xy[0, 0], xy[0, 1], "g^", ms=10, zorder=6, label="start")
        ax.plot(xy[-1, 0], xy[-1, 1], "mo", ms=8, zorder=7, label="robot")
    if subgoal_path is not None and len(subgoal_path) > 1:
        ax.plot(subgoal_path[:, 0], subgoal_path[:, 1], "c--", lw=1.2, zorder=5, label="sub-goal path")
    if waypoint is not None:
        ax.plot(*waypoint, "rx", ms=11, mew=2, zorder=8, label="waypoint (explorer)")
    if subgoal is not None:
        ax.plot(*subgoal, "o", mfc="none", mec="orange", ms=11, mew=2, zorder=8, label="sub-goal (REASAN)")
    if view is not None:
        ax.set_xlim(view[0], view[1])
        ax.set_ylim(view[2], view[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, fontsize=7)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
