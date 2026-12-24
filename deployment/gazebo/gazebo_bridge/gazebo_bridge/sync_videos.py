"""Re-time the chase video and the map progress of recorded Gazebo runs onto one exploration-time axis, so
the two videos of a run line up frame for frame (and every run of a group plays at the same speed).

    cd deployment/gazebo/gazebo_bridge && python3 -m gazebo_bridge.sync_videos <out_dir> <run_dir>... [--jobs N]

Per run it writes <out_dir>/<name>_chase.mp4, <name>_map.mp4 (same frame count and fps) and a small
<name>_map.gif; <out_dir>/index.csv lists every run. <name> is the run name without "_original".

Time axis: t = 0 at the first explorer waypoint (er_timeline.csv t_explore), up to the end of the run.
Speed: SPEED_BOUNDED x sim time for bounded regions, SPEED_FULLMAP x for full maps (*fullmap* worlds).

chase.mp4 of a run is not uniform in sim time: at a low real-time factor Gazebo re-publishes the same camera
image with the same stamp (up to ~40 copies), and the recorder kept every copy. Each frame's sim time is read
back from the "sim XXXX.X s" label the recorder burnt into its bottom-left corner (rendered-template match,
video_recorder_node.py draws it with cv2.putText); duplicates collapse and frames are picked by sim time.
The chase label clock and the path recorder clock both start at their first message after the two nodes
start together (run.sh), so they agree to within a camera period.

The map frames are redrawn from the frame_NNNN.npz snapshots (map + overlays, one every interval_s = 20 s
wall) with the trajectory, explored rate and travel taken from trajectory.csv / er_timeline.csv at each
output frame's time, so the robot moves smoothly between snapshots.
"""
import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .recorder_core import TELEPORT_M, Coverage, frame_size, grid_to_image, load_snapshot

SPEED_BOUNDED = 12.5     # bounded regions: longest run (tunnel_bounded3 spawn1, 752 s) -> 60 s
SPEED_FULLMAP = 25.0     # full maps: longest run (tunnel_fullmap spawn2, 2675 s) -> 107 s
FPS = 20
SNAPSHOT_INTERVAL_S = 20.0   # path_recorder interval_s (wall): frame_NNNN is taken at (NNNN + 1) * interval
GIF_FPS, GIF_WIDTH = 10, 640
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
GT_DIR = os.path.join(ROOT, "deployment", "gazebo", "gt")
FFMPEG = "/usr/bin/ffmpeg" if os.path.exists("/usr/bin/ffmpeg") else (shutil.which("ffmpeg") or "ffmpeg")


# ---------------------------------------------------------------------------------------------- chase label
class LabelReader:
    """Reads the sim time of the "sim {t:6.1f} s  <label>" text video_recorder_node.py puts at (8, h - 10)
    (FONT_HERSHEY_SIMPLEX 0.5, white thickness 1 over black thickness 3). Each digit slot is chosen by
    rendering candidate strings the same way and scoring white core minus black outline in the frame."""

    CH, CW = 28, 140
    FONT_SCALE = 0.5

    def __init__(self):
        import cv2
        self.cv2 = cv2
        self.org = (8, self.CH - 10)
        self._cache = {}

    def _masks(self, text):
        m = self._cache.get(text)
        if m is None:
            cv2 = self.cv2
            o = np.zeros((self.CH, self.CW), np.uint8)
            c = np.zeros((self.CH, self.CW), np.uint8)
            cv2.putText(o, text, self.org, cv2.FONT_HERSHEY_SIMPLEX, self.FONT_SCALE, 255, 3, cv2.LINE_AA)
            cv2.putText(c, text, self.org, cv2.FONT_HERSHEY_SIMPLEX, self.FONT_SCALE, 255, 1, cv2.LINE_AA)
            m = (c > 128, (o > 64) & ~(c > 16))
            self._cache[text] = m
        return m

    def _score(self, g, num):
        core, ring = self._masks(f"sim {num} s")
        return float(g[core].mean() - g[ring].mean())

    def read(self, frame_bgr):
        """-> (sim time s, score); the score of a clean label is ~150-200."""
        g = self.cv2.cvtColor(frame_bgr[-self.CH:, :self.CW], self.cv2.COLOR_BGR2GRAY).astype(np.float32)
        best = (-1e9, 0.0)
        for k in range(4):                       # leading spaces of the 6-wide field
            nd = 4 - k
            digs = ["1"] * nd + ["0"]
            for _ in range(2):
                for j in range(nd + 1):
                    cands = "123456789" if (j == 0 and nd > 1) else "0123456789"
                    sc = []
                    for d in cands:
                        t = digs.copy()
                        t[j] = d
                        sc.append(self._score(g, " " * k + "".join(t[:nd]) + "." + t[nd]))
                    digs[j] = cands[int(np.argmax(sc))]
            num = " " * k + "".join(digs[:nd]) + "." + digs[nd]
            s = self._score(g, num)
            if s > best[0]:
                best = (s, float(num))
        return best[1], best[0]


def read_chase_times(video, cache=None):
    """Sim time of every frame of chase.mp4 (np.ndarray): chase_times.csv next to it (recorded since
    2026-12-24), else read from the burnt-in labels, cached as .npy when cache is given."""
    log = os.path.join(os.path.dirname(video), "chase_times.csv")
    if os.path.exists(log):
        _, rows = load_csv(log)
        return np.array([float(r[1]) for r in rows if len(r) >= 2])
    if cache and os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(video):
        return np.load(cache)
    import cv2
    reader = LabelReader()
    cap = cv2.VideoCapture(video)
    times = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        times.append(reader.read(fr)[0])
    cap.release()
    times = np.asarray(times, dtype=float)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.save(cache, times)
    return times


# ---------------------------------------------------------------------------------------------- run data
def load_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def short_name(name):
    return name.replace("_original", "")


class Run:
    def __init__(self, run_dir):
        self.dir = run_dir.rstrip("/")
        self.name = os.path.basename(self.dir)
        self.short = short_name(self.name)
        self.cfg = json.load(open(os.path.join(self.dir, "run_config.json")))
        self.world = self.cfg["world"].replace(".world", "")
        self.speed = SPEED_FULLMAP if "fullmap" in self.world else SPEED_BOUNDED
        self.summary = json.load(open(os.path.join(self.dir, "recorder_summary.json")))
        _, er = load_csv(os.path.join(self.dir, "er_timeline.csv"))
        er = [r for r in er if len(r) >= 5 and r[0] and r[2]]
        self.er_sim = np.array([float(r[0]) for r in er])
        self.er_wall = np.array([float(r[2]) for r in er])
        self.er_rate = np.array([float(r[3]) for r in er])
        self.er_travel = np.array([float(r[4]) for r in er])
        ex = [(float(r[0]), float(r[1])) for r in er if r[1]]
        self.offset = float(np.median([s - e for s, e in ex]))       # sim time at exploration start
        self.t_end = max(e for _, e in ex)
        _, tr = load_csv(os.path.join(self.dir, "trajectory.csv"))
        tr = np.array([[float(v) for v in r[:4]] for r in tr if len(r) >= 4])
        self.tr_sim, self.tr_wall, self.tr_xy = tr[:, 0], tr[:, 1], tr[:, 2:4].copy()
        jumps = np.r_[0.0, np.linalg.norm(np.diff(self.tr_xy, axis=0), axis=1)]
        self.tr_plot = self.tr_xy.copy()
        self.tr_plot[jumps > TELEPORT_M] = np.nan                    # as Trajectory.xy_with_breaks
        # wall -> sim from both logs (the trajectory pauses when the robot stands still, the ER log does not)
        w = np.r_[self.er_wall, self.tr_wall]
        s = np.r_[self.er_sim, self.tr_sim]
        o = np.argsort(w, kind="stable")
        self.w2s = (w[o], np.maximum.accumulate(s[o]))
        n_out = int(np.floor(self.t_end * FPS / self.speed)) + 1
        self.t_out = np.minimum(np.arange(n_out) * self.speed / FPS, self.t_end)
        if self.t_out[-1] < self.t_end:
            self.t_out = np.r_[self.t_out, self.t_end]                # last frame = end of the run
        gt = os.path.join(GT_DIR, f"gt_{self.world}.npz")
        self.gt = gt if os.path.exists(gt) else None

    def wall_to_sim(self, wall):
        return float(np.interp(wall, *self.w2s))

    def snapshots(self):
        """[(sim time, path)] of the map snapshots, in time order."""
        out = []
        for p in glob.glob(os.path.join(self.dir, "frame_*.npz")):
            i = int(re.search(r"frame_(\d+)\.npz$", p).group(1))
            out.append((self.wall_to_sim((i + 1) * SNAPSHOT_INTERVAL_S), p))
        fin = os.path.join(self.dir, "path_final.npz")
        if os.path.exists(fin):
            out.append((self.wall_to_sim(float(self.summary.get("wall_s", 1e12))), fin))
        out.sort()
        return out

    def label(self, t, name=True):
        return f"t {t:.1f} s  x{self.speed:g}" + (f"  {self.short}" if name else "")


def ffmpeg_writer(path, w, h, pix_fmt, crf=23):
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", f"{w}x{h}",
           "-r", str(FPS), "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-movflags", "+faststart", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


# ---------------------------------------------------------------------------------------------- chase
def make_chase(run, out_dir, cache_dir):
    import cv2
    src = os.path.join(run.dir, "chase.mp4")
    times = read_chase_times(src, os.path.join(cache_dir, f"{run.name}_chase_times.npy") if cache_dir else None)
    keep = times >= np.maximum.accumulate(times)          # a misread that goes back in time is skipped
    idx_valid = np.flatnonzero(keep)
    want = run.t_out + run.offset                         # chase label clock = path recorder sim clock
    pick = idx_valid[np.clip(np.searchsorted(times[idx_valid], want, side="right") - 1, 0, len(idx_valid) - 1)]
    cap = cv2.VideoCapture(src)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dst = os.path.join(out_dir, f"{run.short}_chase.mp4")
    proc = ffmpeg_writer(dst, w, h, "bgr24")
    cur, frame = -1, None
    for t, i in zip(run.t_out, pick):
        while cur < i:
            ok, fr = cap.read()
            if not ok:
                break
            cur, frame = cur + 1, fr
        img = frame.copy()
        cv2.rectangle(img, (0, h - 26), (w, h), (0, 0, 0), -1)            # cover the old label
        cv2.putText(img, run.label(t), (8, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        proc.stdin.write(img.tobytes())
    cap.release()
    proc.stdin.close()
    proc.wait()
    return {"chase_frames_in": int(len(times)), "chase_unique": int(len(np.unique(times))),
            "chase_last_s": float(times.max()) if len(times) else 0.0}


# ---------------------------------------------------------------------------------------------- map
def make_map(run, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cov = Coverage.from_npz(run.gt) if run.gt else None
    view = cov.view() if cov is not None and cov.total else None
    outline = cov.outline() if view is not None else None
    snaps = run.snapshots()
    snap_t = np.array([s for s, _ in snaps])
    fig, ax = plt.subplots(1, 1, figsize=frame_size(view), dpi=110)
    ax.set_facecolor((0.6, 0.6, 0.6))
    first = load_snapshot(snaps[0][1])
    data, ox, oy, res = first["grid"]
    im = ax.imshow(grid_to_image(data), cmap="gray", origin="lower", vmin=0, vmax=1,
                   extent=[ox, ox + data.shape[1] * res, oy, oy + data.shape[0] * res])
    if outline is not None:
        free, xs, ys = outline
        ax.contour(xs, ys, free, levels=[0.5], colors="#2ca02c", linewidths=0.7, zorder=2)
        ax.plot([], [], "-", color="#2ca02c", lw=1.0, label="bounded region (GT)")
    fr_sc = ax.scatter([], [], c="r", s=2, zorder=4, label="frontier")
    nd_sc = ax.scatter([], [], c="purple", s=6, alpha=0.5, zorder=3, label="graph nodes")
    traj_ln, = ax.plot([], [], "b-", lw=1.5, zorder=5, label="trajectory")
    start_mk, = ax.plot([run.tr_xy[0, 0]], [run.tr_xy[0, 1]], "g^", ms=10, zorder=6, label="start")
    robot_mk, = ax.plot([], [], "mo", ms=8, zorder=7, label="robot")
    sub_ln, = ax.plot([], [], "c--", lw=1.2, zorder=5, label="sub-goal path")
    wp_mk, = ax.plot([], [], "rx", ms=11, mew=2, zorder=8, label="waypoint (explorer)")
    sg_mk, = ax.plot([], [], "o", mfc="none", mec="orange", ms=11, mew=2, zorder=8, label="sub-goal (REASAN)")
    if view is not None:
        ax.set_xlim(view[0], view[1])
        ax.set_ylim(view[2], view[3])
    else:   # whole map of the last snapshot
        d, x0, y0, r = load_snapshot(snaps[-1][1])["grid"]
        ax.set_xlim(x0, x0 + d.shape[1] * r)
        ax.set_ylim(y0, y0 + d.shape[0] * r)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, fontsize=7)
    title = ax.set_title(f"{run.short}\n{run.label(0.0, name=False)}", fontsize=10)
    fig.tight_layout()
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    dst = os.path.join(out_dir, f"{run.short}_map.mp4")
    proc = ffmpeg_writer(dst, w, h, "rgba")
    cur = None
    empty = np.zeros((0, 2))

    def xy(a):
        return empty if a is None or len(a) == 0 else np.asarray(a, float).reshape(-1, 2)

    for t in run.t_out:
        sim = t + run.offset
        k = max(int(np.searchsorted(snap_t, sim, side="right")) - 1, 0)
        if k != cur:
            cur = k
            s = load_snapshot(snaps[k][1])
            data, ox, oy, res = s["grid"]
            im.set_data(grid_to_image(data))
            im.set_extent([ox, ox + data.shape[1] * res, oy, oy + data.shape[0] * res])
            fr_sc.set_offsets(xy(s["frontiers"]))
            nd_sc.set_offsets(xy(s["nodes"]))
            sp = xy(s["subgoal_path"])
            sub_ln.set_data(sp[:, 0], sp[:, 1]) if len(sp) > 1 else sub_ln.set_data([], [])
            wp = s["waypoint"]
            wp_mk.set_data(([wp[0]], [wp[1]]) if wp is not None else ([], []))
            sg = s["subgoal"]
            sg_mk.set_data(([sg[0]], [sg[1]]) if sg is not None else ([], []))
        n = int(np.searchsorted(run.tr_sim, sim, side="right"))
        p = run.tr_plot[:max(n, 1)]
        traj_ln.set_data(p[:, 0], p[:, 1])
        rx, ry = run.tr_xy[max(n, 1) - 1]
        robot_mk.set_data([rx], [ry])
        j = max(int(np.searchsorted(run.er_sim, sim, side="right")) - 1, 0)
        title.set_text(f"{run.short}\n{run.label(t, name=False)}  |  explored {run.er_rate[j] * 100:.1f}%  |  "
                       f"travel {run.er_travel[j]:.0f} m")
        fig.canvas.draw()
        proc.stdin.write(bytes(fig.canvas.buffer_rgba()))
    proc.stdin.close()
    proc.wait()
    plt.close(fig)
    gif = os.path.join(out_dir, f"{run.short}_map.gif")
    vf = (f"fps={GIF_FPS},scale={GIF_WIDTH}:-1:flags=lanczos,split[a][b];"
          f"[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", dst, "-vf", vf, "-loop", "0", gif], check=True)
    return {"map_snapshots": len(snaps)}


# ---------------------------------------------------------------------------------------------- driver
def job(kind, run_dir, out_dir, cache_dir):
    run = Run(run_dir)
    info = make_chase(run, out_dir, cache_dir) if kind == "chase" else make_map(run, out_dir)
    return kind, run.name, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--cache", default="", help="directory for the chase label times (.npy) of each run")
    ap.add_argument("--only", choices=["chase", "map"], default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    runs = [Run(r) for r in a.runs]
    tasks = []
    for r in runs:
        size = os.path.getsize(os.path.join(r.dir, "chase.mp4"))
        if a.only in (None, "chase"):
            tasks.append((size * 1.0, "chase", r.dir))
        if a.only in (None, "map"):
            tasks.append((len(r.t_out) * 2.5e4, "map", r.dir))
    tasks.sort(reverse=True)                            # longest first
    info = {r.name: {} for r in runs}
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        futs = {pool.submit(job, k, d, a.out_dir, a.cache): (k, d) for _, k, d in tasks}
        for f in as_completed(futs):
            k, d = futs[f]
            try:
                _, name, res = f.result()
                info[name].update(res)
                print(f"[sync_videos] {k:5s} {os.path.basename(d)} ok", flush=True)
            except Exception as e:
                print(f"[sync_videos] {k:5s} {os.path.basename(d)} FAILED: {e!r}", flush=True)
    index = os.path.join(a.out_dir, "index.csv")
    old = {}
    if os.path.exists(index):
        with open(index) as f:
            old = {row["run"]: row for row in csv.DictReader(f)}
    cols = ["run", "source", "world", "speed", "explore_s", "video_s", "frames", "explored_rate",
            "chase_frames_in", "chase_unique", "chase_last_s", "map_snapshots"]
    for r in runs:
        row = {**old.get(r.short, {}), "run": r.short, "source": os.path.relpath(r.dir, ROOT), "world": r.world,
               "speed": r.speed, "explore_s": round(r.t_end, 1), "video_s": round(len(r.t_out) / FPS, 2),
               "frames": len(r.t_out), "explored_rate": r.summary.get("explored_rate")}
        row.update(info[r.name])
        old[r.short] = row
    with open(index, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for k in sorted(old):
            wr.writerow(old[k])
    print(f"[sync_videos] index: {index}")


if __name__ == "__main__":
    sys.exit(main())
