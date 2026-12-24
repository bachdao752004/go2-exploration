"""Redraw the frames, path_final.png and path_progress.gif of a recorded run from the .npz snapshots the
recorder leaves next to each png (e.g. after a change to recorder_core.render), with its trajectory.csv.

    cd deployment/gazebo/gazebo_bridge && python3 -m gazebo_bridge.rerender_frames <run_dir> [gt.npz]

gt.npz (the run's ground-truth grid) gives the view (the bounded region) and its outline, as in the run.
"""
import csv
import glob
import os
import sys

from .recorder_core import Coverage, Trajectory, gif_frames, load_snapshot, render


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    run, gt = argv[0], (argv[1] if len(argv) > 1 else "")
    cov = Coverage.from_npz(gt) if gt else None
    view = cov.view() if cov is not None and cov.total else None
    outline = cov.outline() if view is not None else None
    with open(os.path.join(run, "trajectory.csv")) as f:
        rows = [list(map(float, r)) for r in list(csv.reader(f))[1:]]
    snaps = sorted(glob.glob(os.path.join(run, "frame_*.npz")))
    if os.path.exists(os.path.join(run, "path_final.npz")):
        snaps.append(os.path.join(run, "path_final.npz"))
    pngs = []
    for s in snaps:
        snap = load_snapshot(s)
        traj = Trajectory()
        for r in rows[:snap.pop("n_traj")]:
            traj.add(r[0], r[1], r[2], r[3])
        png = s[:-4] + ".png"
        render(png, snap.pop("grid"), traj, view=view, outline=outline, **snap)
        pngs.append(png)
    if pngs:
        import imageio.v2 as imageio
        with imageio.get_writer(os.path.join(run, "path_progress.gif"), mode="I", duration=600) as gif:   # ms per frame (imageio 2.37 pillow writer)
            for fp in gif_frames(pngs):
                gif.append_data(imageio.imread(fp))
    print(f"redrew {len(pngs)} frame(s) in {run}")


if __name__ == "__main__":
    main()
