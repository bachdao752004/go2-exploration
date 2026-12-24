"""ROS2 node: record and draw a run, like go2_path_viz's path_recorder.

Every `interval_s` wall seconds: frame_NNNN.png (/projected_map, trajectory, explorer waypoint,
REASAN sub-goal + splitter path, graph nodes, frontiers). On shutdown (SIGINT): path_final.png,
path_progress.gif, recorder_summary.json. Each frame also leaves frame_NNNN.npz (map + overlays) for
rerender_frames.py. Continuously: trajectory.csv, er.txt (explored rate
vs. a ground-truth grid `gt`, npz with free/origin_x/origin_y/res, when given) and er_timeline.csv.

Benchmark time is SIM time from the start of exploration = the explorer's first /way_point (bring-up and
planner start-up excluded); er_timeline.csv has it as t_explore (empty before), ./run.sh gazebo stops on
it (GZ_SIM_BUDGET), and recorder_summary.json gets er_milestones() of it (time to ER 50/80/90 %, ER at
60/120/300/600 s).
"""
import csv
import json
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PointStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2

from .recorder_core import Coverage, Trajectory, er_milestones, gif_frames, render, save_snapshot


class PathRecorderNode(Node):
    def __init__(self):
        super().__init__("path_recorder")
        self.outdir = self.declare_parameter("outdir", "results/gazebo/run").value
        gt = self.declare_parameter("gt", "").value
        self.interval = float(self.declare_parameter("interval_s", 20.0).value)
        self.label = self.declare_parameter("label", "Go2 + REASAN + ARiADNE+").value
        os.makedirs(self.outdir, exist_ok=True)

        self.cov = Coverage.from_npz(gt) if gt else None
        # frame view: the bounded region (GT) when there is one, else the map's own extent
        self.view = self.cov.view() if self.cov is not None and self.cov.total else None
        self.outline = self.cov.outline() if self.view is not None else None
        self.traj = Trajectory()
        self.grid = None
        self.waypoint = self.subgoal = None
        self.subgoal_path = self.nodes = self.frontiers = None
        self.frames = []
        self.t0_wall = time.monotonic()
        self.t0_sim = None
        self.t0_explore = None      # sim time of the first explorer waypoint
        self.er_samples = []        # (t_explore, er)

        self._csv = open(os.path.join(self.outdir, "trajectory.csv"), "w", newline="")
        self._csv_w = csv.writer(self._csv)
        self._csv_w.writerow(["t_sim", "t_wall", "x", "y", "dist_total"])
        self._er_csv = open(os.path.join(self.outdir, "er_timeline.csv"), "w", newline="")
        self._er_w = csv.writer(self._er_csv)
        self._er_w.writerow(["t_sim", "t_explore", "t_wall", "er", "travel_m"])

        self.create_subscription(Odometry, "/odom", self._odom, qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid, "/projected_map", self._map, 5)
        self.create_subscription(PointStamped, "/way_point", self._wp, 5)
        self.create_subscription(Point, "/navigation_goal", self._subgoal, 5)
        self.create_subscription(Path, "/subgoal_path", self._subpath, 5)
        self.create_subscription(PointCloud2, "/node", self._nodes, 5)
        self.create_subscription(PointCloud2, "/frontier", self._frontiers, 5)
        # wall-clock frames: Gazebo runs below real time on a laptop, sim time would space them out
        self.create_timer(self.interval, self.save_frame, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f"recording to {self.outdir} every {self.interval:.0f} s"
                               + (f", ground truth {gt} ({self.cov.total} free cells)" if self.cov else ""))

    # ------------------------------------------------------------------ callbacks
    def _sim_now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom(self, msg: Odometry) -> None:
        t_sim = self._sim_now()
        if self.t0_sim is None:
            self.t0_sim = t_sim
        p = msg.pose.pose.position
        t_wall = time.monotonic() - self.t0_wall
        if self.traj.add(t_sim - self.t0_sim, t_wall, p.x, p.y):
            self._csv_w.writerow([f"{t_sim - self.t0_sim:.2f}", f"{t_wall:.2f}", f"{p.x:.3f}", f"{p.y:.3f}",
                                  f"{self.traj.dist:.2f}"])
            self._csv.flush()

    def _map(self, msg: OccupancyGrid) -> None:
        h, w = msg.info.height, msg.info.width
        if h == 0 or w == 0:
            return
        data = np.array(msg.data, dtype=np.int8).reshape(h, w)
        o = msg.info.origin.position
        self.grid = (data, o.x, o.y, msg.info.resolution)
        if self.cov is not None:
            self.cov.update(data, o.x, o.y, msg.info.resolution)
            with open(os.path.join(self.outdir, "er.txt"), "w") as f:
                f.write(f"{self.cov.rate:.4f}\n")
            t_sim = self._sim_now()
            t_explore = t_sim - self.t0_explore if self.t0_explore is not None else None
            if t_explore is not None:
                self.er_samples.append((t_explore, self.cov.rate))
            self._er_w.writerow([f"{t_sim - (self.t0_sim or t_sim):.2f}",
                                 "" if t_explore is None else f"{t_explore:.2f}",
                                 f"{time.monotonic() - self.t0_wall:.2f}", f"{self.cov.rate:.4f}",
                                 f"{self.traj.dist:.2f}"])
            self._er_csv.flush()

    def _wp(self, msg: PointStamped) -> None:
        self.waypoint = (msg.point.x, msg.point.y)
        if self.t0_explore is None:
            self.t0_explore = self._sim_now()
            self.get_logger().info("first explorer waypoint: exploration time starts now")

    def _subgoal(self, msg: Point) -> None:
        self.subgoal = (msg.x, msg.y)

    def _subpath(self, msg: Path) -> None:
        self.subgoal_path = np.array([(ps.pose.position.x, ps.pose.position.y) for ps in msg.poses]).reshape(-1, 2)

    @staticmethod
    def _xy(msg: PointCloud2) -> np.ndarray:
        return np.asarray(point_cloud2.read_points_numpy(msg, field_names=("x", "y"))).reshape(-1, 2)

    def _nodes(self, msg: PointCloud2) -> None:
        self.nodes = self._xy(msg)

    def _frontiers(self, msg: PointCloud2) -> None:
        self.frontiers = self._xy(msg)

    # ------------------------------------------------------------------ output
    def _title(self) -> str:
        wall = time.monotonic() - self.t0_wall
        sim = self.traj.points[-1][0] if self.traj.points else 0.0
        er = f"  |  explored {self.cov.rate * 100:.1f}%" if self.cov is not None else ""
        return (f"{self.label}  |  travel {self.traj.dist:.1f} m{er}\n"
                f"sim {sim / 60:.1f} min  |  wall {wall / 60:.1f} min")

    def _render(self, path: str) -> bool:
        if self.grid is None and len(self.traj.points) < 2:
            return False
        grid = self.grid
        if grid is None:   # no map yet (single-goal test): draw the trajectory on an empty canvas
            xy = self.traj.xy_with_breaks()
            lo, hi = np.nanmin(xy, axis=0) - 3.0, np.nanmax(xy, axis=0) + 3.0
            res = 0.1
            shape = (int((hi[1] - lo[1]) / res) + 1, int((hi[0] - lo[0]) / res) + 1)
            grid = (np.zeros(shape, dtype=np.int8), lo[0], lo[1], res)
        title = self._title()
        overlays = dict(waypoint=self.waypoint, subgoal=self.subgoal, subgoal_path=self.subgoal_path,
                        nodes=self.nodes, frontiers=self.frontiers)
        render(path, grid, self.traj, title=title, view=self.view, outline=self.outline, **overlays)
        if self.grid is not None:
            try:   # frame_NNNN.npz next to the png: lets rerender_frames.py redraw it later
                save_snapshot(path[:-4] + ".npz", self.grid, len(self.traj.points), title, **overlays)
            except Exception as e:
                print(f"[path_recorder] snapshot failed: {e}", flush=True)
        return True

    def save_frame(self) -> None:
        path = os.path.join(self.outdir, f"frame_{len(self.frames):04d}.png")
        if self._render(path):
            self.frames.append(path)

    def finalize(self) -> None:
        final = os.path.join(self.outdir, "path_final.png")
        has_final = self._render(final)
        try:
            import imageio
            frames = gif_frames(self.frames + ([final] if has_final else []))
            if frames:
                with imageio.get_writer(os.path.join(self.outdir, "path_progress.gif"), mode="I", duration=600) as gif:   # ms per frame (imageio 2.37 pillow writer)
                    for fp in frames:
                        gif.append_data(imageio.imread(fp))
        except Exception as e:   # never lose the summary because of the GIF
            print(f"[path_recorder] GIF failed: {e}", flush=True)
        summary = {
            "travel_m": round(self.traj.dist, 2),
            "explored_rate": round(self.cov.rate, 4) if self.cov is not None else None,
            "sim_s": round(self.traj.points[-1][0], 1) if self.traj.points else 0.0,
            "wall_s": round(time.monotonic() - self.t0_wall, 1),
            "frames": len(self.frames),
            "trajectory_points": len(self.traj.points),
        }
        if self.cov is not None:
            summary.update(er_milestones(self.er_samples))
        with open(os.path.join(self.outdir, "recorder_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        self._csv.close()
        self._er_csv.close()
        print(f"[path_recorder] final: {summary}", flush=True)


def main():
    rclpy.init()
    node = PathRecorderNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.finalize()   # plain files + matplotlib, works after the ROS context is gone
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
