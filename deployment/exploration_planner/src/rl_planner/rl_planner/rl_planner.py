#!/usr/bin/env python
# -*- coding: utf-8 -*-
import warnings
warnings.simplefilter("ignore", UserWarning)

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
import numpy as np
from numpy import pad
import torch
import os
import time
import traceback
import json
from ament_index_python.packages import get_package_share_directory
from std_msgs.msg import Float32, Header, String
from nav_msgs.msg import OccupancyGrid, Odometry
from geometry_msgs.msg import Point, PointStamped
from visualization_msgs.msg import Marker
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from .agent import Agent
from .model import PolicyNet
from .node_manager import NodeManager
from .waypoint_commit import WaypointCommitment
from .waypoint_wait import WaypointWait
from .frontier_fallback import FrontierFallback
from .stagnation import StagnationMonitor
from .stale_frontier import StaleFrontierFilter
from .revisit_frontier import RevisitFrontierFilter
from .reachable_frontier import ReachableFrontierFilter
from .utils import *
from . import parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy


class Runner(Node):
    def __init__(self):
        super().__init__('rl_planner')
        self.map_info = None
        self.device = 'cpu'
        self.step = 0

        self.declare_parameter('publish_graph', True)
        self.publish_graph = self.get_parameter('publish_graph').value
        
        self.declare_parameter('map_resolution', parameter.CELL_SIZE)
        parameter.CELL_SIZE = self.get_parameter('map_resolution').value
        
        self.declare_parameter('map_free_value', parameter.FREE)
        parameter.FREE = self.get_parameter('map_free_value').value
        
        self.declare_parameter('map_occupied_value', parameter.OCCUPIED)
        parameter.OCCUPIED = self.get_parameter('map_occupied_value').value
        
        self.declare_parameter('map_unknown_value', parameter.UNKNOWN)
        parameter.UNKNOWN = self.get_parameter('map_unknown_value').value
        
        self.declare_parameter('sensor_range', parameter.SENSOR_RANGE)
        parameter.SENSOR_RANGE = self.get_parameter('sensor_range').value
        
        self.declare_parameter('utility_range_factor', 0.5)
        utility_range_factor = self.get_parameter('utility_range_factor').value
        parameter.UTILITY_RANGE = utility_range_factor * parameter.SENSOR_RANGE
        
        self.declare_parameter('min_utility', parameter.MIN_UTILITY)
        parameter.MIN_UTILITY = self.get_parameter('min_utility').value
        
        self.declare_parameter('frontier_downsample_factor', 1)
        frontier_downsample_factor = self.get_parameter('frontier_downsample_factor').value
        parameter.FRONTIER_CELL_SIZE = frontier_downsample_factor * parameter.CELL_SIZE
        
        self.declare_parameter('node_resolution', parameter.NODE_RESOLUTION)
        parameter.NODE_RESOLUTION = self.get_parameter('node_resolution').value
        
        self.declare_parameter('frontier_cluster_range', parameter.CLUSTER_RANGE)
        parameter.CLUSTER_RANGE = self.get_parameter('frontier_cluster_range').value
        
        self.declare_parameter('next_waypoint_threshold', parameter.THR_NEXT_WAYPOINT)
        parameter.THR_NEXT_WAYPOINT = self.get_parameter('next_waypoint_threshold').value
        
        self.declare_parameter('hard_update_threshold', parameter.THR_GRAPH_HARD_UPDATE)
        parameter.THR_GRAPH_HARD_UPDATE = self.get_parameter('hard_update_threshold').value
        
        self.declare_parameter('waypoint_threshold', parameter.THR_TO_WAYPOINT)
        parameter.THR_TO_WAYPOINT = self.get_parameter('waypoint_threshold').value
        
        self.declare_parameter('avoid_waypoint_oscillation', parameter.AVOID_OSCILLATION)
        parameter.AVOID_OSCILLATION = self.get_parameter('avoid_waypoint_oscillation').value
        
        self.declare_parameter('enable_save_mode', parameter.ENABLE_SAVE_MODE)
        parameter.ENABLE_SAVE_MODE = self.get_parameter('enable_save_mode').value
        
        self.declare_parameter('enable_dstarlite', parameter.ENABLE_DSTARLITE)
        parameter.ENABLE_DSTARLITE = self.get_parameter('enable_dstarlite').value
        
        self.declare_parameter('replanning_frequency', 2.5)
        frequency = self.get_parameter('replanning_frequency').value

        # utility normalisation range (0 -> UTILITY_RANGE, upstream). Set to the training SENSOR_RANGE
        # when running a checkpoint trained with the large-scale repo (see interface launch / guide).
        self.declare_parameter('utility_norm_range', 0.0)
        parameter.UTILITY_NORM_RANGE = self.get_parameter('utility_norm_range').value or None

        # before declaring 'Exploration Completed', re-score nodes with threshold 0 while frontiers remain
        self.declare_parameter('relax_min_utility', True)
        self.relax_min_utility = self.get_parameter('relax_min_utility').value

        # nodes of non-free lattice points snap to a free cell in their lattice cell (parameter.SNAP_NODES)
        self.declare_parameter('snap_nodes', True)
        parameter.SNAP_NODES = self.get_parameter('snap_nodes').value

        self.declare_parameter('blocked_ttl_replans', parameter.BLOCKED_TTL)
        parameter.BLOCKED_TTL = self.get_parameter('blocked_ttl_replans').value

        # waypoint commitment (waypoint_commit.py): no turning back before the waypoint is reached
        self.declare_parameter('commit_waypoint', False)
        self.declare_parameter('commit_max_turn_deg', 90.0)
        self.declare_parameter('commit_max_hold_s', 30.0)
        self.commit = None
        if self.get_parameter('commit_waypoint').value:
            self.commit = WaypointCommitment(reach_dist=parameter.THR_TO_WAYPOINT,
                                             max_turn_deg=self.get_parameter('commit_max_turn_deg').value,
                                             max_hold_s=self.get_parameter('commit_max_hold_s').value)
        # holding a waypoint (save mode, oscillation hold) ends on reach, a navigator 'reached' event for it,
        # or no progress (waypoint_wait.py); without the last two the planner could wait forever
        self.wait = WaypointWait(reach_m=parameter.THR_TO_WAYPOINT)

        # unresolvable frontiers (stale_frontier.py): a frontier voxel in view within stale_frontier_dist
        # (0 -> 0.5 * sensor_range) for stale_frontier_s of sim time without resolving is ignored; 0 = off
        self.declare_parameter('stale_frontier_s', 0.0)
        self.declare_parameter('stale_frontier_dist', 0.0)
        self.stale_frontier_s = self.get_parameter('stale_frontier_s').value
        self.stale_frontier_dist = self.get_parameter('stale_frontier_dist').value or 0.5 * parameter.SENSOR_RANGE
        # revisited frontiers (revisit_frontier.py): a frontier voxel the robot came within
        # frontier_revisit_radius of, in line of sight, frontier_revisit_n separate times without it resolving
        # is ignored; 0 = off. stale_frontier_s > 0 takes its place (one frontier filter at a time)
        self.declare_parameter('frontier_revisit_n', 3)
        self.declare_parameter('frontier_revisit_radius', 2.0)
        self.revisit_n = self.get_parameter('frontier_revisit_n').value if self.stale_frontier_s <= 0 else 0
        self.revisit_radius = self.get_parameter('frontier_revisit_radius').value
        # reachable frontiers (reachable_frontier.py): each step, frontiers farther than 1.6 m from the free space
        # the robot can reach with robot_radius clearance are ignored (see-through fans behind narrow gaps)
        self.declare_parameter('frontier_reachable', False)
        self.reachable = self.get_parameter('frontier_reachable').value

        # before declaring 'Exploration Completed', go to the nearest reachable frontier that no graph node
        # sees (frontier_fallback.py); robot_radius = goal clearance, as in the sub-goal splitter's grid
        self.declare_parameter('frontier_fallback', True)
        self.declare_parameter('robot_radius', 0.35)
        self.fallback = None
        if self.get_parameter('frontier_fallback').value:
            self.fallback = FrontierFallback(robot_radius=self.get_parameter('robot_radius').value,
                                             support_radius=parameter.NODE_RESOLUTION,
                                             min_support=parameter.MIN_UTILITY + 1,
                                             frontier_cell=parameter.FRONTIER_CELL_SIZE)
        self.fallback_active = False   # the current save-mode waypoints lead to a fallback goal
        # fallback goals are sent as waypoints at most fallback_step_m apart in line of sight of each other
        # (the sub-goal splitter's spacing), so they also work when the navigator drives straight at them
        self.declare_parameter('fallback_step_m', 3.2)
        self.fallback_step = self.get_parameter('fallback_step_m').value
        # stagnation (stagnation.py): the known map area grew by less than stall_min_growth of itself over
        # the last stall_window_s of sim time -> frontier fallback trips until it grows again; 0 = off.
        # Only for a policy that is stuck: 300 s is above the longest stall the policy got out of by itself
        # in the campaign 26-28 runs (tunnel_bounded, 256 s); healthy runs stalled <= 68 s
        self.declare_parameter('stall_window_s', 300.0)
        self.declare_parameter('stall_min_growth', 0.01)
        self.stagnation = StagnationMonitor(window_s=self.get_parameter('stall_window_s').value,
                                            min_growth=self.get_parameter('stall_min_growth').value)

        # a planning step that raises is logged (with traceback) and skipped, the next one replans from scratch;
        # after max_step_failures failed steps in a row the node exits (then the launch shuts down and run.sh
        # ends the run as failed). Before this, one exception ended the node and the robot stood still for the
        # rest of the run: indoor_fullmap spawn3 (2026-12-23), 'NoneType' object has no attribute 'data' at
        # ~966 s sim, then 2630 s sim of nothing until the sim budget ran out
        self.declare_parameter('max_step_failures', 25)
        self.max_step_failures = int(self.get_parameter('max_step_failures').value)
        self.step_failures = 0   # failed planning steps since the last one that completed

        self.declare_parameter('model_file', 'checkpoint.pth')

        # derived values must follow the ROS parameters (parameter.py computes them from defaults)
        parameter.UPDATING_MAP_SIZE = 4 * parameter.SENSOR_RANGE + 4 * parameter.NODE_RESOLUTION
        self.get_logger().info(
            f"node_res {parameter.NODE_RESOLUTION}, sensor_range {parameter.SENSOR_RANGE}, "
            f"utility_range {parameter.UTILITY_RANGE}, utility_norm {parameter.UTILITY_NORM_RANGE or parameter.UTILITY_RANGE}, "
            f"frontier_cell {parameter.FRONTIER_CELL_SIZE}, updating_map {parameter.UPDATING_MAP_SIZE}, "
            f"waypoint commitment {'on' if self.commit else 'off'}, "
            f"relax min_utility {'on' if self.relax_min_utility else 'off'}, "
            f"snap nodes {'on' if parameter.SNAP_NODES else 'off'}, "
            f"frontier fallback {'on' if self.fallback else 'off'}, "
            f"stall fallback {f'area < +{100 * self.stagnation.min_growth:g}% in {self.stagnation.window_s:g}s' if self.fallback and self.stagnation.enabled else 'off'}, "
            f"stale frontiers {f'{self.stale_frontier_s:g}s within {self.stale_frontier_dist:g}m' if self.stale_frontier_s > 0 else 'off'}, "
            f"revisited frontiers {f'dropped after {self.revisit_n} visits within {self.revisit_radius:g}m' if self.revisit_n > 0 else 'off'}, "
            f"reachable frontiers only {'on' if self.reachable else 'off'}")

        self.model_file = self.get_parameter('model_file').value

        self.robot_location = None
        self.robot_cell = None
        self.robot = None
        self.start = None
        self.next_waypoint_list = []
        self.history_waypoint_list = []
        self.next_waypoint = None
        self.done = False
        self.save_mode = False
        # debug: RL_PLANNER_DUMP_DIR=<dir> saves the planning state every 10 s sim (map, frontiers, node utilities)
        self.dump_dir = os.environ.get('RL_PLANNER_DUMP_DIR', '')
        # RL_PLANNER_DONE_DUMP_DIR=<dir>: one state dump at 'Exploration Completed' only (run.sh: the run dir)
        self.done_dump_dir = os.environ.get('RL_PLANNER_DONE_DUMP_DIR', '')
        self.dump_t = None
        # navigator feedback (interface package): edges the navigator failed on, masked for a while
        self.blocked = {}  # edge_key -> last replan step at which it is still masked
        self.waypoint_origin = {}  # (x, y) waypoint -> graph node it was planned from

        qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT
        )
        
        self.map_sub = self.create_subscription(
            OccupancyGrid,
            '/projected_map',
            self.get_map_callback,
            qos_profile=qos
        )
        self.loc_sub = self.create_subscription(
            Odometry,
            '/state_estimation',
            self.get_loc_callback,
            qos_profile=qos
        )
        
        self.outcome_sub = self.create_subscription(String, '/waypoint_outcome', self.waypoint_outcome_callback, 10)

        self.waypoint_pub = self.create_publisher(PointStamped, '/way_point', 10)
        self.run_time_pub = self.create_publisher(Float32, '/runtime', 10)
        self.edge_pub = self.create_publisher(Marker, '/edge', 10)
        self.node_pub = self.create_publisher(PointCloud2, '/node', 10)
        self.frontier_pub = self.create_publisher(PointCloud2, '/frontier', 10)
        
        self.init_agent()
        if self.stale_frontier_s > 0:
            self.robot.set_frontier_filter(StaleFrontierFilter(
                cell=parameter.FRONTIER_CELL_SIZE, near_dist=self.stale_frontier_dist,
                max_exposure_s=self.stale_frontier_s))
        elif self.revisit_n > 0:
            self.robot.set_frontier_filter(RevisitFrontierFilter(
                cell=parameter.FRONTIER_CELL_SIZE, radius=self.revisit_radius, max_visits=self.revisit_n))
        if self.reachable:
            self.robot.set_frontier_filter(ReachableFrontierFilter(
                inner=self.robot.frontier_filter, robot_radius=self.get_parameter('robot_radius').value))
        
        self.timer = self.create_timer(1.0 / frequency, self.run)
        
        self.get_logger().info("Waiting for map and location data...")
        while rclpy.ok():
            try:
                rclpy.spin_once(self, timeout_sec=0.1)
            except ExternalShutdownException:
                raise
            except Exception:
                if not self._step_failed():
                    raise

        self.get_logger().info("RL Planner initialized")

    def _step_failed(self) -> bool:
        """A callback raised (called from the except block): log it, drop the pending plan so the next step
        replans from the current state. False once max_step_failures steps in a row have failed."""
        self.step_failures += 1
        self.get_logger().error(f"planning step failed ({self.step_failures} in a row, limit "
                                f"{self.max_step_failures}):\n{traceback.format_exc()}")
        if self.step_failures >= self.max_step_failures:
            return False
        try:
            self._end_fallback(reached=False, give_up=False)
        except Exception:
            self.fallback_active = False
        self.next_waypoint_list = []
        self.history_waypoint_list = []
        self.save_mode = False
        if self.commit is not None:
            self.commit.reset()
        return True

    def run(self):
        """One planning step (timer; also right after a navigator failure)."""
        self._plan_step()
        self.step_failures = 0

    def _plan_step(self):
        if self.map_info is None or self.robot_location is None:
            return 
        t1 = time.time()
        if self.done:
            return
        robot_xy = np.array(self.robot_location, dtype=float)   # odometry, before any snapping below

        if self.save_mode:
            if self.commit is not None:
                self.commit.reset()
            now = self.get_clock().now().nanoseconds * 1e-9
            self.wait.hold(self.next_waypoint, now)
            held = self.wait.status(self.robot_location, now)
            if held is None:
                return
            if held == "stalled":
                self.get_logger().warning(f"save mode: no progress towards ({self.next_waypoint[0]:.1f}, "
                                          f"{self.next_waypoint[1]:.1f}) for {self.wait.stall_s:g}s; back to RL")
                self.save_mode = False
                self.next_waypoint_list = []
                self._end_fallback(reached=False)
            else:
                if held == "navigator_reached":
                    self.get_logger().info(f"save mode: navigator done near ({self.next_waypoint[0]:.1f}, "
                                           f"{self.next_waypoint[1]:.1f}); next")
                if len(self.next_waypoint_list) > 0:
                    next_waypoint = self.next_waypoint_list.pop(0)
                    # (a fallback route is already spaced and in line of sight: no skipping ahead along it)
                    while (not self.fallback_active and
                           not check_collision(self.robot_location, np.array(next_waypoint), self.map_info) and 
                           np.linalg.norm(self.robot_location - np.array(next_waypoint)) < (parameter.THR_NEXT_WAYPOINT + parameter.NODE_RESOLUTION) and 
                           len(self.next_waypoint_list) > 0):
                        next_waypoint = self.next_waypoint_list.pop(0)
                    
                    self._remember_origin(next_waypoint, self.next_waypoint)
                    self.next_waypoint = next_waypoint
                    self.wait.hold(self.next_waypoint, now)
                    self.history_waypoint_list.append((self.next_waypoint[0], self.next_waypoint[1]))
                    
                    waypoint_msg = self.waypoint_wrapper(self.next_waypoint)
                    self.waypoint_pub.publish(waypoint_msg)
                    
                    run_time = Float32()
                    run_time.data = time.time() - t1
                    self.run_time_pub.publish(run_time)
                    return
                else:
                    self.save_mode = False
                    self._end_fallback(reached=True)
                    self.get_logger().warning("Switch back to RL")

        if parameter.AVOID_OSCILLATION and len(self.history_waypoint_list) > 4:
            if (self.history_waypoint_list[-1] == self.history_waypoint_list[-3] and 
                self.history_waypoint_list[-2] == self.history_waypoint_list[-4]):
                self.next_waypoint_list = []
                now = self.get_clock().now().nanoseconds * 1e-9
                self.wait.hold(self.next_waypoint, now)
                if self.wait.status(self.robot_location, now) is None:
                    return

        if len(self.next_waypoint_list) > 0:
            if np.linalg.norm(self.next_waypoint - self.robot_location) > parameter.THR_TO_WAYPOINT:
                pass
            else:
                self.robot_location = self.next_waypoint
                self._remember_origin(self.next_waypoint_list[0], self.next_waypoint)
                self.next_waypoint = self.next_waypoint_list.pop(0)
                waypoint_msg = self.waypoint_wrapper(self.next_waypoint)
                self.waypoint_pub.publish(waypoint_msg)
        
        self.next_waypoint_list = []
        self.get_logger().debug(f"Robot location at {self.robot_location}")

        self.robot.node_manager.check_valid_node(self.robot_location, self.map_info)

        robot_node_location = self.robot_location
        if self.robot_location[0] != self.start[0] or self.robot_location[1] != self.start[1]:
            if len(self.robot.node_manager.nodes_dict) == 0:
                robot_node_location = self.start
            else:
                nearest_node = self.robot.node_manager.nodes_dict.nearest_neighbors(
                    self.robot_location.tolist(), 1)[0]
                node_coords = nearest_node.data.coords
                robot_node_location = node_coords

        ff = self.robot.frontier_filter
        n_stale = len(ff.stale) if ff is not None else 0
        self.robot.observer = (robot_xy, self.get_clock().now().nanoseconds * 1e-9)
        self.robot.update_planning_state(self.map_info, robot_node_location)
        if self.dump_dir:
            self._dump_state(robot_xy)
        if ff is not None and len(ff.stale) > n_stale:
            why = (f"visited {self.revisit_n} times" if isinstance(getattr(ff, 'inner', ff), RevisitFrontierFilter)
                   else f"in view for {self.stale_frontier_s:g}s")
            self.get_logger().info(f"{len(ff.stale) - n_stale} frontier voxel(s) {why} without resolving near "
                                   f"({robot_xy[0]:.1f}, {robot_xy[1]:.1f}); ignored ({len(ff.stale)} in total)")

        if sum(self.robot.key_utility) == 0 and self.relax_min_utility and self.robot.relax_utility(0):
            self.get_logger().info("no node sees enough frontier cells (narrow passage?); "
                                   "re-scored with threshold 0", throttle_duration_sec=10.0)
        if sum(self.robot.key_utility) == 0 and self._start_fallback(robot_xy):
            return
        if sum(self.robot.key_utility) > 0 and self._stalled():
            if self._start_fallback(robot_xy, stalled=True):
                return
            self.stagnation.rearm()   # nothing to go to: let the policy work for another full window
        if sum(self.robot.key_utility) == 0:
            self.get_logger().info("\033[92mExploration Completed\033[0m")
            if self.dump_dir or self.done_dump_dir:
                self._dump_state(robot_xy, force=True, out=self.dump_dir or self.done_dump_dir)
            self.done = True
            run_time = Float32()
            run_time.data = 0.0
            self.run_time_pub.publish(run_time)
            return

        t2 = time.time()
        observation = self.robot.get_observation(self.robot_location, self.active_blocked_edges())
        t3 = time.time()

        next_location, next_node_index = self.robot.select_next_waypoint(observation)

        self.next_waypoint_list.append(next_location)

        if self.robot.node_manager.nodes_dict.find(next_location.tolist()).data.utility == 0:
            next_observation = self.robot.get_next_observation(next_node_index, observation)
            next_next_location, _ = self.robot.select_next_waypoint(next_observation)

            if np.linalg.norm(next_location - self.robot_location) < parameter.NODE_RESOLUTION:
                self.next_waypoint_list = []

            self.next_waypoint_list.append(next_next_location)

        t4 = time.time()
        self.get_logger().debug(f"Next waypoint at {next_location}")
        self.get_logger().debug(f"Update planning state using {t2-t1:.4f}s")
        self.get_logger().debug(f"Prepare tensor input using {t3-t2:.4f}s")
        self.get_logger().debug(f"Neural network inference using {t4-t3:.4f}s")

        if self.commit is not None:
            proposal = np.asarray(self.next_waypoint_list[0], dtype=float)
            chosen = self.commit.choose(proposal, robot_xy, self.get_clock().now().nanoseconds * 1e-9,
                                        self._is_graph_node)
            if not np.allclose(chosen, proposal):
                self.next_waypoint_list = [chosen.copy()]   # the look-ahead belonged to the rejected proposal
                if self.commit.rejected == 1:
                    self.get_logger().info(f"keeping waypoint ({chosen[0]:.1f}, {chosen[1]:.1f}): policy turned "
                                           f"back to ({proposal[0]:.1f}, {proposal[1]:.1f}) before reaching it")

        # loop history = what is actually sent (after commitment), not every raw proposal
        first = (float(self.next_waypoint_list[0][0]), float(self.next_waypoint_list[0][1]))
        if not self.history_waypoint_list or first != self.history_waypoint_list[-1]:
            self.history_waypoint_list.append(first)

        if parameter.ENABLE_SAVE_MODE:
            if self.detect_waypoint_loop():
                self.next_waypoint_list = self.robot.node_manager.path_to_nearest_frontier
                self.save_mode = True
                if self.commit is not None:
                    self.commit.reset()
                self.get_logger().warning("Switch to save mode")

        self.next_waypoint = self.next_waypoint_list.pop(0)
        self.wait.hold(self.next_waypoint, self.get_clock().now().nanoseconds * 1e-9)
        self._remember_origin(self.next_waypoint, robot_node_location)
        if len(self.next_waypoint_list) > 0:
            self._remember_origin(self.next_waypoint_list[0], self.next_waypoint)
        waypoint_msg = self.waypoint_wrapper(self.next_waypoint)

        run_time = Float32()
        run_time.data = t4 - t1

        self.run_time_pub.publish(run_time)
        self.waypoint_pub.publish(waypoint_msg)

        self.step += 1
        if self.publish_graph:
            self.visualize_graph()

    def _current_frontiers(self):
        frontiers = get_frontier_in_map(self.map_info)
        if self.robot.frontier_filter is not None:
            frontiers = self.robot.frontier_filter.filter(frontiers)
        return frontiers

    def _stalled(self) -> bool:
        """Record the known map area; True if it has stopped growing (stagnation.py)."""
        if self.fallback is None or not self.stagnation.enabled:
            return False
        m = self.map_info
        known_m2 = float((m.map != parameter.UNKNOWN).sum()) * m.cell_size ** 2
        return self.stagnation.stalled(self.get_clock().now().nanoseconds * 1e-9, known_m2)

    def _start_fallback(self, robot_xy, stalled=False) -> bool:
        """No graph node sees a frontier (or exploration has stalled): if the map still has a reachable
        frontier, send the robot next to it (save-mode waypoints along the path) instead of stopping or
        letting the policy go on. True if a goal was sent."""
        if self.fallback is None:
            return False
        m = self.map_info
        # candidates: the frontiers the planner uses (after its filters); support: every frontier of the map
        hit = self.fallback.target(m.map, m.map_origin_x, m.map_origin_y, m.cell_size, robot_xy,
                                   self._current_frontiers(), free=parameter.FREE,
                                   support_from=get_frontier_in_map(m))
        if hit is None:
            return False
        goal, frontier, dist = hit
        route = [np.around(np.asarray(p, dtype=float), 1) for p in self.fallback.route(self.fallback_step)]
        if not route:
            route = [np.around(np.asarray(goal, dtype=float), 1)]
        why = (f"exploration stalled (known area +{self.stagnation.growth:.0f} m2 in the last "
               f"{self.stagnation.window_s:g}s)" if stalled else "no graph node sees a frontier")
        self.get_logger().info(f"{why}; going to the nearest reachable frontier ({frontier[0]:.1f}, "
                               f"{frontier[1]:.1f}), {dist:.1f} m away through known free space: goal "
                               f"({goal[0]:.1f}, {goal[1]:.1f}) via {len(route)} waypoint(s)")
        now = self.get_clock().now().nanoseconds * 1e-9
        self.next_waypoint_list = route[1:]
        self.save_mode = True
        self.fallback_active = True
        if self.commit is not None:
            self.commit.reset()
        self.next_waypoint = route[0]
        self.wait.hold(self.next_waypoint, now)
        self.history_waypoint_list.append((float(self.next_waypoint[0]), float(self.next_waypoint[1])))
        # no /runtime here: 0.0 on /runtime is the completion signal (interface/run_logger_node.py)
        self.waypoint_pub.publish(self.waypoint_wrapper(self.next_waypoint))
        return True

    def _end_fallback(self, reached: bool, give_up: bool = True):
        """A fallback goal is done (reached, or not: stalled, navigator failure): the frontier voxels around it
        are not chosen again (frontier_fallback.py). give_up=False: the trip ended for a reason unrelated to the
        target (a fall, a planning error), so it stays a candidate. While the robot lies fallen every waypoint
        comes back 'fell' at once; giving up on each would burn one frontier per replan (indoor_fullmap spawn3:
        six in 2 s, among them the only door to the unexplored wing)."""
        if not self.fallback_active:
            return
        self.fallback_active = False
        if reached:
            self.fallback.finish()
        elif give_up:
            self.fallback.abandon()
        else:
            self.fallback.cancel()

    def _dump_state(self, robot_xy, force=False, out=None):
        out = out or self.dump_dir
        t = self.get_clock().now().nanoseconds * 1e-9
        if not force and self.dump_t is not None and t - self.dump_t < 10.0:
            return
        self.dump_t = t
        try:
            os.makedirs(out, exist_ok=True)
            m = self.map_info
            raw = np.array(list(get_frontier_in_map(m)), dtype=np.float32).reshape(-1, 2)
            ff = self.robot.frontier_filter
            coords, util, pairs = [], [], []
            for node in self.robot.node_manager.nodes_dict.__iter__():
                d = node.data
                coords.append(d.coords)
                util.append(d.utility)
                for f in d.observable_frontiers:
                    pairs.append((len(coords) - 1, f[0], f[1]))
            exp = ff.exposure if ff is not None else {}
            np.savez_compressed(
                os.path.join(out, f'state_{t:08.1f}.npz'),
                t=t, robot=np.asarray(robot_xy, float), waypoint=np.asarray(self.next_waypoint, float)
                if self.next_waypoint is not None else np.zeros(2),
                map=m.map.astype(np.int8), origin=np.array([m.map_origin_x, m.map_origin_y]), cell=m.cell_size,
                frontier_raw=raw, frontier_used=np.array(list(self.robot.frontier), dtype=np.float32).reshape(-1, 2),
                node_coords=np.array(coords, dtype=np.float32).reshape(-1, 2), node_utility=np.array(util),
                node_frontier=np.array(pairs, dtype=np.float32).reshape(-1, 3),
                key_coords=np.asarray(self.robot.key_node_coords, dtype=np.float32).reshape(-1, 2),
                key_utility=np.asarray(self.robot.key_utility).reshape(-1),
                exposure=np.array([(k[0], k[1], v) for k, v in exp.items()], dtype=np.float32).reshape(-1, 3),
                stale=np.array(sorted(ff.stale) if ff is not None else [], dtype=np.int32).reshape(-1, 2))
        except Exception as e:  # debug only: never stop the planner
            self.get_logger().warning(f"state dump failed: {e}", throttle_duration_sec=30.0)

    def _is_graph_node(self, waypoint) -> bool:
        return self.robot.node_manager.nodes_dict.find([float(waypoint[0]), float(waypoint[1])]) is not None

    def _remember_origin(self, waypoint, origin):
        if waypoint is None or origin is None:
            return
        key = (round(float(waypoint[0]), 1), round(float(waypoint[1]), 1))
        self.waypoint_origin[key] = (round(float(origin[0]), 1), round(float(origin[1]), 1))
        if len(self.waypoint_origin) > 500:  # bounded memory
            self.waypoint_origin.pop(next(iter(self.waypoint_origin)))

    def active_blocked_edges(self):
        return {e for e, until in self.blocked.items() if until >= self.step}

    def waypoint_outcome_callback(self, msg):
        """Navigator outcome for a whole waypoint (from interface/subgoal_splitter_node).

        blocked / timeout / fell: mask the graph edge(s) leading to that waypoint for BLOCKED_TTL
        replans (same rule as the 2D training env) and replan immediately.
        """
        try:
            ev = json.loads(msg.data)
        except ValueError:
            self.get_logger().warning(f"bad /waypoint_outcome: {msg.data}")
            return
        if ev.get("outcome") == "reached" and "waypoint" in ev:
            self.wait.on_navigator_reached(ev["waypoint"])
            return
        if ev.get("outcome") not in ("blocked", "timeout", "fell"):
            return
        wp = (round(float(ev["waypoint"][0]), 1), round(float(ev["waypoint"][1]), 1))
        origins = set()
        if wp in self.waypoint_origin:
            origins.add(self.waypoint_origin[wp])
        if self.robot_location is not None and len(self.robot.node_manager.nodes_dict) > 0:
            nearest = self.robot.node_manager.nodes_dict.nearest_neighbors(self.robot_location.tolist(), 1)[0]
            origins.add((round(float(nearest.data.coords[0]), 1), round(float(nearest.data.coords[1]), 1)))
        for origin in origins:
            if origin != wp:
                self.blocked[edge_key(origin, wp)] = self.step + parameter.BLOCKED_TTL
        self.get_logger().warning(f"navigator {ev['outcome']} towards {wp}; masking {len(origins)} edge(s), replanning")
        self._end_fallback(reached=False, give_up=ev["outcome"] != "fell")
        # drop pending waypoints and loop-avoidance history, then replan now (not at the next tick)
        self.next_waypoint_list = []
        self.history_waypoint_list = []
        self.save_mode = False
        if self.commit is not None:
            self.commit.reset()
        if self.next_waypoint is not None and self.robot_location is not None:
            self.next_waypoint = np.array(self.robot_location, dtype=float)
        self.run()

    def get_map_callback(self, msg):
        t1 = time.time()
        delta = msg.info.resolution
        map_origin_x = msg.info.origin.position.x
        map_origin_y = msg.info.origin.position.y
        
        map_width = msg.info.width
        map_height = msg.info.height
        ros_map = np.array(np.array(msg.data).reshape(map_height, map_width).astype(np.int8))

        # padding the map with unknown area to avoid a frontier calculation issue
        pad_size = int(parameter.NODE_RESOLUTION // parameter.CELL_SIZE + 1)
        processed_map = pad(ros_map, ((pad_size, pad_size), (pad_size, pad_size)), 'constant', constant_values=parameter.UNKNOWN)
        map_origin_x -= delta * pad_size
        map_origin_y -= delta * pad_size
        robot_belief_map = processed_map

        self.map_info = MapInfo(robot_belief_map, map_origin_x, map_origin_y, delta)
        t2 = time.time()
        # print("process map using {}".format(t2 - t1))

    def get_loc_callback(self, msg):
        if self.map_info is None:
            return
        self.robot_location = np.around(np.array([msg.pose.pose.position.x, msg.pose.pose.position.y]), 1)
        if self.start is None:

            x = np.array([(self.robot_location[0] // parameter.NODE_RESOLUTION) * parameter.NODE_RESOLUTION, (self.robot_location[0] // parameter.NODE_RESOLUTION + 1) * parameter.NODE_RESOLUTION])
            y = np.array([(self.robot_location[1] // parameter.NODE_RESOLUTION) * parameter.NODE_RESOLUTION, (self.robot_location[1] // parameter.NODE_RESOLUTION + 1) * parameter.NODE_RESOLUTION])
            t1, t2 = np.meshgrid(x, y)
            candidate_starts = np.vstack([t1.T.ravel(), t2.T.ravel()]).T
            dis_robot = np.linalg.norm(candidate_starts - self.robot_location, axis=1)
            sorted_candidate_starts = candidate_starts[np.argsort(dis_robot)]

            for start in sorted_candidate_starts:
                if is_free(start, self.map_info):
                    self.start = start
                    break
            if self.start is None:
                # no free lattice corner around the robot (spawn in a corridor narrower than the lattice):
                # start the graph at the robot itself, which is free by definition
                self.start = self.robot_location.copy()
                self.get_logger().warning(f"no free lattice point around {self.robot_location.tolist()}; "
                                          f"graph starts at the robot")

            self.start = np.around(self.start, 1)
            self.robot.node_manager = NodeManager(self.start)
            print("initialize quad tree at", self.start)
            print("initialize robot location at", self.robot_location)
        self.robot_cell = get_cell_position_from_coords(self.robot_location, self.map_info)

    def waypoint_wrapper(self, loc):
        way_point = PointStamped()
        way_point.header.frame_id = "map"
        way_point.header.stamp = self.get_clock().now().to_msg()
        way_point.point.x = loc[0]
        way_point.point.y = loc[1]
        return way_point

    def init_agent(self):
        policy_net = PolicyNet(parameter.NODE_INPUT_DIM, parameter.EMBEDDING_DIM).to(self.device)
        package_share_dir = get_package_share_directory('rl_planner')
        model_file = os.path.join(package_share_dir, 'model', self.model_file)
        print("launch model from:", model_file)
        
        if not os.path.exists(model_file):
            self.get_logger().error(f"Model file not found: {model_file}")
            raise FileNotFoundError(f"Model file not found: {model_file}")
        
        policy_net.load_state_dict(torch.load(model_file, map_location=self.device)['policy_model'])
        self.robot = Agent(policy_net, self.device, self.publish_graph)

    def detect_waypoint_loop(self, max_length=6):
        if len(self.history_waypoint_list) < max_length:
            return False

        waypoint_list_to_check = self.history_waypoint_list[-max_length:]
        loop =[]
        for i, waypoint in enumerate(waypoint_list_to_check[:-1]):
            if waypoint == waypoint_list_to_check[-1]:
                loop = waypoint_list_to_check[i:]

        if loop:
            loop_length = len(loop)
            if len(self.history_waypoint_list) < 2 * loop_length + 1:
                return False
            waypoint_list_to_check2 = self.history_waypoint_list[-max_length-loop_length+1:-loop_length+1]
            # print("length check", waypoint_list_to_check2, loop)
            loop2 = []
            for i, waypoint in enumerate(waypoint_list_to_check2[:-1]):
                if waypoint == waypoint_list_to_check2[-1]:
                    loop2 = waypoint_list_to_check2[i:]
                    break
            if loop2:
                return True
            else:
                return False

    def visualize_graph(self):
        # visualize edges
        edges = Marker()
        edges.header.frame_id = 'map'
        edges.header.stamp = self.get_clock().now().to_msg()
        edges.type = Marker.LINE_LIST
        edges.scale.x = 0.1
        edges.color.r = 0.0
        edges.color.g = 0.6
        edges.color.b = 0.0
        edges.color.a = 1.0
        edges.pose.orientation.x = 0.0
        edges.pose.orientation.y = 0.0
        edges.pose.orientation.z = 0.0
        edges.pose.orientation.w = 1.0

        for coords in self.robot.key_node_coords:
            node = self.robot.node_manager.key_node_dict[(coords[0], coords[1])]
            for neighbor_coords in node.neighbor_set:
                start = Point()
                start.x = coords[0]
                start.y = coords[1]
                end_coords = (neighbor_coords - coords) / 2 + coords
                end = Point()
                end.x = end_coords[0]
                end.y = end_coords[1]
                edges.points.append(start)
                edges.points.append(end)

        self.edge_pub.publish(edges)

        # visualize nodes
        nodes = []
        for node_coords, utility in zip(self.robot.key_node_coords, self.robot.key_utility):
            nodes.append((node_coords[0], node_coords[1], 0.0, utility))
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = "map"
        fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1)
        ]
        nodes = point_cloud2.create_cloud(header, fields, nodes)
        self.node_pub.publish(nodes)

        # visualize frontiers
        frontiers = []
        for frontier in self.robot.frontier:
            frontiers.append((frontier[0], frontier[1], 0))
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = "map"
        fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1)
        ]
        frontiers = point_cloud2.create_cloud(header, fields, frontiers)
        self.frontier_pub.publish(frontiers)

def main(args=None):
    rclpy.init(args=args)
    rl_runner = None
    try:
        rl_runner = Runner()
        rclpy.spin(rl_runner)
    except (KeyboardInterrupt, ExternalShutdownException):
        print("Shutting down RL Planner...")
    except Exception as e:
        print(f"Exception in RL Planner: {e!r}")
        traceback.print_exc()
        raise SystemExit(1)   # non-zero: the launch's on_exit shutdown and the log both show a crash
    finally:
        if rl_runner is not None:
            rl_runner.destroy_node()
        rclpy.try_shutdown()   # the launch's SIGINT may already have shut the context down
    
if __name__ == '__main__':
    main()
