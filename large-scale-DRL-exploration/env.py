import os
import matplotlib.pyplot as plt
from skimage import io
from skimage.measure import block_reduce
from copy import deepcopy

from sensor import sensor_work
from utils import *
from nav_outcome import NavOutcomeModel, clearance_map, segment_features, edge_key


def list_map_files(map_dirs):
    """[(path, downsample), ...] sorted per dir, dirs concatenated in the given order.

    map_dirs: list of (directory, downsample). Upstream dungeon maps ('maps') are 0.2 m/cell and
    need downsample 2; CogniPlan maps (250x250) are already 0.4 m/cell -> downsample 1.
    """
    files = []
    for map_dir, downsample in map_dirs:
        names = sorted(n for n in os.listdir(map_dir) if n.endswith('.png'))
        files += [(os.path.join(map_dir, n), downsample) for n in names]
    assert len(files) > 0, f'no maps found in {map_dirs}'
    return files


class Env:
    def __init__(self, episode_index, plot=False, map_dirs=None, map_file=None, nav_model=None, seed=None):
        """map_file: (path, downsample) to load one specific map; otherwise the map is chosen as
        episode_index % len(maps) over map_dirs (default parameter.MAP_DIRS).
        nav_model: None -> follow parameter.NAV_OUTCOME_MODEL; False -> off (teleport);
        a NavOutcomeModel -> use it. seed: RNG seed for navigation outcomes (default episode_index)."""
        self.episode_index = episode_index
        self.plot = plot
        if map_file is None:
            map_files = list_map_files(map_dirs if map_dirs is not None else MAP_DIRS)
            map_file = map_files[episode_index % len(map_files)]
        self.map_path = map_file[0]
        self.ground_truth, self.robot_cell = self.import_ground_truth(*map_file)
        self.ground_truth_size = np.shape(self.ground_truth)  # cell
        self.cell_size = CELL_SIZE  # meter

        self.robot_location = np.array([0.0, 0.0])  # meter

        self.robot_belief = np.ones(self.ground_truth_size) * 127
        self.belief_origin_x = -np.round(self.robot_cell[0] * self.cell_size, 1)   # meter
        self.belief_origin_y = -np.round(self.robot_cell[1] * self.cell_size, 1)  # meter

        self.global_frontiers = set()

        self.sensor_range = SENSOR_RANGE  # meter
        self.travel_dist = 0  # meter
        self.explored_rate = 0

        self.robot_belief = sensor_work(self.robot_cell, self.sensor_range / self.cell_size, self.robot_belief,
                                        self.ground_truth)
        self.old_belief = deepcopy(self.robot_belief)

        self.belief_info = MapInfo(self.robot_belief, self.belief_origin_x, self.belief_origin_y, self.cell_size)

        self.ground_truth_info = MapInfo(self.ground_truth, self.belief_origin_x, self.belief_origin_y, self.cell_size)

        # navigator outcome model (step 5)
        if nav_model is None and NAV_OUTCOME_MODEL:
            nav_model = NavOutcomeModel.from_json(NAV_OUTCOME_JSON) if NAV_OUTCOME_JSON else NavOutcomeModel()
        self.nav_model = nav_model or None
        self.rng = np.random.default_rng(episode_index if seed is None else seed)
        self.step_count = 0
        self.travel_time = 0.0  # s, only meaningful with the outcome model
        self.failed_calls = 0
        self.prev_heading = None
        self.blocked_until = {}  # edge_key -> step index until which the edge stays masked
        self.last_outcome = None  # 'reached' / 'blocked' / None (teleport)
        if self.nav_model is not None:
            self.clearance = clearance_map(self.ground_truth, FREE, self.cell_size)

        if self.plot:
            self.frame_files = []
            self.trajectory_x = [self.robot_location[0]]
            self.trajectory_y = [self.robot_location[1]]

    @staticmethod
    def import_ground_truth(map_path, downsample=2):
        # Map convention (both datasets): 208 = start, >150 free, 50..80 free, rest obstacle.
        # Dungeon PNGs are RGBA -> as_gray gives floats in [0,1]; CogniPlan PNGs are 8-bit gray ->
        # uint8 already in [0,255] (multiplying those by 255 would overflow and scramble values).
        image = io.imread(map_path, as_gray=True)
        if np.issubdtype(image.dtype, np.floating):
            image = image * 255
        ground_truth = np.round(image).astype(int)

        if downsample > 1:
            ground_truth = block_reduce(ground_truth, downsample, np.min)

        robot_cell = np.nonzero(ground_truth == 208)
        robot_cell = np.array([np.array(robot_cell)[1, 10], np.array(robot_cell)[0, 10]])

        ground_truth = (ground_truth > 150) | ((ground_truth <= 80) & (ground_truth >= 50))
        ground_truth = ground_truth * 254 + 1

        return ground_truth, robot_cell

    def update_robot_location(self, robot_location):
        self.robot_location = robot_location
        self.robot_cell = np.array([round((robot_location[0] - self.belief_origin_x) / self.cell_size),
                                    round((robot_location[1] - self.belief_origin_y) / self.cell_size)])
        if self.plot:
            self.trajectory_x.append(self.robot_location[0])
            self.trajectory_y.append(self.robot_location[1])

    def update_robot_belief(self):
        self.robot_belief = sensor_work(self.robot_cell, round(self.sensor_range / self.cell_size), self.robot_belief,
                                        self.ground_truth)

    def calculate_reward(self, dist):
        reward = 0
        reward -= dist / UPDATING_MAP_SIZE * 5
        
        global_frontiers = get_frontier_in_map(self.belief_info)
        if len(global_frontiers) == 0:
            delta_num = len(self.global_frontiers)
        else:
            observed_frontiers = self.global_frontiers - global_frontiers
            delta_num = len(observed_frontiers)

        reward += delta_num / (SENSOR_RANGE * 3.14 // FRONTIER_CELL_SIZE)

        self.global_frontiers = global_frontiers
        self.old_belief = deepcopy(self.robot_belief)

        return reward

    def evaluate_exploration_rate(self):
        self.explored_rate = np.sum(self.robot_belief == 255) / np.sum(self.ground_truth == 255)

    def step(self, next_waypoint):
        if self.nav_model is None:  # upstream: teleport, navigation always succeeds
            dist = np.linalg.norm(self.robot_location - next_waypoint)
            self.update_robot_location(next_waypoint)
            self.update_robot_belief()

            self.travel_dist += dist
            self.evaluate_exploration_rate()

            reward = self.calculate_reward(dist)
            self.step_count += 1
            return reward
        return self.step_with_navigator(next_waypoint)

    def step_with_navigator(self, next_waypoint):
        """Execute one hop with the navigator outcome model.

        reached: move to next_waypoint, cost = predicted travel time.
        blocked: the robot drives part of the way (fraction f ~ U(0.2, 0.8)) and returns, so it
          STAYS at the current node (worker/node_manager assume the robot is always on a node);
          cost = 2*f*time; the edge is masked for BLOCKED_TTL steps; FAIL_PENALTY is applied.
        Reward keeps the upstream scale by converting time to distance with v_nom.
        """
        start = self.robot_location.copy()
        d, clearance, turn, heading = segment_features(
            start, next_waypoint, self.prev_heading, self.clearance,
            self.belief_origin_x, self.belief_origin_y, self.cell_size)
        p = self.nav_model.p_reached(d, clearance, turn)
        t = self.nav_model.travel_time(d, turn)

        if self.rng.uniform() < p:
            self.last_outcome = 'reached'
            self.update_robot_location(next_waypoint)
            self.update_robot_belief()
            self.travel_dist += d
            cost_time = t
            self.prev_heading = heading
        else:
            self.last_outcome = 'blocked'
            f = self.rng.uniform(0.2, 0.8)
            self.travel_dist += 2 * f * d
            cost_time = 2 * f * t
            self.prev_heading = heading + np.pi  # drove back
            self.failed_calls += 1
            self.blocked_until[edge_key(start, next_waypoint)] = self.step_count + BLOCKED_TTL

        self.travel_time += cost_time
        self.evaluate_exploration_rate()
        reward = self.calculate_reward(cost_time * self.nav_model.v_nom)
        if self.last_outcome == 'blocked':
            reward -= FAIL_PENALTY
        self.step_count += 1
        return reward

    def active_blocked_edges(self):
        """Edges that are currently masked (blocked within the last BLOCKED_TTL steps)."""
        return {e for e, until in self.blocked_until.items() if until >= self.step_count}

    def plot_env(self, step):

        plt.subplot(1, 3, 1)
        plt.imshow(self.robot_belief, cmap='gray')
        plt.axis('off')
        plt.plot((self.robot_location[0] - self.belief_origin_x) / self.cell_size,
                 (self.robot_location[1] - self.belief_origin_y) / self.cell_size, 'mo', markersize=4, zorder=5)
        plt.plot((np.array(self.trajectory_x) - self.belief_origin_x) / self.cell_size,
                 (np.array(self.trajectory_y) - self.belief_origin_y) / self.cell_size, 'b', linewidth=2, zorder=1)
        plt.suptitle('Explored ratio: {:.4g}  Travel distance: {:.4g}'.format(self.explored_rate, self.travel_dist))
        plt.tight_layout()
        # plt.show()
        plt.savefig('{}/{}_{}_samples.png'.format(gifs_path, self.episode_index, step), dpi=150)
        frame = '{}/{}_{}_samples.png'.format(gifs_path, self.episode_index, step)
        plt.close()
        self.frame_files.append(frame)

