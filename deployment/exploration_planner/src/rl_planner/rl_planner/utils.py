import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import label
from . import quads
from . import parameter

def get_cell_position_from_coords(coords, map_info, check_negative=True):
    single_cell = False
    if coords.flatten().shape[0] == 2:
        single_cell = True

    coords = coords.reshape(-1, 2)
    coords_x = coords[:, 0]
    coords_y = coords[:, 1]
    cell_x = ((coords_x - map_info.map_origin_x) / map_info.cell_size)
    cell_y = ((coords_y - map_info.map_origin_y) / map_info.cell_size)

    cell_position = np.around(np.stack((cell_x, cell_y), axis=-1)).astype(int)

    if check_negative:
        assert sum(cell_position.flatten() >= 0) == cell_position.flatten().shape[0], print(cell_position, coords,
                                                                                            map_info.map_origin_x,
                                                                                            map_info.map_origin_y)
    if single_cell:
        return cell_position[0]
    else:
        return cell_position


def get_coords_from_cell_position(cell_position, map_info):
    cell_position = cell_position.reshape(-1, 2)
    cell_x = cell_position[:, 0]
    cell_y = cell_position[:, 1]
    coords_x = cell_x * map_info.cell_size + map_info.map_origin_x
    coords_y = cell_y * map_info.cell_size + map_info.map_origin_y
    coords = np.stack((coords_x, coords_y), axis=-1)
    coords = np.around(coords, 1)
    if coords.shape[0] == 1:
        return coords[0]
    else:
        return coords


def get_free_area_coords(map_info):
    free_indices = np.where(map_info.map == parameter.FREE)
    free_cells = np.asarray([free_indices[1], free_indices[0]]).T
    free_coords = get_coords_from_cell_position(free_cells, map_info)
    return free_coords


def get_quad_tree_box(coords, box_size):
    min_x = coords[0] - box_size / 2
    min_y = coords[1] - box_size / 2
    max_x = coords[0] + box_size / 2
    max_y = coords[1] + box_size / 2
    min_x = np.round(min_x, 1)
    min_y = np.round(min_y, 1)
    max_x = np.round(max_x, 1)
    max_y = np.round(max_y, 1)

    neighbor_boundary = quads.BoundingBox(min_x, min_y, max_x, max_y)
    return neighbor_boundary


def get_free_and_connected_map(location, map_info):
    # a binary map for free and connected areas
    free = (map_info.map == parameter.FREE).astype(float)
    labeled_free = label(free, connectivity=2)
    cell = get_cell_position_from_coords(location, map_info)
    label_number = labeled_free[cell[1], cell[0]]
    connected_free_map = (labeled_free == label_number)
    return connected_free_map


def get_updating_node_coords(location, updating_map_info, check_connectivity=True, cell_nodes=None):
    """cell_nodes (SNAP_NODES): lattice point -> existing node, for snapping (see snap_to_free_cell)."""
    x_min = updating_map_info.map_origin_x
    y_min = updating_map_info.map_origin_y
    x_max = updating_map_info.map_origin_x + (updating_map_info.map.shape[1] - 1) * parameter.CELL_SIZE
    y_max = updating_map_info.map_origin_y + (updating_map_info.map.shape[0] - 1) * parameter.CELL_SIZE

    if x_min % parameter.NODE_RESOLUTION != 0:
        x_min = (x_min // parameter.NODE_RESOLUTION + 1) * parameter.NODE_RESOLUTION
    if x_max % parameter.NODE_RESOLUTION != 0:
        x_max = x_max // parameter.NODE_RESOLUTION * parameter.NODE_RESOLUTION
    if y_min % parameter.NODE_RESOLUTION != 0:
        y_min = (y_min // parameter.NODE_RESOLUTION + 1) * parameter.NODE_RESOLUTION
    if y_max % parameter.NODE_RESOLUTION != 0:
        y_max = y_max // parameter.NODE_RESOLUTION * parameter.NODE_RESOLUTION

    x_coords = np.arange(x_min, x_max + 0.1, parameter.NODE_RESOLUTION)
    y_coords = np.arange(y_min, y_max + 0.1, parameter.NODE_RESOLUTION)
    t1, t2 = np.meshgrid(x_coords, y_coords)
    nodes = np.vstack([t1.T.ravel(), t2.T.ravel()]).T
    nodes = np.around(nodes, 1)

    free_connected_map = None

    if not check_connectivity:

        indices = []
        nodes_cells = get_cell_position_from_coords(nodes, updating_map_info).reshape(-1, 2)
        for i, cell in enumerate(nodes_cells):
            assert 0 <= cell[1] < updating_map_info.map.shape[0] and 0 <= cell[0] < updating_map_info.map.shape[1]
            if updating_map_info.map[cell[1], cell[0]] == parameter.FREE:
                indices.append(i)
        indices = np.array(indices, dtype=int)   # int even when empty (no free lattice point yet)
        nodes = nodes[indices].reshape(-1, 2)

    else:
        free_connected_map = get_free_and_connected_map(location, updating_map_info)
        free_connected_map = np.array(free_connected_map)

        indices = []
        to_snap = []
        nodes_cells = get_cell_position_from_coords(nodes, updating_map_info).reshape(-1, 2)
        for i, cell in enumerate(nodes_cells):
            assert 0 <= cell[1] < free_connected_map.shape[0] and 0 <= cell[0] < free_connected_map.shape[1]
            if free_connected_map[cell[1], cell[0]] == 1:
                indices.append(i)
            elif parameter.SNAP_NODES:
                to_snap.append(i)
        snapped = snap_nodes(nodes, nodes_cells, to_snap, free_connected_map, updating_map_info, cell_nodes or {})
        indices = np.array(indices, dtype=int)   # int even when empty (no free lattice point yet)
        nodes = nodes[indices].reshape(-1, 2)
        if snapped:
            nodes = np.concatenate([nodes, np.array(snapped).reshape(-1, 2)])

    return nodes, free_connected_map


def snap_nodes(nodes, nodes_cells, to_snap, free_connected_map, map_info, cell_nodes):
    """Coords for the non-free lattice points nodes[to_snap] (parameter.SNAP_NODES).

    A lattice point that already has a (snapped) node keeps it while it is free and connected, so nodes
    do not move whenever the map changes. Otherwise the node goes to a free cell of its own lattice cell
    (snap_to_free_cell) at least NODE_RESOLUTION / 2 from the nodes of the neighbouring lattice points:
    both cells next to a narrow corridor snap into it, and node pairs ~1 m apart make the policy
    (trained on the regular lattice) oscillate between them.
    """
    if not to_snap:
        return []
    r = parameter.NODE_RESOLUTION
    clearance = distance_transform_edt(free_connected_map)
    placed = dict(cell_nodes_coords(cell_nodes))
    out = []
    for i in to_snap:
        key = lattice_key(nodes[i])
        existing = placed.get(key)
        if existing is not None and abs(existing[0] - key[0]) + abs(existing[1] - key[1]) > 1e-6:
            c = get_cell_position_from_coords(np.asarray(existing), map_info, check_negative=False)
            if 0 <= c[1] < free_connected_map.shape[0] and 0 <= c[0] < free_connected_map.shape[1] \
                    and free_connected_map[c[1], c[0]] == 1:
                out.append(np.asarray(existing))
                continue
        neighbours = [placed[k] for k in ((round(key[0] + dx * r, 1), round(key[1] + dy * r, 1))
                                          for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy) if k in placed]
        avoid = get_cell_position_from_coords(np.array(neighbours).reshape(-1, 2), map_info,
                                              check_negative=False).reshape(-1, 2) if neighbours else None
        snapped_cell = snap_to_free_cell(nodes_cells[i], clearance, avoid)
        if snapped_cell is not None:
            coords = get_coords_from_cell_position(snapped_cell, map_info)
            placed[key] = (coords[0], coords[1])
            out.append(coords)
    return out


def cell_nodes_coords(cell_nodes):
    for key, node in cell_nodes.items():
        yield key, (node.coords[0], node.coords[1])


def snap_to_free_cell(cell, clearance, avoid=None):
    """Free-and-connected cell for a lattice point that is not free (parameter.SNAP_NODES), or None.

    Searches the lattice point's own cell (+-NODE_RESOLUTION / 2 - CELL_SIZE, so the node still belongs
    to that lattice point) and takes the nearest cell with SNAP_CLEARANCE to walls and unknown space,
    or the best clearance there is if the passage is narrower than that. Cells closer than
    NODE_RESOLUTION / 2 to an `avoid` cell (neighbouring nodes) are not used.
    clearance: distance transform (in cells) of the free-and-connected map.
    """
    half = int(round(parameter.NODE_RESOLUTION / 2 / parameter.CELL_SIZE)) - 1
    if half < 1:
        return None
    x0, x1 = max(cell[0] - half, 0), min(cell[0] + half + 1, clearance.shape[1])
    y0, y1 = max(cell[1] - half, 0), min(cell[1] + half + 1, clearance.shape[0])
    window = clearance[y0:y1, x0:x1].copy()
    if avoid is not None and window.size:
        sep = parameter.NODE_RESOLUTION / 2 / parameter.CELL_SIZE
        wy, wx = np.mgrid[y0:y1, x0:x1]
        for ax, ay in avoid:
            window[(wx - ax) ** 2 + (wy - ay) ** 2 < sep ** 2] = 0
    best = window.max() if window.size else 0
    if best <= 0:
        return None
    target = min(best, parameter.SNAP_CLEARANCE / parameter.CELL_SIZE)
    ys, xs = np.nonzero(window >= target)
    xs, ys = xs + x0, ys + y0
    k = np.argmin((xs - cell[0]) ** 2 + (ys - cell[1]) ** 2)
    return np.array([xs[k], ys[k]])


def lattice_key(coords):
    """Lattice point a (possibly snapped) node belongs to."""
    r = parameter.NODE_RESOLUTION
    return (round(round(float(coords[0]) / r) * r, 1), round(round(float(coords[1]) / r) * r, 1))


def get_frontier_in_map(map_info):
    x_len = map_info.map.shape[1]
    y_len = map_info.map.shape[0]

    unknown = (map_info.map == parameter.UNKNOWN) * 1
    unknown = np.lib.pad(unknown, ((1, 1), (1, 1)), 'constant', constant_values=0)
    unknown_neighbor = unknown[2:][:, 1:x_len + 1] + unknown[:y_len][:, 1:x_len + 1] + unknown[1:y_len + 1][:, 2:] \
                       + unknown[1:y_len + 1][:, :x_len] + unknown[:y_len][:, 2:] + unknown[2:][:, :x_len] + \
                       unknown[2:][:, 2:] + unknown[:y_len][:, :x_len]
    free_cell_indices = np.where(map_info.map.ravel(order='F') == parameter.FREE)[0]
    frontier_cell_1 = np.where(1 < unknown_neighbor.ravel(order='F'))[0]
    frontier_cell_2 = np.where(unknown_neighbor.ravel(order='F') < 8)[0]
    frontier_cell_indices = np.intersect1d(frontier_cell_1, frontier_cell_2)
    frontier_cell_indices = np.intersect1d(free_cell_indices, frontier_cell_indices)

    x = np.linspace(0, x_len - 1, x_len)
    y = np.linspace(0, y_len - 1, y_len)
    t1, t2 = np.meshgrid(x, y)
    cells = np.vstack([t1.T.ravel(), t2.T.ravel()]).T
    frontier_cell = cells[frontier_cell_indices]

    frontier_coords = get_coords_from_cell_position(frontier_cell, map_info).reshape(-1, 2)
    if frontier_cell.shape[0] > 0 and parameter.FRONTIER_CELL_SIZE != parameter.CELL_SIZE:
        frontier_coords = frontier_coords.reshape(-1, 2)
        frontier_coords = frontier_down_sample(frontier_coords, parameter.FRONTIER_CELL_SIZE)
    else:
        frontier_coords = set(map(tuple, frontier_coords))

    return frontier_coords


def frontier_down_sample(data, voxel_size):
    voxel_indices = np.array(data / voxel_size, dtype=int).reshape(-1, 2)

    voxel_dict = {}
    for i, point in enumerate(data):
        voxel_index = tuple(voxel_indices[i])

        if voxel_index not in voxel_dict:
            voxel_dict[voxel_index] = point
        else:
            current_point = voxel_dict[voxel_index]
            if np.linalg.norm(point - np.array(voxel_index) * voxel_size) < np.linalg.norm(
                    current_point - np.array(voxel_index) * voxel_size):
                voxel_dict[voxel_index] = point

    downsampled_data = set(map(tuple, voxel_dict.values()))
    return downsampled_data


def is_free(location, map_info):
    cell = get_cell_position_from_coords(location, map_info)
    if map_info.map[cell[1], cell[0]] != parameter.FREE:
        return False
    else:
        return True


def check_collision(start, end, map_info):
    # Bresenham line algorithm checking
    # assert start[0] >= map_info.map_origin_x
    # assert start[1] >= map_info.map_origin_y
    # assert end[0] >= map_info.map_origin_x
    # assert end[1] >= map_info.map_origin_y
    # assert start[0] <= map_info.map_origin_x + map_info.cell_size * map_info.map.shape[1]
    # assert start[1] <= map_info.map_origin_y + map_info.cell_size * map_info.map.shape[0]
    # assert end[0] <= map_info.map_origin_x + map_info.cell_size * map_info.map.shape[1]
    # assert end[1] <= map_info.map_origin_y + map_info.cell_size * map_info.map.shape[0]
    collision = False

    start_cell = get_cell_position_from_coords(start, map_info)
    end_cell = get_cell_position_from_coords(end, map_info)
    map = map_info.map

    x0 = start_cell[0]
    y0 = start_cell[1]
    x1 = end_cell[0]
    y1 = end_cell[1]

    dx, dy = abs(x1 - x0), abs(y1 - y0)
    x, y = x0, y0
    error = dx - dy
    x_inc = 1 if x1 > x0 else -1
    y_inc = 1 if y1 > y0 else -1
    dx *= 2
    dy *= 2

    while 0 <= x < map.shape[1] and 0 <= y < map.shape[0]:
        k = map.item(int(y), int(x))
        if x == x1 and y == y1:
            break
        if k == parameter.OCCUPIED:
            collision = True
            break
        if k == parameter.UNKNOWN:
            collision = True
            break
        if error > 0:
            x += x_inc
            error -= dy
        else:
            y += y_inc
            error += dx

    return collision


def check_collision_type(start, end, map_info):
    # Bresenham line algorithm checking
    # assert start[0] >= map_info.map_origin_x
    # assert start[1] >= map_info.map_origin_y
    # assert end[0] >= map_info.map_origin_x
    # assert end[1] >= map_info.map_origin_y
    # assert start[0] <= map_info.map_origin_x + map_info.cell_size * map_info.map.shape[1]
    # assert start[1] <= map_info.map_origin_y + map_info.cell_size * map_info.map.shape[0]
    # assert end[0] <= map_info.map_origin_x + map_info.cell_size * map_info.map.shape[1]
    # assert end[1] <= map_info.map_origin_y + map_info.cell_size * map_info.map.shape[0]

    start_cell = get_cell_position_from_coords(start, map_info)
    end_cell = get_cell_position_from_coords(end, map_info)
    map = map_info.map.astype(np.int32)

    x0 = start_cell[0]
    y0 = start_cell[1]
    x1 = end_cell[0]
    y1 = end_cell[1]

    dx, dy = abs(x1 - x0), abs(y1 - y0)
    x, y = x0, y0
    error = dx - dy
    x_inc = 1 if x1 > x0 else -1
    y_inc = 1 if y1 > y0 else -1
    dx *= 2
    dy *= 2

    while 0 <= x < map.shape[1] and 0 <= y < map.shape[0]:
        k = map.item(int(y), int(x))
        if x == x1 and y == y1:
            break
        if k == parameter.OCCUPIED:
            return parameter.OCCUPIED
        if k == parameter.UNKNOWN:
            return parameter.UNKNOWN
        if error > 0:
            x += x_inc
            error -= dy
        else:
            y += y_inc
            error += dx
    return parameter.FREE


class MapInfo:
    def __init__(self, map, map_origin_x, map_origin_y, cell_size):
        self.map = map
        self.map_origin_x = map_origin_x
        self.map_origin_y = map_origin_y
        self.cell_size = cell_size

    def update_map_info(self, map, map_origin_x, map_origin_y):
        self.map = map
        self.map_origin_x = map_origin_x
        self.map_origin_y = map_origin_y


def edge_key(a, b):
    """Undirected graph edge key (coordinates rounded to 0.1 m, like the node quad-tree keys)."""
    return frozenset(((round(float(a[0]), 1), round(float(a[1]), 1)), (round(float(b[0]), 1), round(float(b[1]), 1))))
