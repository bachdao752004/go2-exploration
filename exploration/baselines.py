"""Frontier baselines on the SAME belief graph / sensor / action space as ARiADNE+.

Every method returns one hop (a neighbour node of the current node), so the comparison isolates
the waypoint choice. Ported from the earlier CogniPlan comparison script (compare_drl_frontier.py).
"""
import heapq

import numpy as np


def _graph(node_manager):
    return {(nd.data.coords[0], nd.data.coords[1]): nd.data for nd in node_manager.nodes_dict.__iter__()}


def dijkstra(nodes, start, blocked=None):
    """Shortest path over the belief graph. blocked: set of frozenset({u, v}) edges to skip."""
    dist = {k: np.inf for k in nodes}
    prev = {k: None for k in nodes}
    s = (start[0], start[1])
    if s not in dist:
        return dist, prev
    dist[s] = 0.0
    q = [(0.0, s)]
    while q:
        d, u = heapq.heappop(q)
        if d > dist[u]:
            continue
        for nb in nodes[u].neighbor_set:
            v = (nb[0], nb[1])
            if v == u or v not in dist:
                continue
            if blocked and frozenset((u, v)) in blocked:
                continue
            nd = d + np.hypot(v[0] - u[0], v[1] - u[1])
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(q, (nd, v))
    return dist, prev


def first_hop(prev, start, goal):
    s = (start[0], start[1])
    node = goal
    while prev[node] is not None and prev[node] != s:
        node = prev[node]
    return np.array(node)


def frontier_next_waypoint(node_manager, location, method='nearest', lam=0.5, blocked=None):
    """method 'nearest': goal = closest node (path length) with utility > 0.
    method 'utility': goal = argmax utility - lam * path_length over nodes with utility > 0.
    Returns the first hop on the shortest path to the goal, or None if no reachable frontier node."""
    nodes = _graph(node_manager)
    s = (location[0], location[1])
    dist, prev = dijkstra(nodes, location, blocked)
    candidates = [k for k, nd in nodes.items() if nd.utility > 0 and k != s and np.isfinite(dist[k])]
    if not candidates:
        return None
    if method == 'nearest':
        goal = min(candidates, key=lambda k: dist[k])
    elif method == 'utility':
        goal = max(candidates, key=lambda k: nodes[k].utility - lam * dist[k])
    else:
        raise ValueError(method)
    return first_hop(prev, location, goal)
