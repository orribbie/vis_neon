"""OPTIONAL offline image-validated shortcut experiment.

This module is never called by VisualMap's default build. The candidate's
pairwise checks do not establish safety for arbitrary multi-goal routes or for
a controller that accepts a waypoint before reaching its tested endpoint.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from wall_localization import estimate_pose, wall_scan


def _wrap(angle):
    return (float(angle) + np.pi) % (2 * np.pi) - np.pi


def _compose(a, b):
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([a[0]+c*b[0]-s*b[1], a[1]+s*b[0]+c*b[1], _wrap(a[2]+b[2])])


def _inverse(a):
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([-c*a[0]-s*a[1], s*a[0]-c*a[1], -a[2]])


def _segment_clear(points, target, radius):
    """The exact conservative live predicate used for the original experiment."""
    target = np.asarray(target, float)
    length = float(np.linalg.norm(target))
    if length < .03:
        return True
    if target[1] <= 0 or abs(math.atan2(target[0], target[1])) > .95:
        return False
    if len(points) == 0:
        return False
    bearing = math.atan2(target[0], target[1])
    bearings = np.arctan2(points[:, 0], points[:, 1])
    if np.count_nonzero(np.abs(bearings-bearing) < .05) < 2:
        return False
    direction = target / length
    along = points @ direction
    closest = np.clip(along, 0, length)[:, None] * direction
    clearance = np.linalg.norm(points-closest, axis=1)
    return not np.any((along > .025) & (clearance < radius))


def augment_route_graph(mapping, *, origin=0, goal=1090, max_candidates=2500, radius=.055):
    """Optionally augment a map in memory; never changes poses or writes files.

    Candidate ordering is specific to the requested origin/goal pair. The caller
    must explicitly save the result to a separate cache if desired.
    """
    started = time.time()
    graph = mapping.graph.copy()
    if any(data.get("shortcut") for _, _, data in graph.edges(data=True)):
        raise ValueError("Use a baseline map without experimental shortcut edges")
    cost_from = nx.single_source_dijkstra_path_length(graph, origin, weight="weight")
    cost_to = nx.single_source_dijkstra_path_length(graph, goal, weight="weight")
    before = nx.shortest_path(graph, origin, goal, weight="weight")
    before_cost = float(nx.path_weight(graph, before, weight="weight"))
    pairs = cKDTree(mapping.poses[:, :2]).query_pairs(.4)
    ranked = []
    for i, j in pairs:
        if graph.has_edge(i, j) or i not in cost_from or j not in cost_to:
            continue
        distance = float(np.linalg.norm(mapping.poses[i, :2]-mapping.poses[j, :2]))
        if distance < .055:
            continue
        yaw = abs(_wrap(mapping.poses[j, 2]-mapping.poses[i, 2]))
        if yaw > 1.65:
            continue
        cost = distance/.03 + yaw/.06
        potential = min(cost_from[i]+cost+cost_to[j], cost_from[j]+cost+cost_to[i])
        ranked.append((potential, -distance, i, j))
    ranked.sort()
    selected, usage = [], np.zeros(len(mapping.poses), int)
    for potential, negative_distance, i, j in ranked:
        if usage[i] >= 12 or usage[j] >= 12:
            continue
        selected.append((i, j, potential))
        usage[i] += 1
        usage[j] += 1
        if len(selected) >= max_candidates:
            break
    print(f"Shortcut candidates: {len(pairs)} nearby, {len(selected)} selected", flush=True)
    scans, accepted = {}, []
    rejected = dict(geometry=0, consistency=0, clearance=0)

    def scan(index):
        if index not in scans:
            scans[index] = wall_scan(cv2.imread(str(mapping.paths[index])))
        return scans[index]

    for count, (i, j, potential) in enumerate(selected):
        result = estimate_pose(mapping.features[i], mapping.features[j])
        if (result is None or result["inliers"] < 18 or result["error"] >= .02
                or not .9 < result["scale"] < 1.11):
            rejected["geometry"] += 1
            continue
        rel = result["pose"]
        if np.linalg.norm(rel[:2]) > .4:
            rejected["geometry"] += 1
            continue
        predicted = _compose(mapping.poses[i], rel)
        position_error = float(np.linalg.norm(predicted[:2]-mapping.poses[j, :2]))
        yaw_error = abs(_wrap(predicted[2]-mapping.poses[j, 2]))
        if position_error > .08 or yaw_error > .15:
            rejected["consistency"] += 1
            continue
        forward_clear = _segment_clear(scan(i), rel[:2], radius)
        reverse_clear = _segment_clear(scan(j), _inverse(rel)[:2], radius)
        if not (forward_clear or reverse_clear):
            rejected["clearance"] += 1
            continue
        weight = float(np.linalg.norm(rel[:2])/.03 + abs(_wrap(rel[2]))/.06)
        attributes = dict(
            weight=max(.1, weight), visual=True, shortcut=True,
            relative_pose=rel.tolist(), relative_pose_reference=int(i),
            relative_pose_query=int(j), inliers=int(result["inliers"]),
            error=float(result["error"]), scale=float(result["scale"]),
            position_consistency=position_error, yaw_consistency=yaw_error,
            clearance_view=int(i if forward_clear else j), radius=radius,
        )
        graph.add_edge(i, j, **attributes)
        accepted.append(dict(i=i, j=j, source_i=str(mapping.paths[i]),
                             source_j=str(mapping.paths[j]), **attributes))
    after = nx.shortest_path(graph, origin, goal, weight="weight")

    def distance(route):
        return float(sum(np.linalg.norm(mapping.poses[b, :2]-mapping.poses[a, :2])
                         for a, b in zip(route, route[1:])))

    report = dict(
        optional_experiment=True, candidate_pairs=len(pairs), selected_pairs=len(selected),
        accepted_shortcuts=len(accepted), rejections=rejected,
        before=dict(nodes=len(before), cost=before_cost, length=distance(before), route=before),
        after=dict(nodes=len(after), cost=float(nx.path_weight(graph, after, weight="weight")),
                   length=distance(after), route=after),
        used_shortcuts=[dict(i=a, j=b, **graph[a][b]) for a, b in zip(after, after[1:])
                        if graph[a][b].get("shortcut")],
        accepted=accepted, elapsed_seconds=time.time()-started,
    )
    mapping.graph = graph
    mapping.diagnostics.update(
        route_edges=graph.number_of_edges(), route_components=nx.number_connected_components(graph),
        shortcut_edges=len(accepted), shortcut_candidate=True, shortcut_radius=radius,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-file", type=Path,
                        default=Path("cache/515b23a3c14a/refined-v4/visual_map_v4_s4.pkl"))
    parser.add_argument("--output", type=Path,
                        default=Path("cache/515b23a3c14a/shortcuts-reproduced-v4"))
    parser.add_argument("--origin", type=int, default=0)
    parser.add_argument("--goal", type=int, default=1090)
    args = parser.parse_args()
    if args.cache_file.parent.resolve() == args.output.resolve():
        raise ValueError("Output must be a separate directory from the baseline cache")
    # Load a trusted, locally built cache without invoking VisualMap.build().
    saved = pickle.loads(args.cache_file.read_bytes())
    mapping = SimpleNamespace(**saved)
    mapping.paths = [Path(path) for path in saved["signature"][2]]
    cv2.setNumThreads(1)
    report = augment_route_graph(mapping, origin=args.origin, goal=args.goal)
    saved["graph"], saved["diagnostics"] = mapping.graph, mapping.diagnostics
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / args.cache_file.name
    temporary = destination.with_suffix(".tmp")
    temporary.write_bytes(pickle.dumps(saved, protocol=5))
    temporary.replace(destination)
    (args.output / "shortcut-diagnostics.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("accepted", "used_shortcuts")}), flush=True)
    print(f"Optional candidate: {destination}", flush=True)


if __name__ == "__main__":
    main()

