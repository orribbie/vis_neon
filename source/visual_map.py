"""Image-only metric exploration map and geometric global localization.

Only exploration images and recorded movement actions are consumed. Wall geometry
comes from wall_localization; no simulator state or online ground truth is used.
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from wall_localization import estimate_pose, extract_features


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def compose(a, b):
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array(
        [a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], float(wrap(a[2] + b[2]))]
    )


def inverse(a):
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2]])


class VisualMap:
    VERSION = 6

    def __init__(self, data_dir, cache_dir, stride=4):
        self.data_dir, self.cache_dir = Path(data_dir), Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.stride = stride
        cv2.setNumThreads(1)
        self._limit = threadpool_limits(limits=2)
        self.build()

    def _records(self):
        self.paths, self.trajectory, self.steps, self.bounds, self.records = [], [], [], [], []
        directories = sorted(self.data_dir.glob("traj_*"), key=lambda p: int(p.name.split("_")[-1]))
        for tid, directory in enumerate(directories):
            records = json.loads((directory / "data_info.json").read_text())
            records = [r for r in records if (directory / r["image"]).exists()]
            self.records.append(records)
            chosen = list(range(0, len(records), self.stride))
            if chosen[-1] != len(records) - 1:
                chosen.append(len(records) - 1)
            first = len(self.paths)
            for r in chosen:
                self.paths.append(directory / records[r]["image"])
                self.trajectory.append(tid)
                self.steps.append(r)
            self.bounds.append((first, len(self.paths)))
        self.trajectory = np.asarray(self.trajectory)
        self.steps = np.asarray(self.steps)
        self.signature = (self.VERSION, self.stride, [str(p.resolve()) for p in self.paths])

    def build(self):
        self._records()
        dest = self.cache_dir / f"visual_map_v{self.VERSION}_s{self.stride}.pkl"
        if dest.exists():
            saved = pickle.loads(dest.read_bytes())
            if saved.get("signature") == self.signature:
                for key, value in saved.items():
                    setattr(self, key, value)
                print(
                    f"VisualMap loaded: {len(self.paths)} nodes, {self.graph.number_of_edges()} route edges",
                    flush=True,
                )
                return self
        t0 = time.time()
        feature_path = self.cache_dir / f"wall_features_v3_s{self.stride}.pkl"
        cached = pickle.loads(feature_path.read_bytes()) if feature_path.exists() else {}
        if cached.get("signature", (None,))[1:] == self.signature[1:]:
            self.features = cached["features"]
        else:
            self.features = []
            for i, path in enumerate(self.paths):
                self.features.append(extract_features(cv2.imread(str(path))))
                if i % 100 == 0:
                    print(f"features {i}/{len(self.paths)} ({time.time() - t0:.1f}s)", flush=True)
            feature_path.write_bytes(
                pickle.dumps({"signature": self.signature, "features": self.features}, protocol=5)
            )
        print("features ready; building retrieval index", flush=True)
        self._make_index()
        self._make_constraints()
        self._optimize()
        self._make_route_graph()
        saved = {
            k: getattr(self, k)
            for k in (
                "signature",
                "features",
                "codebook",
                "database",
                "poses",
                "graph",
                "constraints",
                "diagnostics",
                "_protected_start_pairs",
            )
        }
        temp = dest.with_suffix(".tmp")
        temp.write_bytes(pickle.dumps(saved, protocol=5))
        temp.replace(dest)
        (self.cache_dir / "map-diagnostics.json").write_text(json.dumps(self.diagnostics, indent=2))
        print("VisualMap ready:", json.dumps(self.diagnostics), flush=True)
        return self

    def load(self):
        return self.build()

    def _make_index(self):
        path = self.cache_dir / f"wall_vlad_v3_s{self.stride}.pkl"
        cached = pickle.loads(path.read_bytes()) if path.exists() else {}
        if cached.get("signature", (None,))[1:] == self.signature[1:]:
            self.codebook, self.database = cached["codebook"], cached["database"]
            return
        rng = np.random.default_rng(42)
        samples = [
            f.descriptors[rng.choice(len(f), min(len(f), 50), replace=False)]
            for f in self.features
            if len(f)
        ]
        sample = np.concatenate(samples)
        if len(sample) > 50000:
            sample = sample[rng.choice(len(sample), 50000, replace=False)]
        self.codebook = MiniBatchKMeans(
            n_clusters=32, batch_size=2048, n_init=1, max_iter=80, random_state=42
        ).fit(sample)
        self.database = np.stack([self._encode(f) for f in self.features])
        path.write_bytes(
            pickle.dumps(
                {"signature": self.signature, "codebook": self.codebook, "database": self.database},
                protocol=5,
            )
        )

    def _encode(self, feature):
        d = feature.descriptors
        centers = self.codebook.cluster_centers_
        v = np.zeros_like(centers)
        if len(d):
            labels = self.codebook.predict(d)
            np.add.at(v, labels, d - centers[labels])
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        v = v.ravel()
        v = np.sign(v) * np.sqrt(np.abs(v))
        return (v / max(np.linalg.norm(v), 1e-9)).astype(np.float32)

    def retrieve(self, feature, k=12):
        score = self.database @ self._encode(feature)
        count = min(int(k), len(score))
        return np.argsort(score)[-count:][::-1].tolist()

    def _action_pose(self, i, j):
        tid = int(self.trajectory[i])
        pose = np.zeros(3)
        for record in self.records[tid][self.steps[i] : self.steps[j]]:
            actions = record.get("action", [])
            right = 0.06 * ("LEFT" in actions) - 0.06 * ("RIGHT" in actions)
            forward = 0.03 * ("FORWARD" in actions) - 0.03 * ("BACKWARD" in actions)
            pose = compose(pose, np.array([0, forward, right]))
        return pose

    def _make_constraints(self):
        n = len(self.paths)
        self.constraints = []
        self.poses = np.zeros((n, 3))
        failures = []
        for start, end in self.bounds:
            for i in range(start, end - 1):
                result = estimate_pose(self.features[i], self.features[i + 1])
                valid = (
                    result is not None
                    and result["inliers"] >= 10
                    and result["error"] < 0.035
                    and np.linalg.norm(result["pose"][:2]) < 0.5
                    and abs(result["pose"][2]) < 1.4
                )
                if valid:
                    rel = result["pose"]
                    quality = min(2.0, np.sqrt(result["inliers"] / 25))
                else:
                    # Recover large frame gaps by chaining intermediate RGB measurements.
                    rel = np.zeros(3)
                    previous = self.features[i]
                    tid = int(self.trajectory[i])
                    geometry_ok = True
                    for record_index in range(self.steps[i] + 1, self.steps[i + 1] + 1):
                        record = self.records[tid][record_index]
                        current = (
                            self.features[i + 1]
                            if record_index == self.steps[i + 1]
                            else extract_features(
                                cv2.imread(str(self.paths[i].parent / record["image"]))
                            )
                        )
                        adjacent = estimate_pose(previous, current)
                        if adjacent is None or adjacent["inliers"] < 6 or adjacent["error"] > 0.035:
                            geometry_ok = False
                            break
                        rel = compose(rel, adjacent["pose"])
                        previous = current
                    quality = 0.6
                    if not geometry_ok:
                        rel = self._action_pose(i, i + 1)
                        quality = 0.1
                        failures.append(i)
                self.constraints.append((i, i + 1, rel, quality, "temporal"))
                self.poses[i + 1] = compose(self.poses[i], rel)
            print(
                f"temporal trajectory {int(self.trajectory[start])}: nodes={end - start}, fallback={len(failures)}",
                flush=True,
            )
        self.temporal_poses = self.poses.copy()
        candidates = []
        seen = set()
        for i in range(0, n, 2):
            similar = self.database @ self.database[i]
            mask = (self.trajectory == self.trajectory[i]) & (
                np.abs(self.steps - self.steps[i]) < 100
            )
            similar[mask] = -2
            for j in np.argsort(similar)[-6:][::-1]:
                if similar[j] < 0.15:
                    continue
                pair = tuple(sorted((i, int(j))))
                if pair not in seen:
                    seen.add(pair)
                    candidates.append((float(similar[j]), *pair))
        for start, _ in self.bounds[1:]:
            candidates.append((2.0, 0, start))
        candidates.sort(reverse=True)
        loops = []
        for count, (_, i, j) in enumerate(candidates):
            result = estimate_pose(self.features[i], self.features[j])
            if (
                result is not None
                and result["inliers"] >= 18
                and result["error"] < 0.020
                and np.linalg.norm(result["pose"][:2]) < 0.7
                and result["inliers"] >= 0.40 * len(result["matches"])
                and 0.9 < result["scale"] < 1.11
            ):
                loops.append(
                    (i, j, result["pose"], min(2.0, np.sqrt(result["inliers"] / 25)), "loop")
                )
            if count % 300 == 0:
                print(
                    f"loop verification {count}/{len(candidates)} accepted={len(loops)}", flush=True
                )
        shared_starts = self._verified_start_constraints()
        loops = self._align_trajectories(loops, protected=shared_starts)
        self.constraints.extend(loops)
        self.diagnostics = {
            "nodes": n,
            "features": sum(map(len, self.features)),
            "temporal_fallbacks": failures,
            "loop_candidates": len(candidates),
            "loops": len(loops),
            "cross_loops": int(sum(self.trajectory[e[0]] != self.trajectory[e[1]] for e in loops)),
        }
        self.diagnostics.update(self._trajectory_alignment_diagnostics)
        self.diagnostics.update(self._shared_start_diagnostics)
        print("constraints ready", self.diagnostics, flush=True)

    def _verified_start_constraints(self):
        """Find shared starts from images, requiring a consistent three-view cycle.

        Long-trajectory odometry can drift far enough that its origin-transform
        medoid rejects an accurate start match. Three mutually agreeing start
        image matches supply an independent anchor without assuming that any
        trajectories began in the same place.
        """
        starts = [start for start, _ in self.bounds]
        candidates = {}
        for a, i in enumerate(starts):
            for j in starts[a + 1:]:
                result = estimate_pose(self.features[i], self.features[j])
                if (result is None or result["inliers"] < 18
                        or result["error"] > 0.015
                        or result["inliers"] < 0.45 * len(result["matches"])
                        or not 0.96 <= result["scale"] <= 1.04
                        or np.linalg.norm(result["pose"][:2]) > 0.12):
                    continue
                candidates[(i, j)] = result
        support = {pair: 0 for pair in candidates}
        cycles = []
        for a, i in enumerate(starts):
            for b in range(a + 1, len(starts)):
                j = starts[b]
                for k in starts[b + 1:]:
                    pairs = [(i, j), (j, k), (i, k)]
                    if not all(pair in candidates for pair in pairs):
                        continue
                    predicted = compose(candidates[(i, j)]["pose"], candidates[(j, k)]["pose"])
                    direct = candidates[(i, k)]["pose"]
                    distance = float(np.linalg.norm(predicted[:2] - direct[:2]))
                    angle = abs(float(wrap(predicted[2] - direct[2])))
                    if distance <= 0.025 and angle <= 0.08:
                        for pair in pairs:
                            support[pair] += 1
                        cycles.append(dict(nodes=[int(i), int(j), int(k)],
                                           position_error=distance, yaw_error=angle))
        constraints, anchors = [], []
        for (i, j), count in support.items():
            if not count:
                continue
            result = candidates[(i, j)]
            # Cycle-supported anchors carry more evidence than a single loop fit.
            constraints.append((i, j, result["pose"], 4.0, "loop"))
            anchors.append(dict(i=int(i), j=int(j), inliers=int(result["inliers"]),
                                error=float(result["error"]), cycle_support=int(count)))
        self._shared_start_diagnostics = dict(shared_start_anchors=anchors,
                                             shared_start_cycles=cycles)
        print(f"verified shared-start anchors: {len(anchors)}", flush=True)
        return constraints

    def _align_trajectories(self, loops, protected=()):
        """Initialize each trajectory in its component's common coordinate frame.

        A loop from trajectory a to b estimates T_ab, which maps b's local
        coordinates into a's. Different trajectory pairs have different T_ab;
        consensus must therefore be computed independently for every pair.
        """
        local_poses = self.poses.copy()
        protected = list(protected)
        self._protected_start_pairs = {(int(e[0]), int(e[1])) for e in protected}
        loops = [e for e in loops if (int(e[0]), int(e[1])) not in self._protected_start_pairs] + protected
        groups = {}
        for edge in loops:
            i, j, rel, _, _ = edge
            a, b = int(self.trajectory[i]), int(self.trajectory[j])
            if a == b:
                continue
            transform = compose(compose(local_poses[i], rel), inverse(local_poses[j]))
            if a > b:
                a, b = b, a
                transform = inverse(transform)
            # Explicit starting-frame candidates can duplicate retrieval candidates.
            groups.setdefault((a, b), {})[(int(i), int(j))] = (edge, transform)

        trajectory_graph = nx.Graph()
        trajectory_graph.add_nodes_from(int(t) for t in np.unique(self.trajectory))
        retained_cross = set(self._protected_start_pairs)
        pair_diagnostics = []
        for (a, b), members in sorted(groups.items()):
            entries = list(members.values())
            transforms = np.array([transform for _, transform in entries])
            distance = np.linalg.norm(transforms[:, None, :2] - transforms[None, :, :2], axis=2)
            angle = np.abs(wrap(transforms[:, None, 2] - transforms[None, :, 2]))
            support = ((distance < 0.35) & (angle < 0.35)).sum(axis=1)
            # Prefer the most central medoid when multiple anchors have equal support.
            centrality = np.minimum(distance / 0.35 + angle / 0.35, 2).sum(axis=1)
            best = min(range(len(entries)), key=lambda k: (-int(support[k]), float(centrality[k])))
            anchor = transforms[best]
            keep = (distance[best] < 0.65) & (angle[best] < 0.55)
            for (edge, _), accepted in zip(entries, keep):
                if accepted:
                    retained_cross.add((int(edge[0]), int(edge[1])))
            protected_transforms = [transform for edge, transform in entries
                                    if (int(edge[0]), int(edge[1])) in self._protected_start_pairs]
            initialization_anchor = protected_transforms[0] if protected_transforms else anchor
            initialization_support = int(support[best]) + (1000000 if protected_transforms else 0)
            trajectory_graph.add_edge(a, b, transform=initialization_anchor,
                                      support=initialization_support)
            pair_diagnostics.append(dict(a=a, b=b, candidates=len(entries),
                                         support=int(support[best]), retained=int(keep.sum()),
                                         transform=initialization_anchor.tolist(),
                                         protected_start=bool(protected_transforms)))

        # Prefer the strongest pairwise overlaps when choosing initialization paths.
        # Every disconnected component gets its own fixed gauge, with no invented
        # link to trajectory zero or to another disconnected component.
        forest = nx.maximum_spanning_tree(trajectory_graph, weight="support")
        world_from_local = {}
        component_anchors = []
        for component in sorted(nx.connected_components(forest), key=min):
            root = min(component)
            component_anchors.append(root)
            world_from_local[root] = np.zeros(3)
            for parent, child in nx.bfs_edges(forest, root):
                edge = forest[parent][child]
                a, b = sorted((parent, child))
                transform = edge["transform"]
                if parent == b:
                    transform = inverse(transform)
                world_from_local[child] = compose(world_from_local[parent], transform)
        for i, trajectory in enumerate(self.trajectory):
            self.poses[i] = compose(world_from_local[int(trajectory)], local_poses[i])
        self._trajectory_alignment_diagnostics = dict(
            trajectory_alignment_components=len(component_anchors),
            trajectory_alignment_anchors=component_anchors,
            trajectory_pair_consensus=pair_diagnostics,
        )
        print(f"trajectory alignment: {len(groups)} pairs, {len(component_anchors)} components", flush=True)
        return [edge for edge in loops
                if self.trajectory[edge[0]] == self.trajectory[edge[1]]
                or (int(edge[0]), int(edge[1])) in retained_cross]

    def _optimize(self):
        # A robust loss limits an outlier loop's influence, but does not remove
        # its route shortcut or prevent substantial accumulated trajectory warp.
        # Solve once to identify those contradictions, prune only gross loop
        # outliers, then let the remaining image constraints settle fully.
        initial = self._solve_pose_graph(max_nfev=80)
        removed = self._prune_inconsistent_loops()
        print(f"pose graph refinement: removed {len(removed)} inconsistent loops", flush=True)
        refined = self._solve_pose_graph(max_nfev=240, refinement=True)
        self.diagnostics.update(
            optimization_initial_cost=float(initial.cost),
            optimization_evaluations_total=int(initial.nfev + refined.nfev),
            pruned_loop_count=len(removed),
            pruned_loops=removed,
            loops=sum(e[-1] == "loop" for e in self.constraints),
            cross_loops=int(
                sum(self.trajectory[e[0]] != self.trajectory[e[1]] for e in self.constraints)
            ),
        )

    def _prune_inconsistent_loops(self):
        retained, removed = [], []
        for edge in self.constraints:
            i, j, rel, quality, kind = edge
            predicted = compose(self.poses[i], rel)
            position_error = float(np.linalg.norm(predicted[:2] - self.poses[j, :2]))
            yaw_error = abs(float(wrap(predicted[2] - self.poses[j, 2])))
            protected = (int(i), int(j)) in getattr(self, "_protected_start_pairs", set())
            if kind == "loop" and not protected and (position_error > 0.15 or yaw_error > 0.3):
                removed.append(
                    dict(i=int(i), j=int(j), position_error=position_error, yaw_error=yaw_error)
                )
            else:
                # Preserve temporal connectivity, including movement fallbacks.
                retained.append(edge)
        self.constraints = retained
        return removed

    def _solve_pose_graph(self, max_nfev=80, refinement=False):
        n = len(self.poses)
        edges = self.constraints
        a = np.asarray([e[0] for e in edges])
        b = np.asarray([e[1] for e in edges])
        z = np.asarray([e[2] for e in edges])
        quality = np.asarray([e[3] for e in edges])
        constraint_graph = nx.Graph()
        constraint_graph.add_nodes_from(range(n))
        constraint_graph.add_edges_from(zip(a, b))
        anchors = [min(c) for c in nx.connected_components(constraint_graph)]
        anchors = np.asarray(anchors)
        initial = self.poses.copy()

        def residual(flat):
            p = flat.reshape(-1, 3)
            delta = p[b, :2] - p[a, :2]
            c, s = np.cos(p[a, 2]), np.sin(p[a, 2])
            predicted = np.column_stack(
                (
                    c * delta[:, 0] + s * delta[:, 1],
                    -s * delta[:, 0] + c * delta[:, 1],
                    wrap(p[b, 2] - p[a, 2]),
                )
            )
            err = predicted - z
            err[:, 2] = wrap(err[:, 2])
            err /= np.array([0.02, 0.02, 0.05])
            err *= quality[:, None]
            anchor = (p[anchors] - initial[anchors]) * 1000
            return np.r_[err.ravel(), anchor.ravel()]

        sparse = lil_matrix((3 * len(edges) + 3 * len(anchors), 3 * n), dtype=int)
        for row, (i, j) in enumerate(zip(a, b)):
            sparse[3 * row : 3 * row + 3, 3 * i : 3 * i + 3] = 1
            sparse[3 * row : 3 * row + 3, 3 * j : 3 * j + 3] = 1
        for k, i in enumerate(anchors):
            sparse[3 * len(edges) + 3 * k : 3 * len(edges) + 3 * k + 3, 3 * i : 3 * i + 3] = 1
        print("pose graph optimization", flush=True)
        result = least_squares(
            residual,
            self.poses.ravel(),
            jac_sparsity=sparse.tocsr(),
            loss="soft_l1",
            f_scale=1.5,
            max_nfev=max_nfev,
            ftol=1e-6 if refinement else 1e-5,
            xtol=1e-6 if refinement else 1e-8,
            gtol=1e-6 if refinement else 1e-8,
        )
        self.poses = result.x.reshape(-1, 3)
        self.poses[:, 2] = wrap(self.poses[:, 2])
        errors = residual(result.x)[: 3 * len(edges)].reshape(-1, 3)
        self.diagnostics.update(
            optimization_evaluations=int(result.nfev),
            optimization_cost=float(result.cost),
            median_constraint_error=float(np.median(np.linalg.norm(errors, axis=1))),
            constraint_components=len(anchors),
        )
        return result

    def _make_route_graph(self):
        self.graph = nx.Graph()
        self.graph.add_nodes_from(range(len(self.paths)))
        excluded = []
        for i, j, rel, q, kind in self.constraints:
            distance = float(np.linalg.norm(self.poses[j, :2] - self.poses[i, :2]))
            yaw = abs(float(wrap(self.poses[j, 2] - self.poses[i, 2])))
            if kind == "temporal":
                predicted = compose(self.poses[i], rel)
                position_error = float(np.linalg.norm(predicted[:2] - self.poses[j, :2]))
                yaw_error = abs(float(wrap(predicted[2] - self.poses[j, 2])))
                reason = None
                if q <= 0.1000001:
                    reason = "action_fallback"
                elif position_error > 0.1 or yaw_error > 0.2:
                    reason = "inconsistent_geometry"
                if reason is not None:
                    excluded.append(dict(i=int(i), j=int(j), reason=reason,
                                         position_error=position_error, yaw_error=yaw_error))
                    continue
            if kind == "temporal" or (distance < 0.105 and np.linalg.norm(rel[:2]) < 0.12):
                self.graph.add_edge(
                    i, j, weight=max(0.1, distance / 0.03 + yaw / 0.06), visual=kind != "temporal"
                )
        self.diagnostics.update(
            route_edges=self.graph.number_of_edges(),
            route_components=nx.number_connected_components(self.graph),
            excluded_temporal_route_edges=excluded,
            excluded_temporal_route_count=len(excluded),
        )

    def localize(self, feature, prior=None):
        candidates = self.retrieve(feature, k=32 if prior is None else 14)
        if prior is not None:
            prior = np.asarray(prior)
            d = np.linalg.norm(self.poses[:, :2] - prior[:2], axis=1)
            yaw = np.abs(wrap(self.poses[:, 2] - prior[2]))
            near = np.argsort(d + 0.13 * yaw)[:12].tolist()
            candidates = list(dict.fromkeys(near + candidates))
        answers = []
        for i in candidates:
            result = estimate_pose(self.features[i], feature)
            if result is None or result["error"] > 0.03 or not 0.90 < result["scale"] < 1.11:
                continue
            pose = compose(self.poses[i], result["pose"])
            close = (
                prior is not None
                and np.linalg.norm(pose[:2] - prior[:2]) < 0.22
                and abs(float(wrap(pose[2] - prior[2]))) < 0.6
            )
            if prior is not None and not close:
                continue
            minimum = 10 if close else 16
            if result["inliers"] < minimum:
                continue
            score = result["inliers"] / (1 + 40 * result["error"])
            if close:
                score *= 1.3
            answers.append(
                (
                    score,
                    dict(
                        pose=pose,
                        index=int(i),
                        inliers=int(result["inliers"]),
                        error=float(result["error"]),
                    ),
                )
            )
        if not answers:
            return None
        answers.sort(key=lambda x: x[0], reverse=True)
        best = answers[0][1]
        # Prefer a cluster supported by several independent keyframes when available.
        if len(answers) > 2:
            ranked = []
            for score, r in answers:
                support = sum(
                    min(s, 40)
                    for s, q in answers
                    if np.linalg.norm(r["pose"][:2] - q["pose"][:2]) < 0.10
                    and abs(float(wrap(r["pose"][2] - q["pose"][2]))) < 0.15
                )
                ranked.append((score + 0.25 * support, r))
            best = max(ranked, key=lambda x: x[0])[1]
        return best


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/515b23a3c14a"))
    parser.add_argument("--cache", type=Path, default=Path("cache/515b23a3c14a"))
    args = parser.parse_args()
    mapping = VisualMap(args.data, args.cache)
    target = cv2.imread(str(args.data / "target.jpg"))
    for k, im in enumerate(np.split(target, 4, axis=1)):
        f = extract_features(im, height_above_camera=0.14)
        result = mapping.localize(f)
        print(
            "target",
            k,
            None
            if result is None
            else {
                key: (value.tolist() if isinstance(value, np.ndarray) else value)
                for key, value in result.items()
            },
            flush=True,
        )
