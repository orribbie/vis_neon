"""Automatic navigation using a visual keyframe map and image-derived wall geometry.

Only RGB observations, target views, exploration frames, and recorded actions are used.
Ground-truth simulator state is never an input to this agent.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
from vis_nav_sdk import Action, Agent
from wall_localization import estimate_pose, extract_features, wall_scan


def wrap(angle):
    return (float(angle) + np.pi) % (2 * np.pi) - np.pi


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def compose(a, b):
    return np.r_[np.asarray(a[:2]) + rotation(a[2]) @ np.asarray(b[:2]), wrap(a[2] + b[2])]


def motion_toward(vector, *, final_heading=None, max_repeat=5, allow_reverse=True):
    """Choose a short forward/reverse/turn command from local right/forward displacement."""
    vector = np.asarray(vector, dtype=float)
    distance = float(np.linalg.norm(vector))
    if distance < 0.075 and final_heading is not None:
        error = wrap(final_heading)
        if abs(error) < 0.05:
            return Action.CHECKIN, 1
        return (Action.LEFT if error > 0 else Action.RIGHT), max(
            1, min(max_repeat, round(abs(error) / 0.06))
        )
    angle = math.atan2(-vector[0], vector[1])
    backward = allow_reverse and abs(angle) > np.pi / 2
    if backward:
        angle = wrap(angle + np.pi)
    if abs(angle) > 0.065:
        return (Action.LEFT if angle > 0 else Action.RIGHT), max(
            1, min(max_repeat, round(abs(angle) / 0.06))
        )
    ticks = max(1, min(max_repeat, round(max(0.02, distance - 0.025) / 0.03)))
    return (Action.BACKWARD if backward else Action.FORWARD), ticks


def route_motion_toward(vector, max_repeat=4):
    """Aim inside the waypoint arrival disk, preserving room for pose noise."""
    vector = np.asarray(vector, dtype=float)
    distance = float(np.linalg.norm(vector))
    bearing = math.atan2(-vector[0], vector[1])
    radius = 0.045  # Original waypoint acceptance is 0.065 m.
    cone = math.asin(min(1.0, radius / max(distance, radius)))
    turn_needed = max(0.0, abs(bearing) - cone)
    if turn_needed > 0.025:
        action = Action.LEFT if bearing > 0 else Action.RIGHT
        # Ceil turns into the disk, away from its unstable tangency boundary.
        return action, max(1, min(max_repeat, math.ceil(turn_needed / 0.06)))
    if vector[1] <= 0 or abs(vector[0]) >= radius:
        return motion_toward(vector, max_repeat=max_repeat, allow_reverse=False)
    entry = vector[1] - math.sqrt(max(0.0, radius**2 - vector[0]**2))
    travel = max(0.03, entry + 0.012)
    repeat = max(1, min(max_repeat, round(travel / 0.03)))
    return Action.FORWARD, repeat


def segment_clear(points, target, radius=0.045):
    """Whether the visible wall point cloud intersects a short swept robot footprint."""
    target = np.asarray(target, float)
    length = float(np.linalg.norm(target))
    if length < 0.03:
        return True
    if target[1] <= 0 or abs(math.atan2(target[0], target[1])) > 0.95:
        return False
    if len(points) == 0:
        return False
    # Missing silhouettes are unknown, especially for very close walls. Require
    # actual rays along the intended direction before interpreting free space.
    bearing = math.atan2(target[0], target[1])
    bearings = np.arctan2(points[:, 0], points[:, 1])
    if np.count_nonzero(np.abs(bearings - bearing) < 0.05) < 2:
        return False
    direction = target / length
    along = points @ direction
    closest = np.clip(along, 0, length)[:, None] * direction
    clearance = np.linalg.norm(points - closest, axis=1)
    return not np.any((along > 0.025) & (clearance < radius))


def visible_swept_segment(points, target, radius=0.075):
    """Require observed rays over the footprint, then reject swept wall hits."""
    target = np.asarray(target, float)
    length = float(np.linalg.norm(target))
    if length < 0.14 or target[1] <= 0 or len(points) == 0:
        return False
    bearing = math.atan2(target[0], target[1])
    half_width = math.atan2(radius, length)
    angles = np.linspace(bearing-half_width, bearing+half_width,
                         max(3, int(math.ceil(2*half_width/0.04))+1))
    rays = np.arctan2(points[:, 0], points[:, 1])
    if any(np.min(np.abs(rays-angle)) > 0.04 for angle in angles):
        return False
    return segment_clear(points, target, radius=radius)


class PerceptionAgent(Agent):
    def __init__(self, data_dir, cache_dir, *, run_dir=None, target_height=0.14):
        from visual_map import VisualMap

        self.map = VisualMap(Path(data_dir), Path(cache_dir))
        self.run_dir = Path(run_dir) if run_dir else Path(cache_dir) / "latest-run"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log = (self.run_dir / "navigation.jsonl").open("w", buffering=1)
        self.camera = None
        self.target_height = float(target_height)
        if self.target_height <= 0:
            raise ValueError("target_height must be positive")
        self.goal = None
        self.pose = None
        self.target_features = []
        self.previous_step = 0
        self.previous_command = (Action.IDLE, 0)
        self.lost = 0
        self.calls = 0
        self.goal_nodes = []
        self.route = []
        self.route_initialized = False
        self.info = None
        self.last_index = None
        self.stalled = 0
        self.active_waypoint = None
        self.active_index = None
        self.previous_features = None

    def setup(self, info):
        self.info = info
        self.camera = np.asarray(info.camera.intrinsic_matrix)
        self.target_features = [
            extract_features(im, self.camera, height_above_camera=self.target_height) for im in info.targets
        ]
        goal_candidates = []
        for view, feat in enumerate(self.target_features):
            found = self.map.localize(feat)
            if found is None:
                continue
            pose = np.asarray(found["pose"], float).copy()
            pose[2] = wrap(pose[2] - view * np.pi / 2)
            goal_candidates.append((pose, int(found["index"]), int(found["inliers"])))
        if not goal_candidates:
            raise RuntimeError(
                "None of the target views could be localized in the exploration data"
            )
        best = max(
            goal_candidates,
            key=lambda c: sum(
                d[2]
                for d in goal_candidates
                if np.linalg.norm(c[0][:2] - d[0][:2]) < 0.15
                and abs(wrap(c[0][2] - d[0][2])) < 0.25
            ),
        )
        good = [
            c
            for c in goal_candidates
            if np.linalg.norm(c[0][:2] - best[0][:2]) < 0.15
            and abs(wrap(c[0][2] - best[0][2])) < 0.25
        ]
        weights = np.array([c[2] for c in good], float)
        xy = np.average([c[0][:2] for c in good], axis=0, weights=weights)
        heading = math.atan2(
            sum(w * math.sin(c[0][2]) for w, c in zip(weights, good)),
            sum(w * math.cos(c[0][2]) for w, c in zip(weights, good)),
        )
        self.goal = np.r_[xy, heading]
        # End the route at exploration poses physically near the estimated goal.
        # A descriptor match alone can be a distant view down the same corridor.
        distances = np.linalg.norm(self.map.poses[:, :2] - xy, axis=1)
        nearest = np.argsort(distances)
        cutoff = max(0.07, float(distances[nearest[0]]) + 0.035)
        target_scans = [wall_scan(im, self.camera, height_above_camera=self.target_height) for im in info.targets]
        self.target_scans = target_scans
        self.goal_nodes = []
        for index in nearest[:80]:
            if distances[index] > max(0.3, cutoff):
                break
            vector = rotation(-self.goal[2]) @ (self.map.poses[index, :2] - xy)
            visible = distances[index] < 0.045 or any(
                segment_clear(scan, rotation(-view * np.pi / 2) @ vector)
                for view, scan in enumerate(target_scans)
            )
            if visible:
                self.goal_nodes.append(int(index))
                if len(self.goal_nodes) >= 24:
                    break
        if not self.goal_nodes:
            raise RuntimeError("No exploration waypoint has a visible connection to the goal")
        self.goal_costs, self.goal_paths = nx.multi_source_dijkstra(
            self.map.graph, self.goal_nodes, weight="weight"
        )
        self.pose = None
        self.previous_step = 0
        self.previous_command = (Action.IDLE, 0)
        self.lost = self.calls = self.stalled = 0
        self.last_index = None
        self.route = []
        self.route_initialized = False
        self.active_waypoint = None
        self.active_index = None
        self.previous_features = None
        print(
            "Goal localization:",
            json.dumps({"pose": self.goal.tolist(), "views": len(good), "nodes": self.goal_nodes}),
            flush=True,
        )
        (self.run_dir / "goal.json").write_text(
            json.dumps(
                {
                    "pose": self.goal.tolist(),
                    "candidates": [
                        {"pose": c[0].tolist(), "index": c[1], "inliers": c[2]}
                        for c in goal_candidates
                    ],
                },
                indent=2,
            )
        )

    def _predict(self, step):
        if self.pose is None:
            return None
        pose = self.pose.copy()
        ticks = int(step - self.previous_step)
        action = self.previous_command[0]
        turn = (bool(action & Action.LEFT) - bool(action & Action.RIGHT)) * 0.06 * ticks
        direction = int(bool(action & Action.FORWARD)) - int(bool(action & Action.BACKWARD))
        if direction < 0:
            turn *= -1
        pose[:2] += rotation(pose[2] + turn / 2) @ np.array([0, direction * 0.03 * ticks])
        pose[2] = wrap(pose[2] + turn)
        return pose

    def _goal_relative(self, features):
        results = []
        for view, target in enumerate(self.target_features):
            found = estimate_pose(target, features)
            if found is None or found["inliers"] < 12:
                continue
            relative = compose(np.array([0, 0, view * np.pi / 2]), found["pose"])
            results.append((relative, found))
        if not results:
            return None

        def agrees(a, b):
            return np.linalg.norm(a[:2] - b[:2]) < 0.08 and abs(wrap(a[2] - b[2])) < 0.15

        pose, found = max(
            results, key=lambda x: sum(y[1]["inliers"] for y in results if agrees(x[0], y[0]))
        )
        consistent = [r for r in results if agrees(pose, r[0])]
        if len(consistent) == 1:
            other = max([r[1]["inliers"] for r in results if r[1] is not found] or [0])
            if found["inliers"] < max(18, 2 * other) or found["error"] > 0.025:
                return None
        return pose, found

    def _waypoint_vector(self, features):
        # Use direct RGB geometry for the active waypoint whenever possible;
        # the global map supplies route order, while this avoids map drift.
        if self.active_index is not None:
            match = estimate_pose(self.map.features[self.active_index], features)
            if match is not None and match["inliers"] >= 12 and match["error"] < 0.025:
                vector = rotation(-match["pose"][2]) @ -match["pose"][:2]
                # Keep the visual correction when the next turn hides this
                # reference image; switching back to its uncorrected map
                # position can otherwise reverse the requested turn.
                self.active_waypoint = self.pose[:2] + rotation(self.pose[2]) @ vector
                return vector
        return rotation(-self.pose[2]) @ (self.active_waypoint - self.pose[:2])

    def _select_visible_route_waypoint(self, features, scan):
        """Select once per completed waypoint, along an existing clear route prefix.

        A live RGB match measures the destination from the current robot pose.
        The graph and intervening positions constrain this to a short, nearly
        straight portion of the existing route. Unknown space is rejected.
        """
        self.lookahead_skipped_hops = 0
        route_points = [(i, np.asarray(self.map.poses[i, :2])) for i in self.route]
        route_points.append((None, self.goal[:2]))
        first = next((k for k, (_, point) in enumerate(route_points)
                      if np.linalg.norm(point-self.pose[:2]) >= 0.065), None)
        if first is None:
            return None, self.goal[:2].copy()
        first_index, first_point = route_points[first]
        selected = first_index, first_point.copy()
        if first_index is None:
            return selected
        vectors = []
        arclength = 0.0
        last_point = self.pose[:2]
        previous_index = None
        for offset, (index, point) in enumerate(route_points[first:first+25]):
            if index is None:
                break  # Final arrival remains controlled by the original servo.
            if previous_index is not None and not self.map.graph.has_edge(previous_index, index):
                break
            previous_index = index
            arclength += float(np.linalg.norm(point-last_point))
            last_point = point
            mapped = rotation(-self.pose[2]) @ (point-self.pose[:2])
            vectors.append(mapped)
            distance = float(np.linalg.norm(mapped))
            if arclength > 0.55 or distance > 0.45:
                break
            if offset == 0 or distance < 0.14 or mapped[1] <= 0:
                continue
            match = estimate_pose(self.map.features[index], features)
            if (match is None or match['inliers'] < 18 or match['error'] >= 0.02
                    or not 0.90 < match.get('scale', 1.0) < 1.11):
                continue
            vector = rotation(-match['pose'][2]) @ -match['pose'][:2]
            length = float(np.linalg.norm(vector))
            if not 0.14 <= length <= 0.40 or np.linalg.norm(vector-mapped) > 0.08:
                continue
            if arclength > 1.35*length + 0.03:
                continue
            direction = vector / length
            along = np.array(vectors) @ direction
            lateral = np.linalg.norm(np.array(vectors)-along[:, None]*direction, axis=1)
            if (np.any(lateral > 0.055) or np.any(along < -0.02)
                    or np.any(along > length+0.055) or np.any(np.diff(along) < -0.025)):
                continue
            if not visible_swept_segment(scan, vector):
                continue
            selected = index, self.pose[:2] + rotation(self.pose[2]) @ vector
            self.lookahead_skipped_hops = offset
        return selected

    def act(self, obs):
        self.calls += 1
        features = extract_features(obs.image, self.camera)
        predicted = self._predict(obs.step)
        if self.previous_features is not None and self.pose is not None:
            odometry = estimate_pose(self.previous_features, features)
            if odometry is not None and odometry["inliers"] >= 12 and odometry["error"] < 0.025:
                delta = odometry["pose"]
                if np.linalg.norm(delta[:2]) < 0.3 and abs(delta[2]) < 0.8:
                    predicted = compose(self.pose, delta)
        self.previous_features = features
        found = self.map.localize(features, prior=None if self.lost >= 3 else predicted)
        prior_pose = self.pose.copy() if self.pose is not None else None
        if found is None:
            self.lost += 1
            self.pose = predicted
        else:
            measured = np.asarray(found["pose"], float)
            if predicted is not None and self.lost < 3:
                self.pose = np.r_[
                    0.75 * predicted[:2] + 0.25 * measured[:2],
                    wrap(predicted[2] + 0.25 * wrap(measured[2] - predicted[2])),
                ]
            else:
                self.pose = measured
                if prior_pose is not None and self.lost >= 3:
                    # Reattach the route after a global location correction.
                    # The previous waypoint was corrected in the old frame.
                    self.route = []
                    self.route_initialized = False
                    self.active_waypoint = None
                    self.active_index = None
                    self.stalled = 0
            self.last_index = int(found["index"])
            self.lost = 0
        if self.lost >= 60:
            return self._emit(obs, Action.QUIT, 1, "localization-failed", found)
        if self.pose is None or self.lost >= 4:
            return self._emit(obs, Action.LEFT, 5, "relocalize", found)
        if prior_pose is not None and self.previous_command[0] in (Action.FORWARD, Action.BACKWARD):
            if np.linalg.norm(prior_pose[:2] - self.pose[:2]) < 0.006:
                self.stalled += 1
            else:
                self.stalled = 0
        scan = wall_scan(obs.image, self.camera)
        direct = self._goal_relative(features)
        goal_distance = float(np.linalg.norm(self.goal[:2] - self.pose[:2]))
        if direct is not None and goal_distance < 0.7:
            relative, quality = direct
            actual_distance = float(np.linalg.norm(relative[:2]))
            desired = rotation(-relative[2]) @ -relative[:2]
            goal_segment_visible = actual_distance < 0.045 or any(
                segment_clear(target_scan, rotation(-view * np.pi / 2) @ relative[:2])
                for view, target_scan in enumerate(self.target_scans)
            )
            if (
                actual_distance < 0.35
                and goal_segment_visible
                and (actual_distance < 0.08 or segment_clear(scan, desired))
            ):
                action, repeat = motion_toward(desired, final_heading=-relative[2], max_repeat=3)
                return self._emit(
                    obs,
                    action,
                    repeat,
                    "goal-servo",
                    found,
                    {
                        "goal_relative": relative.tolist(),
                        "goal_inliers": quality["inliers"],
                        "goal_error": quality["error"],
                    },
                )
        if direct is None and goal_distance < 0.07:
            # Reacquire a target view at the goal before making a check-in claim.
            heading_error = wrap(self.goal[2] - self.pose[2])
            if abs(heading_error) > 0.08:
                action = Action.LEFT if heading_error > 0 else Action.RIGHT
                repeat = min(3, max(1, round(abs(heading_error) / 0.06)))
            else:
                action, repeat = Action.LEFT, 3
            return self._emit(obs, action, repeat, "goal-view-search", found)
        if self.last_index is None:
            return self._emit(obs, Action.LEFT, 4, "no-map-index", found)
        # A reference image may have matched from farther down a corridor.
        # Attach the current continuous pose to a nearby visible graph node,
        # rather than blindly backtracking to the image's recording position.
        distances = np.linalg.norm(self.map.poses[:, :2] - self.pose[:2], axis=1)
        choices = []
        for index in np.argsort(distances)[:40]:
            index = int(index)
            if distances[index] > 0.16 or index not in self.goal_costs:
                continue
            vector = rotation(-self.pose[2]) @ (self.map.poses[index, :2] - self.pose[:2])
            if distances[index] > 0.055 and not segment_clear(scan, vector):
                continue
            turn = (
                0.0 if distances[index] < 0.055 else abs(math.atan2(-vector[0], vector[1])) / 0.06
            )
            choices.append((self.goal_costs[index] + distances[index] / 0.03 + turn, index))
        if choices:
            start_index = min(choices)[1]
        elif self.last_index in self.goal_paths:
            start_index = self.last_index
        elif self.route_initialized and self.route:
            # A valid visual match can belong to another graph component.
            # Continue the committed route while its pose tracking is intact.
            # Global relocalization already clears this route above.
            start_index = self.route[0]
        else:
            return self._emit(obs, Action.LEFT, 5, "disconnected-map", found)
        if not self.route_initialized:
            self.route = list(reversed(self.goal_paths[start_index]))
            self.route_initialized = True

        if (
            self.active_waypoint is not None
            and np.linalg.norm(self._waypoint_vector(features)) < 0.065
        ):
            if self.active_index in self.route:
                self.route = self.route[self.route.index(self.active_index) + 1 :]
            self.active_waypoint = None
            self.active_index = None
        if self.active_waypoint is None:
            # Commit to the next route point until it is reached. Re-selecting a
            # lookahead point after every turn can alternate between two corners.
            self.active_index, self.active_waypoint = self._select_visible_route_waypoint(
                features, scan
            )
        if self.active_waypoint is None:
            self.active_waypoint = self.goal[:2].copy()
            self.active_index = None
        chosen = self._waypoint_vector(features)
        action, repeat = route_motion_toward(chosen, max_repeat=4)
        if action == Action.FORWARD and not segment_clear(scan, np.array([0.0, repeat * 0.03])):
            if repeat > 1 and segment_clear(scan, np.array([0.0, 0.03])):
                repeat = 1
            else:
                # Turn toward the requested waypoint; next observation reassesses clearance.
                action = Action.LEFT if chosen[0] < 0 else Action.RIGHT
                repeat = 2
        if self.stalled >= 4:
            action = Action.LEFT if chosen[0] < 0 else Action.RIGHT
            repeat = 4
            self.stalled = 0
        return self._emit(
            obs,
            action,
            repeat,
            "route",
            found,
            {
                "waypoint_local": chosen.tolist(),
                "waypoint_index": self.active_index,
                "lookahead_skipped_hops": getattr(self, "lookahead_skipped_hops", 0),
                "route_hops": len(self.route),
                "goal_distance": goal_distance,
            },
        )

    def _emit(self, obs, action, repeat, mode, found, extra=None):
        repeat = max(1, min(int(repeat), int(self.info.limits.max_repeat), max(1, obs.steps_left)))
        record = {
            "step": int(obs.step),
            "mode": mode,
            "action": action.name,
            "repeat": repeat,
            "pose": self.pose.tolist() if self.pose is not None else None,
            "index": self.last_index,
            "lost": self.lost,
        }
        if found:
            record.update(inliers=int(found["inliers"]), error=float(found["error"]))
        if extra:
            record.update(extra)
        self.log.write(json.dumps(record) + "\n")
        if self.calls % 10 == 1 or action == Action.CHECKIN:
            print(json.dumps(record), flush=True)
        if self.calls % 5 == 1 or action == Action.CHECKIN:
            cv2.imwrite(str(self.run_dir / f"{obs.step:05d}.jpg"), obs.image)
        self.previous_step = int(obs.step)
        self.previous_command = action, repeat
        if action in (Action.CHECKIN, Action.QUIT):
            return action
        return action, repeat

    def finish(self, result):
        payload = asdict(result) if result is not None else None
        (self.run_dir / "result.json").write_text(json.dumps(payload, indent=2))
        print("RESULT", json.dumps(payload), flush=True)
        self.log.flush()
