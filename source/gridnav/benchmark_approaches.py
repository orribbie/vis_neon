"""Head-to-head benchmark of three genuinely distinct visual navigation paradigms.

Evaluates on the EXACT same seeded local maze & noisy exploration dataset (student_files=True,
zero ground truth provided to any agent) using identical runtime motion noise:
  1. Approach A (Course Baseline): Automated RootSIFT + k-means + VLAD topological graph + Dijkstra
  2. Approach B (Topological Visual Map): VisualMap keyframe graph + local RootSIFT servo (PerceptionAgent)
  3. Approach C (Metric Lattice SLAM + C99 A*): gridnav neon (v1) and neon_v4 (flagship)

Also measures goal localization accuracy of VLAD Top-1 vs Depth-Only vs Joint Vis-Geo on 51x51 (70594c50463a).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
import vis_nav_sim as sim
from vis_nav_sdk import Action, Agent, Observation, SessionInfo
from vis_nav_sdk.session import Camera, Limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source"))

from autonomous_agent import PerceptionAgent  # noqa: E402
from baseline_agent import (  # noqa: E402
    MIN_SHORTCUT_GAP,
    TEMPORAL_WEIGHT,
    VISUAL_WEIGHT_BASE,
    VISUAL_WEIGHT_SCALE,
)
from gridnav import agent as GA, observe as O, target as TG  # noqa: E402
from gridnav.sim_dry import rubric_points  # noqa: E402
from vlad import REVERSE, VLADExtractor, load_frames  # noqa: E402

ACTION_NAME_TO_ENUM = {
    "FORWARD": Action.FORWARD,
    "BACKWARD": Action.BACKWARD,
    "LEFT": Action.LEFT,
    "RIGHT": Action.RIGHT,
}


class AutoVLADBaselineAgent(Agent):
    """Autonomous execution wrapper around the exact course baseline_agent.py VLAD+Dijkstra graph."""

    def __init__(self, data_dir: Path, cache_dir: Path, n_clusters: int = 128, subsample: int = 5):
        self.data_dir = Path(data_dir)
        self.cache_dir = Path(cache_dir)
        self.frames, self.bounds = load_frames(self.data_dir, subsample=subsample)
        self.vlad = VLADExtractor(n_clusters=n_clusters, cache_dir=self.cache_dir / "vlad_base")
        self.database = self.vlad.fit(self.frames)
        self.graph = self._build_graph()
        self.goal_node = 0
        self.ticks = 0

    def _build_graph(self) -> nx.DiGraph:
        g = nx.DiGraph()
        for start, end in self.bounds:
            for i in range(start, end - 1):
                g.add_edge(i, i + 1, action=self.frames[i].action, weight=TEMPORAL_WEIGHT)
                g.add_edge(i + 1, i, action=REVERSE[self.frames[i].action], weight=TEMPORAL_WEIGHT)
        sim_mat = self.database @ self.database.T
        n = len(self.frames)
        for i in range(n):
            top = np.argsort(sim_mat[i])[::-1]
            added = 0
            for j in top:
                if abs(int(j) - i) < MIN_SHORTCUT_GAP:
                    continue
                if sim_mat[i, j] < 0.25:
                    break
                w = VISUAL_WEIGHT_BASE + VISUAL_WEIGHT_SCALE * (1.0 - float(sim_mat[i, j]))
                g.add_edge(i, int(j), action="FORWARD", weight=w)
                added += 1
                if added >= 3:
                    break
        return g

    def setup(self, info: SessionInfo):
        t0 = np.asarray(info.targets[0])
        vec = self.vlad.extract(t0)
        if vec is not None and np.linalg.norm(vec) > 0:
            sims = self.database @ vec
            self.goal_node = int(np.argmax(sims))
        else:
            self.goal_node = 0
        self.ticks = 0

    def act(self, obs: Observation):
        self.ticks += 1
        vec = self.vlad.extract(obs.image)
        if vec is None or np.linalg.norm(vec) == 0:
            return Action.FORWARD, 1
        sims = self.database @ vec
        cur = int(np.argmax(sims))
        if cur == self.goal_node and float(sims[cur]) > 0.65:
            return Action.CHECKIN
        try:
            path = nx.shortest_path(self.graph, cur, self.goal_node, weight="weight")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return Action.LEFT, 1
        if len(path) <= 1:
            return Action.CHECKIN
        act_name = self.graph.edges[path[0], path[1]].get("action", "FORWARD")
        return ACTION_NAME_TO_ENUM.get(act_name, Action.FORWARD), 1


def ensure_bgr(img: np.ndarray, is_rgb: bool) -> np.ndarray:
    arr = np.asarray(img)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if is_rgb else arr


def detect_rgb_output(world) -> bool:
    """Check whether Simulator.step() outputs RGB (needs RGB2BGR for OpenCV) or BGR."""
    f = world.render(*world.pose())
    sc_raw = O.extract(f)
    sc_bgr = O.extract(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    return int(np.isfinite(sc_bgr.depth).sum()) > int(np.isfinite(sc_raw.depth).sum())


def drive_agent(world, agent, info: SessionInfo, budget: int, need_rgb2bgr: bool) -> dict:
    agent.setup(info)
    frame = ensure_bgr(world.step(int(Action.IDLE), repeat=1)[-1], need_rgb2bgr)
    lats = []
    status = "budget_exhausted"
    while world.steps < budget:
        obs = Observation(image=frame, step=int(world.steps), steps_left=budget - int(world.steps))
        t0 = time.perf_counter()
        dec = agent.act(obs)
        lats.append((time.perf_counter() - t0) * 1000.0)
        act, rep = dec if isinstance(dec, tuple) else (dec, 1)
        act = Action(act)
        if act & Action.CHECKIN:
            status = "checkin"
            break
        if act & Action.QUIT:
            status = "quit"
            break
        rep = min(int(rep), int(info.limits.max_repeat), budget - int(world.steps))
        frame = ensure_bgr(world.step(int(act), repeat=rep)[-1], need_rgb2bgr)

    dist_m, head_deg = world.distance_heading()
    spl = float(world.spl()) if status == "checkin" else 0.0
    pts = rubric_points(dist_m, head_deg, spl) if status == "checkin" else 0.0
    lat = np.asarray(lats) if lats else np.zeros(1)
    return {
        "status": status,
        "points": float(pts),
        "spl": float(spl),
        "ticks": int(world.steps),
        "ref_ticks": int(world.oracle_steps() if callable(world.oracle_steps) else world.oracle_steps),
        "dist_cm": round(float(dist_m) * 100.0, 2),
        "head_deg": round(float(head_deg), 2),
        "think_s": round(float(lat.sum() / 1000.0), 2),
        "mean_ms": round(float(lat.mean()), 2),
        "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "max_ms": round(float(lat.max()), 1),
    }


def run_benchmark(seed: int = 202, routes: int = 3, capture_every: int = 3, budget: int = 1500):
    from gridnav.rgb_gauntlet import find_textures_dir; tex = sim.Textures(find_textures_dir())
    name = f"bench-approaches-s{seed}-r{routes}-c{capture_every}"
    data_dir = ROOT / "data" / name
    cache_dir = ROOT / "cache" / name
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not (data_dir / "target.jpg").exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        print(f"Recording local exploration dataset: {name} ...", flush=True)
        rec = sim.Simulator(tex, seed, msaa=4)
        rec.record(data_dir, routes=routes, seed=seed, capture_every=capture_every, noisy=True, student_files=True)
        del rec

    # Probe color order once
    probe = sim.Simulator(tex, seed, msaa=4)
    need_rgb2bgr = detect_rgb_output(probe)
    print(f"Simulator output needs RGB->BGR: {need_rgb2bgr}", flush=True)
    del probe

    def make_world_and_info():
        w = sim.Simulator(tex, seed, msaa=4, motion_noise=sim.DEFAULT_NOISE, motion_seed=42)
        t_imgs = [ensure_bgr(t, need_rgb2bgr) for t in w.targets()]
        cam = Camera(width=int(w.width), height=int(w.height), color_order="BGR",
                     encoding="raw", intrinsic_matrix=np.asarray(w.intrinsic_matrix))
        lim = Limits(max_steps=budget, max_repeat=int(sim.MAX_REPEAT), attempts_used=0,
                     attempts_allowed=None, silence_timeout_s=float("inf"),
                     grace_s=0.0, session_timeout_s=float("inf"))
        info = SessionInfo(session_id="local-bench", challenge={"id": name},
                           camera=cam, limits=lim, targets=t_imgs)
        return w, info, np.hstack(t_imgs)

    results = {}

    # 1. Approach A: Course Baseline (Automated VLAD Topological Graph + Dijkstra)
    print("\n--- Approach 1: Course Baseline (RootSIFT + VLAD Topological Graph) ---", flush=True)
    t0 = time.perf_counter()
    ag_vlad = AutoVLADBaselineAgent(data_dir, cache_dir, n_clusters=128, subsample=5)
    build_s = round(time.perf_counter() - t0, 2)
    w, info, _ = make_world_and_info()
    r_vlad = drive_agent(w, ag_vlad, info, budget, need_rgb2bgr)
    r_vlad["build_s"] = build_s
    results["vlad_baseline"] = r_vlad
    print("  RESULT:", r_vlad, flush=True)

    # 2. Approach B: Topological Visual Keyframe Map + Local RootSIFT Servo (PerceptionAgent)
    print("\n--- Approach 2: Topological VisualMap + Local RootSIFT Servo (PerceptionAgent) ---", flush=True)
    t0 = time.perf_counter()
    ag_vm = PerceptionAgent(data_dir, cache_dir / "visual_map", target_height=0.14)
    build_s = round(time.perf_counter() - t0, 2)
    w, info, _ = make_world_and_info()
    r_vm = drive_agent(w, ag_vm, info, budget, need_rgb2bgr)
    r_vm["build_s"] = build_s
    results["visual_map_topological"] = r_vm
    print("  RESULT:", r_vm, flush=True)

    # 3. Approach C1: Metric Lattice SLAM + Python Weighted A* (gridnav neon v1)
    for prof in ("neon", "neon_v4"):
        print(f"\n--- Approach 3 ({prof}): Metric Wall-Edge LiDAR Lattice SLAM + A* ---", flush=True)
        t0 = time.perf_counter()
        m = GA.prepare(data_dir, cache_dir / "gridnav", size=31, profile=prof, verbose=False)
        build_s = round(time.perf_counter() - t0, 2)
        w, info, t_strip = make_world_and_info()
        ag_gn = GA.GridNavAgent(m, None, max_ticks=budget, profile=prof, target_img=t_strip, log=lambda *a, **k: None)
        r_gn = drive_agent(w, ag_gn, info, budget, need_rgb2bgr)
        r_gn["build_s"] = build_s
        r_gn["plan_ticks"] = m.get("plan_ticks")
        results[f"gridnav_{prof}"] = r_gn
        print("  RESULT:", r_gn, flush=True)

    # 4. Real 51x51 (70594c50463a) Goal Retrieval Comparison: VLAD Top-1 vs Depth vs Vis-Geo
    print("\n--- Real 51x51 (70594c50463a) Target Localization Paradigm Comparison ---", flush=True)
    d51 = ROOT / "data" / "70594c50463a"
    c51 = ROOT / "cache" / "70594c50463a"
    z51 = np.load(c51 / "gridnav-map.npz")
    r0, c0 = int(z51["offset"][0]), int(z51["offset"][1])
    # Reference true goal from live 0.51 cm verified check-in (run 7146171f24c8 / 545f81b75788)
    m51_v4 = json.loads((c51 / "gridnav-mission-neon_v4.json").read_text())
    m51_v1 = json.loads((c51 / "gridnav-mission-neon.json").read_text())
    ref_goal = np.array([3.996, 6.600])  # verified live 51x51 goal

    t0 = time.perf_counter()
    frames51, _ = load_frames(d51, subsample=5)
    vlad51 = VLADExtractor(n_clusters=128, cache_dir=c51 / "vlad_bench")
    db51 = vlad51.fit(frames51)
    t_img51 = cv2.imread(str(d51 / "target.jpg"))
    views51 = TG.split_views(t_img51)
    # Match all 4 target views against VLAD database, take best similarity
    best_sim, best_f = -1.0, None
    for v_img in views51:
        qv = vlad51.extract(v_img)
        if qv is not None and np.linalg.norm(qv) > 0:
            sims = db51 @ qv
            bi = int(np.argmax(sims))
            if float(sims[bi]) > best_sim:
                best_sim = float(sims[bi])
                best_f = frames51[bi]
    vlad_s = round(time.perf_counter() - t0, 2)
    # Look up tracked map pose of best_f (if inside clean tracked prefix)
    vlad_err_m = None
    if best_f is not None:
        tname = f"traj_{best_f.trajectory}"
        fidx = int(best_f.path.stem)
        pk = f"poses_{tname}"
        if pk in z51.files and fidx < len(z51[pk]):
            px, py = z51[pk][fidx, 0] - 0.2 * c0, z51[pk][fidx, 1] - 0.2 * r0
            vlad_err_m = round(math.hypot(px - ref_goal[0], py - ref_goal[1]), 3)
    goal_cmp = {
        "vlad_top1_frame": str(best_f.path.relative_to(d51)) if best_f else None,
        "vlad_top1_sim": round(best_sim, 3),
        "vlad_err_m": vlad_err_m,
        "vlad_time_s": vlad_s,
        "depth_only_err_cm": round(math.hypot(m51_v1["goal"][0] - ref_goal[0], m51_v1["goal"][1] - ref_goal[1]) * 100, 2),
        "vis_geo_v4_err_cm": round(math.hypot(m51_v4["goal"][0] - ref_goal[0], m51_v4["goal"][1] - ref_goal[1]) * 100, 2),
        "vis_geo_v4_inliers": (m51_v4.get("visual_target") or {}).get("vis_inliers", 0),
    }
    results["goal_51x51_comparison"] = goal_cmp
    print("  51x51 GOAL LOC:", goal_cmp, flush=True)

    out_file = ROOT / "cache" / "approaches_benchmark.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full benchmark results to {out_file}", flush=True)


if __name__ == "__main__":
    run_benchmark()
