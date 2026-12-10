"""End-to-end RGB-rendered closed-loop gauntlet on fresh unseen random mazes (vis_nav_sim).

Exercises the ENTIRE online perception-to-action pipeline with ZERO mocked sensors:
  - Real textured 320x240 RGB frames rendered by vis_nav_sim every tick
  - Real observe.py monocular wall-edge depth extraction
  - Real EKF scan-to-map localization + jump rejection + wall-contact backup
  - Real RootSIFT + Direct SE(2) Photometric Goal Servoing against real rendered target views
  - Real noisy simulator kinematics and wall-scrape physics on unseen 21x21..51x51 mazes

    python source/gridnav/rgb_gauntlet.py --profiles neon,neon_v3
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import vis_nav_sim
from vis_nav_sdk import Action, Observation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source"))

from gridnav import planner as PL, target as TG  # noqa: E402
from gridnav.agent import PROFILES, GridNavAgent  # noqa: E402
from gridnav.sim_dry import rubric_points  # noqa: E402


def find_textures_dir() -> str:
    for cand in [
        os.environ.get("VIS_NAV_TEXTURES"),
        str(Path(__file__).resolve().parents[3] / ".cache/vis-nav/textures-9c513725012e/textures"),
    ]:
        if cand and Path(cand).exists():
            return cand
    for base in (Path(__file__).resolve().parents[3], Path.home() / ".cache"):
        for p in base.rglob("textures"):
            if p.is_dir() and any(p.glob("*.*")):
                return str(p)
    raise FileNotFoundError("Could not locate vis_nav_sim textures directory")


def run_rgb_episode(tex, size: int, seed: int, profile: str, motion_seed: int = 100):
    sim = vis_nav_sim.Simulator(
        tex, seed=seed, motion_noise=vis_nav_sim.DEFAULT_NOISE,
        motion_seed=motion_seed, rows=size, cols=size,
    )
    sim.reset()
    occ = sim.occupancy.astype(float)
    known = np.ones_like(occ, dtype=bool)
    start = tuple(float(v) for v in sim.pose())
    # Get real 4-view RGB target photos from simulator (converted RGB->BGR for OpenCV)
    t_rgb = sim.targets() if callable(sim.targets) else sim.targets
    t_bgr = [cv2.cvtColor(np.asarray(v), cv2.COLOR_RGB2BGR) for v in t_rgb]
    target_strip = np.hstack(t_bgr)

    # Localize goal purely from rendered target.jpg (zero ground-truth goal pose!)
    tg = TG.localize(occ, target_strip)
    goal = tuple(float(v) for v in tg["pose"])

    cfg = PROFILES[profile]
    clear = PL.Clearance(occ)
    p = PL.plan_route(
        occ, start, goal, clr=cfg["clearance"], pos_tol=cfg["plan_pos_tol"],
        yaw_tol=cfg["plan_yaw_tol"], eps=cfg.get("plan_eps", 1.0), clear=clear,
        clr_pref=cfg.get("clr_pref", 0.0), clr_weight=cfg.get("clr_weight", 0.0),
    )
    mission = {
        "start": list(start), "goal": list(goal), "goal_cell": list(tg["cell"]),
        "goal_cost": float(tg["cost"]), "clearance": cfg["clearance"],
        "plan_ticks": p.get("ticks"), "actions": p.get("actions"),
        "poses": p.get("poses"), "route": p.get("route"), "profile": profile,
        "optimistic_opened": [], "occ": occ, "known": known,
    }
    ref = int(sim.oracle_steps() if callable(sim.oracle_steps) else sim.oracle_steps)
    max_ticks = max(1500, 3 * int(p.get("ticks") or 600))

    ag = GridNavAgent(mission, None, max_ticks=max_ticks, profile=profile, target_img=target_strip,
                      ref_ticks=ref)
    ag.setup(SimpleNamespace(targets=t_bgr))

    lats = []
    min_clr = 9.0
    ticks = 0
    checked_in = False
    while ticks < max_ticks:
        img_bgr = cv2.cvtColor(sim.render(*sim.pose()), cv2.COLOR_RGB2BGR)
        t0 = time.perf_counter()
        dec = ag.act(Observation(image=img_bgr, step=ticks, steps_left=max_ticks - ticks))
        lats.append((time.perf_counter() - t0) * 1000.0)
        act, rep = dec if isinstance(dec, tuple) else (dec, 1)
        if int(act) & int(Action.CHECKIN):
            checked_in = True
            break
        for _ in range(rep):
            sim.step(int(act))
            ticks += 1
            px, py, _ = sim.pose()
            min_clr = min(min_clr, clear.at(px, py))

    dist_m, head_deg = sim.distance_heading()
    spl = float(sim.spl()) if checked_in else 0.0
    pts = rubric_points(dist_m, head_deg, spl) if checked_in else 0.0
    lat = np.array(lats) if lats else np.zeros(1)
    dvo_hits = sum(1 for r in ag.trace if r.get("direct"))
    rej = sum(1 for r in ag.trace if r.get("loc", {}).get("rejected"))
    return dict(
        size=size, seed=seed, profile=profile, pts=pts, spl=spl, ticks=ticks, ref=ref,
        plan_ticks=p.get("ticks"), dist_cm=dist_m * 100.0, head_deg=head_deg,
        min_clr_cm=min_clr * 100.0, replans=ag.replans, repairs=ag.repairs,
        rej=rej, photo_f=dvo_hits,
        think_s=float(lat.sum() / 1000.0), mean_ms=float(lat.mean()),
        p95_ms=float(np.percentile(lat, 95)), max_ms=float(lat.max()),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profiles", default="neon,neon_v3")
    ap.add_argument("--cases", default="21:101,31:202,41:303,51:404",
                    help="comma-separated size:seed unseen maze cases")
    a = ap.parse_args()
    tex = vis_nav_sim.Textures(find_textures_dir())
    profiles = [p.strip() for p in a.profiles.split(",")]
    cases = [(int(s.split(":")[0]), int(s.split(":")[1])) for s in a.cases.split(",")]

    print(f"=== FULL RGB-RENDERED UNSEEN-MAZE CLOSED-LOOP GAUNTLET ({len(cases)} unseen mazes) ===", flush=True)
    by_p = {p: [] for p in profiles}
    for size, seed in cases:
        print(f"\n--- Unseen {size}x{size} maze (seed={seed}) ---", flush=True)
        for prof in profiles:
            r = run_rgb_episode(tex, size, seed, prof, motion_seed=seed + 77)
            by_p[prof].append(r)
            print(f"  {prof:8s} | {r['pts']:4.1f}/10 SPL={r['spl']:.3f} | dist={r['dist_cm']:4.2f}cm head={r['head_deg']:4.2f}deg "
                  f"| ticks={r['ticks']:4d}(plan {r['plan_ticks']}, ref {r['ref']}) | minClr={r['min_clr_cm']:4.1f}cm "
                  f"| rep={r['replans']:2d}({r['repairs']}r) rej={r['rej']} ph={r['photo_f']:2d} "
                  f"| think={r['think_s']:4.2f}s mean={r['mean_ms']:4.1f}ms p95={r['p95_ms']:4.1f}ms max={r['max_ms']:5.0f}ms",
                  flush=True)

    print("\n=== RGB GAUNTLET SUMMARY ===", flush=True)
    for prof in profiles:
        rs = by_p[prof]
        print(f"  {prof:8s} | 10/10={sum(r['pts']==10.0 for r in rs)}/{len(rs)} | "
              f"med_dist={np.median([r['dist_cm'] for r in rs]):.2f}cm | "
              f"med_head={np.median([r['head_deg'] for r in rs]):.2f}deg | "
              f"mean_ticks={np.mean([r['ticks'] for r in rs]):.1f} | "
              f"min_clr={np.min([r['min_clr_cm'] for r in rs]):.1f}cm | "
              f"mean_think={np.mean([r['think_s'] for r in rs]):.2f}s | "
              f"worst_max={np.max([r['max_ms'] for r in rs]):.0f}ms", flush=True)


if __name__ == "__main__":
    main()
