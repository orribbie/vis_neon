"""Local end-to-end test of the grid-map agent on a seeded simulator maze.

Records exploration like the challenge's (2 routes, a frame every 3 ticks), runs the
whole offline pipeline on it, then drives the noisy simulator. Check-in is intercepted;
nothing is sent anywhere.

    python source/gridnav/run_local_grid.py --seed 21 --motion-seed 1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vis_nav_sim as sim  # noqa: E402
from vis_nav_sdk import Action, Observation  # noqa: E402

from gridnav.agent import GridNavAgent, parse_size, prepare  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--motion-seed", type=int, default=1)
    ap.add_argument("--budget", type=int, default=1200)
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--profile", default="v1")
    ap.add_argument("--size", type=parse_size, default=None, metavar="auto|N",
                    help="maze size override for the map build (default: auto-inferred)")
    a = ap.parse_args()
    tex = sim.Textures.find(download=False)
    name = f"local-grid-{a.seed}-r2-c3"
    data = a.root / name
    if not (data / "target.jpg").exists():
        rec = sim.Simulator(tex, a.seed, msaa=4)
        rec.record(data, routes=2, seed=a.seed, capture_every=3, noisy=True, student_files=True)
        del rec
    cache = a.cache / name
    t0 = time.time()
    m = prepare(data, cache, profile=a.profile, size=a.size)
    prep_s = time.time() - t0
    world = sim.Simulator(tex, a.seed, msaa=4, motion_noise=sim.DEFAULT_NOISE, motion_seed=a.motion_seed)
    # offline checks against truth (evaluation only)
    gt_occ = world.occupancy
    cand = np.ones_like(gt_occ)
    cand[1::2, 1::2] = False
    map_err = int((((m["occ"] > 0.5) != gt_occ) & cand).sum())
    tx, ty, tyaw = world.target
    goal_err = float(np.hypot(m["goal"][0] - tx, m["goal"][1] - ty))
    run_dir = cache / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}-{a.profile}-ms{a.motion_seed}"
    from types import SimpleNamespace

    def served(img):        # the server sends JPEG frames
        return cv2.imdecode(np.frombuffer(world.jpeg(img), np.uint8), cv2.IMREAD_COLOR)

    from gridnav import quality as Q
    ref = Q.oracle_steps(m["occ"], m["start"], m["goal_cell"], m["goal"][2])   # map-based, not ground truth
    agent = GridNavAgent(m, run_dir, max_ticks=3000, profile=a.profile, ref_ticks=ref)
    agent.setup(SimpleNamespace(targets=[served(t) for t in world.targets()]))
    frame = served(world.initial_frame())
    status = "budget"
    think, think_max = 0.0, 0.0
    while world.steps < a.budget:
        t_act = time.perf_counter()
        dec = agent.act(Observation(image=frame, step=int(world.steps), steps_left=a.budget - int(world.steps)))
        dt_act = time.perf_counter() - t_act
        think, think_max = think + dt_act, max(think_max, dt_act)
        act, rep = dec if isinstance(dec, tuple) else (dec, 1)
        if int(act) & int(Action.CHECKIN):
            status = "checkin"
            break
        frame = served(world.step(int(act), repeat=int(rep))[-1])
    dist, head = world.distance_heading()
    agent.finish(None)
    ticks = int(world.steps)
    spl = min(1.0, world.oracle_steps / max(ticks, 1)) if dist <= 0.2 and abs(head) <= 20 else 0.0
    rep = {"seed": a.seed, "motion_seed": a.motion_seed, "status": status, "ticks": ticks,
           "oracle": world.oracle_steps, "plan_ticks": m["plan_ticks"], "distance_m": dist,
           "heading_deg": head, "spl": spl, "replans": agent.replans, "repairs": agent.repairs,
           "profile": a.profile, "think_s": round(think, 1), "think_max_s": round(think_max, 2),
           "map_errors": map_err,
           "goal_err_m": goal_err, "prep_s": round(prep_s, 1), "run_dir": str(run_dir)}
    print("LOCAL GRID RESULT", json.dumps(rep), flush=True)
    (run_dir / "result.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
