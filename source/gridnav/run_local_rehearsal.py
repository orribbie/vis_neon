"""Local dress rehearsal of the final-challenge pipeline on a seeded simulator maze.

Like run_local_grid.py, but every recording knob that matters for the final is a flag:
maze size, number of exploration routes and ticks per recorded frame. The defaults mirror
the 41x41 practice challenge (fa948e96c322): 41x41, 3 routes, one frame per tick
(~27K frames). Runs the whole offline pipeline from scratch (preflight, auto-size map
build, goal localization, plan), scores the map and goal against the simulator's ground
truth, then drives the noisy simulator. Check-in is intercepted; nothing is sent anywhere
and no credentials are loaded.

    python source/gridnav/run_local_rehearsal.py --seed 303 --profile neon_v4
    python source/gridnav/run_local_rehearsal.py --seed 303 --size 41 --routes 3 --capture-every 1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vis_nav_sim as sim  # noqa: E402
from vis_nav_sdk import Action, Observation  # noqa: E402

from gridnav import quality as Q  # noqa: E402
from gridnav.agent import PROFILES, GridNavAgent, parse_size, prepare  # noqa: E402
from gridnav.make_run_video import FrameSaver, render as render_video  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True, help="maze seed")
    ap.add_argument("--maze-size", type=int, default=41, help="simulator maze rows=cols (odd)")
    ap.add_argument("--routes", type=int, default=3, help="exploration routes to record")
    ap.add_argument("--capture-every", type=int, default=1, help="ticks per recorded frame")
    ap.add_argument("--motion-seed", type=int, default=1)
    ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--profile", default="neon_v4",
                    help="profile, or a comma-separated list driven one after another on the same map")
    ap.add_argument("--size", type=parse_size, default=None, metavar="auto|N",
                    help="maze size given to the map build (default: auto-inferred, as for the final)")
    ap.add_argument("--frames-every", type=int, default=1, metavar="N",
                    help="save every Nth camera frame to the run folder (0 = none)")
    ap.add_argument("--no-video", action="store_true", help="do not render run-video.mp4")
    a = ap.parse_args()

    tex = sim.Textures.find(download=False)
    name = f"rehearsal-{a.maze_size}-s{a.seed}-r{a.routes}-c{a.capture_every}"
    data = a.root / name
    t_rec = 0.0
    if not (data / "target.jpg").exists():
        t0 = time.time()
        rec = sim.Simulator(tex, a.seed, msaa=4, rows=a.maze_size, cols=a.maze_size)
        rec.record(data, routes=a.routes, seed=a.seed, capture_every=a.capture_every,
                   noisy=True, student_files=True)
        del rec
        t_rec = time.time() - t0
    n_frames = {p.name: len(json.loads((p / "data_info.json").read_text()))
                for p in sorted(data.glob("traj_*"))}
    print(f"recording {data}: {n_frames} = {sum(n_frames.values())} frames"
          + (f" (recorded in {t_rec:.0f}s)" if t_rec else " (cached)"), flush=True)

    cache = a.cache / name
    profiles = [p.strip() for p in a.profile.split(",") if p.strip()]
    for p in profiles:
        if p not in PROFILES:
            ap.error(f"unknown profile {p}; choose from {sorted(PROFILES)}")
    for profile in profiles:
        drive(a, tex, data, cache, profile, n_frames, t_rec)


def drive(a, tex, data, cache, profile, n_frames, t_rec):
    t0 = time.time()
    m = prepare(data, cache, profile=profile, size=a.size)
    prep_s = time.time() - t0
    gate = Q.assess(data, cache, m)
    gate_bad = [c["name"] for c in gate["checks"] if not c["ok"] and c.get("hard", True)]
    print(f"[{profile}] quality gate: {'PASS' if gate['ok'] else 'FAIL'} hard={gate_bad} "
          f"warnings={gate.get('warnings')}", flush=True)

    world = sim.Simulator(tex, a.seed, msaa=4, rows=a.maze_size, cols=a.maze_size,
                          motion_noise=sim.DEFAULT_NOISE, motion_seed=a.motion_seed)
    # Offline checks against the simulator's truth (evaluation only; the agent never sees it).
    gt_occ = world.occupancy
    size_ok = m["occ"].shape == gt_occ.shape
    cand = np.ones_like(gt_occ, dtype=bool)
    cand[1::2, 1::2] = False
    if size_ok:
        known = np.asarray(m["known"], dtype=bool)
        wrong = ((m["occ"] > 0.5) != gt_occ) & cand
        map_err = int(wrong.sum())
        map_err_known = int((wrong & known).sum())
        known_pct = round(100.0 * float(known[cand].mean()), 1)
    else:
        map_err = map_err_known = None
        known_pct = None
    tx, ty, tyaw = world.target
    goal_err = float(np.hypot(m["goal"][0] - tx, m["goal"][1] - ty))
    goal_yaw_err = float(np.degrees((m["goal"][2] - tyaw + np.pi) % (2 * np.pi) - np.pi))
    print(f"vs truth: maze {m['occ'].shape} (true {gt_occ.shape}), known {known_pct}%, "
          f"wrong wall slots {map_err} ({map_err_known} of them marked known), "
          f"goal error {100*goal_err:.2f} cm / {goal_yaw_err:.2f} deg, prep {prep_s:.0f}s", flush=True)

    run_dir = cache / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}-{profile}-ms{a.motion_seed}"
    common = {"seed": a.seed, "maze_size": a.maze_size, "routes": a.routes,
              "capture_every": a.capture_every, "frames": n_frames, "motion_seed": a.motion_seed,
              "profile": profile, "gate_ok": bool(gate["ok"]), "gate_hard_fail": gate_bad,
              "plan_ticks": m["plan_ticks"], "map_size": list(m["occ"].shape),
              "map_known_pct": known_pct, "map_errors": map_err, "map_errors_known": map_err_known,
              "goal_err_m": goal_err, "goal_yaw_err_deg": goal_yaw_err,
              "visual_target": m.get("visual_target"), "prep_s": round(prep_s, 1),
              "record_s": round(t_rec, 1), "run_dir": str(run_dir)}
    if not m.get("actions"):
        out = dict(common, status="no_plan", ticks=0, distance_m=None, heading_deg=None, spl=0.0)
        print("REHEARSAL RESULT", json.dumps(out), flush=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "result.json").write_text(json.dumps(out, indent=2))
        return

    def served(img):        # the server sends JPEG frames
        return cv2.imdecode(np.frombuffer(world.jpeg(img), np.uint8), cv2.IMREAD_COLOR)

    ref = Q.oracle_steps(m["occ"], m["start"], m["goal_cell"], m["goal"][2])   # map-based, not truth
    agent = GridNavAgent(m, run_dir, max_ticks=a.budget, profile=profile, ref_ticks=ref)
    agent.setup(SimpleNamespace(targets=[served(t) for t in world.targets()]))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "mission.json").write_text(json.dumps(
        {k: m[k] for k in ("start", "goal", "goal_cell", "goal_cost", "plan_ticks", "clearance", "profile")}
        | {"maze_size": int(np.asarray(m["occ"]).shape[0])}, indent=2))
    frames = FrameSaver(run_dir, a.frames_every)
    frame = served(world.initial_frame())
    frames.put(0, frame)
    status = "budget"
    think, think_max = 0.0, 0.0
    truth = [list(map(float, world.pose()))]      # true pose before each act() (local only)
    while world.steps < a.budget:
        t_act = time.perf_counter()
        dec = agent.act(Observation(image=frame, step=int(world.steps),
                                    steps_left=a.budget - int(world.steps)))
        dt_act = time.perf_counter() - t_act
        think, think_max = think + dt_act, max(think_max, dt_act)
        act, rep = dec if isinstance(dec, tuple) else (dec, 1)
        if int(act) & int(Action.CHECKIN):
            status = "checkin"
            break
        frame = served(world.step(int(act), repeat=int(rep))[-1])
        frames.put(int(world.steps), frame)
        truth.append(list(map(float, world.pose())))
    dist, head = world.distance_heading()
    agent.finish(None)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "truth.json").write_text(json.dumps({"target": list(map(float, world.target)), "poses": truth}))
    frames.close()
    ticks = int(world.steps)
    spl = min(1.0, world.oracle_steps / max(ticks, 1)) if dist <= 0.2 and abs(head) <= 20 else 0.0
    final = next((r.get("action") for r in reversed(agent.trace) if isinstance(r.get("action"), str)), None)
    out = dict(common, status=status, final_action=final, ticks=ticks, oracle=world.oracle_steps,
               distance_m=dist, heading_deg=head, spl=spl,
               photo_frames=sum(1 for r in agent.trace if "direct" in r),
               search=agent.search_result, replans=agent.replans, repairs=agent.repairs,
               think_s=round(think, 1), think_max_s=round(think_max, 2))
    print("REHEARSAL RESULT", json.dumps(out), flush=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "result.json").write_text(json.dumps(out, indent=2))
    if not a.no_video:
        try:
            render_video(run_dir, stills=True, target=data / "target.jpg",
                         title=f"Local simulator run  |  seed {a.seed} ({a.maze_size}x{a.maze_size})  |  profile {profile}")
        except Exception as e:
            print(f"run video not rendered: {e!r}", flush=True)


if __name__ == "__main__":
    main()
