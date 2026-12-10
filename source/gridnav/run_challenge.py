"""Grid-map agent on a challenge: offline preparation by default.

    python source/gridnav/run_challenge.py --challenge 515b23a3c14a --profile opus_v5 --prepare-only
    python source/gridnav/run_challenge.py --challenge 515b23a3c14a --profile opus_v5 --online-approved

Offline mode (the default; ``--prepare-only`` says so explicitly) checks the downloaded data,
builds/loads the map (maze size inferred unless ``--size N`` is given), goal and plan, and
prints a summary; it loads no credentials and opens no session. ``--online-approved`` starts a
counted attempt and checks in on arrival: use it only with the user's explicit approval for
that specific attempt. The C99 library status is printed; profiles that need it (neon_v4,
opus_v5) refuse to go online without it.

Both modes run the map-quality gate (``quality.py``, cached in ``gridnav-quality.json``); an
online run is refused before any session opens if a hard check fails (``--allow-bad-map``
overrides). After an online run, ``records.py`` writes ``run-summary.json``, appends to
``runs-index.jsonl`` and updates ``best-run.json`` only if the score improved. The run folder
keeps every camera frame (``--frames-every``) and, after the record is written,
``make_run_video.py`` renders ``run-video.mp4`` and PNG stills from it (``--no-video`` skips).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source"))

from vis_nav_sdk import Action  # noqa: E402

from gridnav import quality as Q, records as R  # noqa: E402
from gridnav.agent import (DEFAULT_PROFILE, GOAL_POS_TOL, GOAL_YAW_TOL, PROFILES, GridNavAgent,  # noqa: E402
                           mission_file, parse_size, prepare, wrap)
from gridnav.target import split_views  # noqa: E402
from gridnav.make_run_video import FrameSaver, render as render_video  # noqa: E402


def target_mismatch(info_targets, target_jpg) -> float:
    """Mean absolute pixel difference between the session's goal photos and target.jpg."""
    views = split_views(target_jpg)
    diffs = []
    for a, b in zip(info_targets, views):
        a = np.asarray(a)
        if a.shape != b.shape:
            return float("inf")
        diffs.append(float(np.abs(a.astype(int) - b.astype(int)).mean()))
    return float(np.mean(diffs)) if diffs else float("inf")


def map_quality(data, cache, m, profile=DEFAULT_PROFILE):
    """Quality verdict for the current map + mission, recomputed only when they change."""
    key = {p.name: R.sha256(p) for p in (cache / "gridnav-map.npz", mission_file(cache, profile))}
    key["quality.py"] = R.sha256(Path(Q.__file__))      # re-check when the checks change
    path = cache / ("gridnav-quality.json" if profile == "v1" else f"gridnav-quality-{profile}.json")
    if path.exists():
        q = json.loads(path.read_text())
        if q.get("key") == key:
            return q
    q = dict(Q.assess(data, cache, m), key=key)
    path.write_text(json.dumps(q, indent=2))
    return q


def clib_status() -> tuple[bool, str]:
    """Whether the C99 A*/micro-dock accelerator (libastar_c.so, built by `make`) is loaded."""
    from gridnav import planner as PL
    so = Path(PL.__file__).with_name("libastar_c.so")
    if PL._ASTAR_LIB is not None:
        md = hasattr(PL._ASTAR_LIB, "micro_dock_c")
        return True, f"C99 library loaded: {so} (micro_dock_c {'yes' if md else 'MISSING'})"
    why = "not found" if not so.exists() else "found but failed to load (wrong architecture? rebuild)"
    return False, f"C99 library NOT loaded: {so} {why}; run `make` in the repo root"


def needs_clib(profile: str) -> bool:
    """Profiles whose behaviour depends on the C library (micro-docking has no Python twin)."""
    return bool(PROFILES[profile].get("use_micro_dock_c"))


MAX_FAILED_TICKS = 25      # consecutive ticks whose act() failed twice -> best-effort check-in
MAX_ACT_ERRORS = 500       # total act() exceptions tolerated over a run


def robust_act(agent, obs, errors: list, log=print):
    """agent.act(obs) that never raises: on an exception, log the traceback, restore the
    tracker/plan state and retry once with a forced replan. If the retry fails too, check in
    when inside GOAL_POS_TOL/GOAL_YAW_TOL (or after MAX_FAILED_TICKS consecutive failed ticks /
    MAX_ACT_ERRORS errors in total), else turn in place toward the goal heading
    (collision-free) and try again next tick. ``errors`` collects the tracebacks."""
    snap = (agent.tr.pose.copy(), agent.tr.cov.copy(), agent.last, agent.ticks, len(agent.trace),
            agent.first)
    for _ in range(2):
        try:
            dec = agent.act(obs)
            agent._failed_ticks = 0
            return dec
        except Exception:
            errors.append(traceback.format_exc())
            log(f"agent.act raised (error {len(errors)}, tick {agent.ticks}):\n{errors[-1]}", flush=True)
            agent.tr.pose, agent.tr.cov = snap[0].copy(), snap[1].copy()
            agent.last, agent.ticks, agent.first = snap[2], snap[3], snap[5]
            del agent.trace[snap[4]:]
            agent.plan_actions = []
    agent._failed_ticks = getattr(agent, "_failed_ticks", 0) + 1
    pose, goal = np.asarray(agent.tr.pose, float), np.asarray(agent.goal, float)
    dg = float(math.hypot(pose[0] - goal[0], pose[1] - goal[1]))
    dyaw = abs(wrap(float(pose[2] - goal[2])))
    rec = {"tick": agent.ticks, "pose": [round(float(v), 4) for v in pose], "dg": round(dg, 4),
           "dyaw": round(dyaw, 4), "goal": [round(float(v), 4) for v in goal], "loc": {},
           "act_error": len(errors)}
    give_up = agent._failed_ticks >= MAX_FAILED_TICKS or len(errors) >= MAX_ACT_ERRORS
    if (dg <= GOAL_POS_TOL and dyaw <= GOAL_YAW_TOL) or give_up:
        rec["action"] = "CHECKIN-error"
        agent.trace.append(rec)
        log(f"check-in after agent errors (dg {dg:.3f} m, dyaw {dyaw:.3f} rad)", flush=True)
        return Action.CHECKIN
    a = Action.LEFT if wrap(float(goal[2] - pose[2])) > 0 else Action.RIGHT
    agent.last, agent.first = (int(a), 1), False
    agent.ticks += 1
    rec["action"] = int(a)
    agent.trace.append(rec)
    return a, 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--challenge", required=True)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--online-approved", action="store_true",
                    help="start ONE counted attempt (requires explicit user approval)")
    ap.add_argument("--max-ticks", type=int, default=None,
                    help="force a check-in after this many ticks (default: max(1500, 3 x plan))")
    ap.add_argument("--profile", choices=sorted(PROFILES), default=DEFAULT_PROFILE,
                    help="agent settings; v1 = midterm 10/10, neon_v4 = flagship of the scored runs, "
                         "opus_v5 = neon_v4 + photo-confirm wiggle + SPL-aware exit")
    ap.add_argument("--size", type=parse_size, default=None, metavar="auto|N",
                    help="maze grid size: 'auto' (default: build at 51 and infer the size from the "
                         "observed outer wall) or an explicit odd override, e.g. 21, 31, 41, 51")
    ap.add_argument("--passes", type=int, default=2,
                    help="exploration SLAM passes (default 2 with automatic clean retrack)")
    ap.add_argument("--no-clean", action="store_true",
                    help="disable automatic slip cutting during map build")
    ap.add_argument("--allow-bad-map", action="store_true",
                    help="run online even if the map-quality gate fails (not recommended)")
    ap.add_argument("--prepare-only", action="store_true",
                    help="offline preparation only (the default without --online-approved)")
    ap.add_argument("--frames-every", type=int, default=1, metavar="N",
                    help="save every Nth camera frame to the run folder (default 1 = every step, for "
                         "the run video; runs before 2026-12-09 saved every 5th; 0 = none)")
    ap.add_argument("--no-video", action="store_true",
                    help="do not render run-video.mp4 after the run")
    a = ap.parse_args(argv)
    if a.prepare_only and a.online_approved:
        ap.error("--prepare-only and --online-approved are mutually exclusive")
    data = a.data or ROOT / "data" / a.challenge
    cache = a.cache or ROOT / "cache" / a.challenge
    clib_ok, clib_msg = clib_status()
    print(clib_msg, flush=True)
    if not clib_ok and needs_clib(a.profile):
        print("=" * 78 + f"\nWARNING: profile {a.profile} needs the C99 library (micro-docking); without it "
              "the online run is REFUSED.\n" + "=" * 78, flush=True)
        if a.online_approved:
            print("REFUSED: C99 library not loaded; no session opened, no attempt spent.", flush=True)
            sys.exit(2)
    m = prepare(data, cache, profile=a.profile, size=a.size, passes=a.passes, clean=not a.no_clean)
    summary = {k: m[k] for k in ("start", "goal", "goal_cell", "goal_cost", "plan_ticks", "clearance", "profile")}
    summary["maze_size"] = int(np.asarray(m["occ"]).shape[0])
    print("MISSION", json.dumps(summary), flush=True)
    quality = map_quality(data, cache, m, a.profile)
    print(Q.report(quality), flush=True)
    target_jpg = cv2.imread(str(data / "target.jpg"))
    if not a.online_approved:
        print("Offline preparation complete. No session opened; no attempt spent.", flush=True)
        return
    if not quality["ok"] and not a.allow_bad_map:
        print("REFUSED: map-quality gate failed; no session opened, no attempt spent.", flush=True)
        sys.exit(2)
    import cli
    from vis_nav_sdk import connect

    cli.load_dotenv()
    run_dir = cache / "runs" / (time.strftime("%Y%m%d-%H%M%S") + "-gridnav")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "mission.json").write_text(json.dumps(summary, indent=2))
    # a late arrival still earns the distance/heading points; checking in short of the goal
    # earns nothing, so the cap is only a runaway guard (the step budget is far larger)
    max_ticks = a.max_ticks or max(1500, 3 * int(m["plan_ticks"] or 0))
    print("max ticks before forced check-in:", max_ticks, flush=True)
    ref_ticks = Q.oracle_steps(m["occ"], m["start"], m["goal_cell"], m["goal"][2])
    print(f"reference route: {ref_ticks} ticks (SPL 0.95 limit {ref_ticks / 0.95:.0f})" if ref_ticks
          else "reference route: none", flush=True)
    agent = GridNavAgent(m, run_dir, max_ticks=max_ticks, target_img=target_jpg, profile=a.profile,
                         ref_ticks=ref_ticks)
    result, session_id = None, None
    act_errors = []
    frames = FrameSaver(run_dir, a.frames_every)   # background thread: the loop only copies the image
    try:
        with connect(a.challenge) as session:
            info = session.info
            (run_dir / "session.json").write_text(json.dumps({
                "session_id": info.session_id, "limits": asdict(info.limits),
                "camera_matrix": np.asarray(info.camera.intrinsic_matrix).tolist(),
                "challenge_id": a.challenge}, indent=2))
            session_id = info.session_id
            print("SESSION", info.session_id, flush=True)
            mism = target_mismatch(info.targets, target_jpg)
            print(f"goal photo mismatch vs target.jpg: {mism:.2f}", flush=True)
            agent.setup(info)
            if not np.isfinite(mism) or mism > 12.0:
                session.abort("goal photos differ from the downloaded target.jpg")
                print("ABORTED: goal photos differ from target.jpg", flush=True)
                return
            obs = session.initial_observation
            frames.put(obs.step, obs.image)
            while obs.steps_left > 0:
                dec = robust_act(agent, obs, act_errors)
                action, repeat = dec if isinstance(dec, tuple) else (dec, 1)
                if int(action) & int(Action.CHECKIN):
                    result = session.checkin()
                    break
                obs = session.step(action, int(repeat))
                frames.put(obs.step, obs.image)
            else:
                session.abort("step budget exhausted")
    finally:
        agent.finish(result)            # the trace is saved even if the session loop raised
        frames.close()
        print(f"camera frames saved: {frames.saved}" + (f" ({frames.failed} failed)" if frames.failed else ""),
              flush=True)
        if act_errors:
            (run_dir / "act-errors.txt").write_text("\n".join(act_errors))
            print(f"agent.act errors this run: {len(act_errors)} (see act-errors.txt)", flush=True)
    res = None
    if result is not None:
        res = json.loads(json.dumps(asdict(result), default=str))
        (run_dir / "result.json").write_text(json.dumps(res, indent=2))
        print("RESULT", json.dumps(res), flush=True)
    quota = None
    try:
        from vis_nav_sdk.rest import Client
        quota = Client().quota(a.challenge)
    except Exception as e:  # the record matters more than the quota snapshot
        print(f"quota lookup failed: {e}", flush=True)
    rec = R.write_record(run_dir, a.challenge, cache, m, quality=quality, result=res,
                         quota=quota, session_id=session_id)
    print("RUN SUMMARY", json.dumps(rec["trace"]), flush=True)
    print("best-run.json", "UPDATED" if rec["best_updated"] else "unchanged", flush=True)
    if not a.no_video:
        try:                            # after the record: a video failure never touches the run record
            render_video(run_dir, stills=True)
        except Exception as e:
            print(f"run video not rendered: {e!r} (retry: python source/gridnav/make_run_video.py {run_dir})",
                  flush=True)


if __name__ == "__main__":
    main()
