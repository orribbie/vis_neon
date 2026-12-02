"""Grid-map agent on a challenge: offline preparation by default.

    python source/gridnav/run_challenge.py --challenge 515b23a3c14a            # offline only
    python source/gridnav/run_challenge.py --challenge 515b23a3c14a --online-approved

Offline mode builds/loads the map, goal and plan from the downloaded exploration data and
prints a summary; it loads no credentials and opens no session. ``--online-approved``
starts a counted attempt and checks in on arrival: use it only with the user's explicit
approval for that specific attempt.

Both modes run the map-quality gate (``quality.py``, cached in ``gridnav-quality.json``); an
online run is refused before any session opens if a hard check fails (``--allow-bad-map``
overrides). After an online run, ``records.py`` writes ``run-summary.json``, appends to
``runs-index.jsonl`` and updates ``best-run.json`` only if the score improved.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source"))

from gridnav import quality as Q, records as R  # noqa: E402
from gridnav.agent import DEFAULT_PROFILE, PROFILES, GridNavAgent, mission_file, parse_size, prepare  # noqa: E402
from gridnav.target import split_views  # noqa: E402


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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--challenge", required=True)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--online-approved", action="store_true",
                    help="start ONE counted attempt (requires explicit user approval)")
    ap.add_argument("--max-ticks", type=int, default=None,
                    help="force a check-in after this many ticks (default: max(1500, 3 x plan))")
    ap.add_argument("--profile", choices=sorted(PROFILES), default=DEFAULT_PROFILE,
                    help="agent settings; v1 = midterm 10/10, neon = fast scalable 21..51")
    ap.add_argument("--size", type=parse_size, default=None, metavar="auto|N",
                    help="maze grid size: 'auto' (default: build at 51 and infer the size from the "
                         "observed outer wall) or an explicit odd override, e.g. 21, 31, 41, 51")
    ap.add_argument("--passes", type=int, default=2,
                    help="exploration SLAM passes (default 2 with automatic clean retrack)")
    ap.add_argument("--no-clean", action="store_true",
                    help="disable automatic slip cutting during map build")
    ap.add_argument("--allow-bad-map", action="store_true",
                    help="run online even if the map-quality gate fails (not recommended)")
    a = ap.parse_args(argv)
    data = a.data or ROOT / "data" / a.challenge
    cache = a.cache or ROOT / "cache" / a.challenge
    m = prepare(data, cache, profile=a.profile, size=a.size, passes=a.passes, clean=not a.no_clean)
    summary = {k: m[k] for k in ("start", "goal", "goal_cell", "goal_cost", "plan_ticks", "clearance", "profile")}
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
    from vis_nav_sdk import Action, connect

    cli.load_dotenv()
    run_dir = cache / "runs" / (time.strftime("%Y%m%d-%H%M%S") + "-gridnav")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "mission.json").write_text(json.dumps(summary, indent=2))
    # a late arrival still earns the distance/heading points; checking in short of the goal
    # earns nothing, so the cap is only a runaway guard (the step budget is far larger)
    max_ticks = a.max_ticks or max(1500, 3 * int(m["plan_ticks"] or 0))
    print("max ticks before forced check-in:", max_ticks, flush=True)
    agent = GridNavAgent(m, run_dir, max_ticks=max_ticks, target_img=target_jpg, profile=a.profile)
    result, session_id = None, None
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
            agent.finish(None)
            return
        obs = session.initial_observation
        cv2.imwrite(str(run_dir / f"{obs.step:05d}.jpg"), obs.image)
        while obs.steps_left > 0:
            dec = agent.act(obs)
            action, repeat = dec if isinstance(dec, tuple) else (dec, 1)
            if int(action) & int(Action.CHECKIN):
                result = session.checkin()
                break
            obs = session.step(action, int(repeat))
            if obs.step % 5 == 0:
                cv2.imwrite(str(run_dir / f"{obs.step:05d}.jpg"), obs.image)
        else:
            session.abort("step budget exhausted")
    agent.finish(result)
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


if __name__ == "__main__":
    main()
