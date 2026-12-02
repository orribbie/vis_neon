"""Run records: per-run summary, a runs index, and best-run.json updated only on improvement.

Each online run directory gets ``run-summary.json`` (result, source hashes, mission, map-quality
verdict and trace statistics); one line per run is appended to ``<cache>/runs-index.jsonl``.
``best-run.json`` is replaced only when a run scores more points than the recorded best (the old
file is kept as ``best-run-before-<run>.json``).

Re-summarise an existing run directory offline (no network):

    python source/gridnav/records.py --challenge 515b23a3c14a --run-dir cache/515b23a3c14a/runs/X
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "source") not in sys.path:
    sys.path.insert(0, str(ROOT / "source"))

from gridnav import planner as PL  # noqa: E402

APPROACH = 0.40            # metres: same as the agent's SERVO_RANGE


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes(cache: Path) -> dict:
    files = sorted((ROOT / "source" / "gridnav").glob("*.py")) + [ROOT / "source" / "wall_localization.py"]
    files += [cache / "gridnav-map.npz"] + sorted(Path(cache).glob("gridnav-mission*.json"))
    out = {}
    for p in files:
        if p.exists():
            p = p.resolve()
            out[str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)] = sha256(p)
    return out


def trace_stats(run_dir: Path, occ) -> dict:
    """Where the ticks went and how close the run came to walls, from gridnav-trace.jsonl."""
    path = Path(run_dir) / "gridnav-trace.jsonl"
    if not path.exists():
        return {}
    r = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not r:
        return {}
    near = next((x["tick"] for x in r if x.get("dg", math.inf) < APPROACH), None)
    poses = np.array([x["pose"] for x in r])
    clear = PL.Clearance(occ).at_many(poses[:, 0], poses[:, 1])
    split = near if near is not None else len(r)
    with_goal = [x for x in r if "goal" in x]   # wall_backup records carry no dg/goal
    last = r[-1]
    g0 = with_goal[0]["goal"] if with_goal else None
    g1 = with_goal[-1]["goal"] if with_goal else None
    direct = last.get("direct")
    return {
        "ticks": len(r) - 1,
        "final_action": str(last.get("action")),
        "tick_reach_approach": near,
        "approach_ticks": None if near is None else len(r) - 1 - near,
        "replans": sum("replan" in x for x in r),
        "replans_approach": sum("replan" in x for x in r[split:]),
        "localisation_rejected": sum(bool(x.get("loc", {}).get("rejected")) for x in r),
        "fallback_turns": sum(bool(x.get("fallback")) for x in r),
        "photo_frames": sum("direct" in x for x in r),
        "photo_estimate_at_checkin_cm": None if direct is None else
            round(100 * math.hypot(direct[0], direct[1]), 2),
        "photo_yaw_at_checkin_deg": None if direct is None else round(math.degrees(direct[2]), 2),
        "goal_shift_cm": None if g0 is None else round(100 * math.hypot(g1[0] - g0[0], g1[1] - g0[1]), 2),
        "min_clearance_route_cm": round(100 * float(clear[:split].min()), 1) if split else None,
        "min_clearance_approach_cm": round(100 * float(clear[split:].min()), 1) if split < len(r) else None,
    }


def update_best(cache: Path, record: dict) -> bool:
    """Replace best-run.json only if this run has strictly more points."""
    best_path = cache / "best-run.json"
    res = record.get("result") or {}
    pts = res.get("points")
    if pts is None:
        return False
    if best_path.exists():
        old = json.loads(best_path.read_text())
        if pts <= (old.get("result") or {}).get("points", -1):
            return False
        tag = Path(record["run_directory"]).name
        (cache / f"best-run-before-{tag}.json").write_text(best_path.read_text())
    best_path.write_text(json.dumps(record, indent=2))
    return True


def write_record(run_dir: Path, challenge: str, cache: Path, m: dict, *, quality=None,
                 result=None, quota=None, session_id=None, sources_note=None) -> dict:
    run_dir, cache = Path(run_dir), Path(cache)
    rel = str(run_dir.resolve().relative_to(ROOT)) if run_dir.resolve().is_relative_to(ROOT) else str(run_dir)
    record = {
        "challenge_id": challenge,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "session_id": session_id or (result or {}).get("session_id"),
        "run_directory": rel,
        "agent": "source/gridnav (run_challenge.py --online-approved)",
        "mission": {k: m.get(k) for k in ("start", "goal", "goal_cell", "goal_cost",
                                          "plan_ticks", "clearance", "profile")},
        "map_quality": quality,
        "result": result,
        "trace": trace_stats(run_dir, m["occ"]),
        "quota_after": quota,
        "sources": source_hashes(cache),
    }
    if sources_note:
        record["sources_note"] = sources_note
    (run_dir / "run-summary.json").write_text(json.dumps(record, indent=2, default=str))
    res = result or {}
    line = {"run_directory": rel, "session_id": record["session_id"],
            "points": res.get("points"), "nav_steps": res.get("nav_steps"),
            "distance_cm": None if not res.get("arrival") else round(100 * res["arrival"]["distance_m"], 2),
            "heading_deg": None if not res.get("arrival") else round(res["arrival"]["heading_deg"], 2),
            **{k: record["trace"].get(k) for k in ("tick_reach_approach", "replans",
                                                   "photo_estimate_at_checkin_cm",
                                                   "min_clearance_route_cm",
                                                   "min_clearance_approach_cm")}}
    index = cache / "runs-index.jsonl"
    seen = set()
    if index.exists():
        seen = {json.loads(x).get("run_directory") for x in index.read_text().splitlines() if x.strip()}
    if rel not in seen:
        with open(index, "a") as f:
            f.write(json.dumps(line) + "\n")
    record["best_updated"] = update_best(cache, record) if result else False
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--challenge", required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--profile", default="v1")
    a = ap.parse_args(argv)
    cache = a.cache or ROOT / "cache" / a.challenge
    name = "gridnav-mission.json" if a.profile == "v1" else f"gridnav-mission-{a.profile}.json"
    m = json.loads((cache / name).read_text())
    m["occ"] = np.load(cache / "gridnav-map.npz")["occ"]
    rd = a.run_dir if a.run_dir.is_absolute() else ROOT / a.run_dir
    res_path = rd / "result.json"
    result = json.loads(res_path.read_text()) if res_path.exists() else None
    sess = rd / "session.json"
    sid = json.loads(sess.read_text()).get("session_id") if sess.exists() else None
    rec = write_record(rd, a.challenge, cache, m, result=result, session_id=sid,
                       sources_note="hashes taken when this summary was written, not at run time")
    print(json.dumps({"trace": rec["trace"], "best_updated": rec["best_updated"]}, indent=2))


if __name__ == "__main__":
    main()
