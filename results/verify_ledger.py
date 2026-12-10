#!/usr/bin/env python3
"""Cross-check results/live_runs_summary.json against the raw server records.

Every row must match cache/<challenge>/runs/*/result.json (server score, steps,
SPL, arrival distance/heading) and run-summary.json (trace fields).  Also
reports any server run present in cache/ but missing from the ledger.

Usage (repo root):  python results/verify_ledger.py
cache/ is not committed; run this on the machine that holds the run records. A sibling
../vis_neon/cache is searched too (final attempt #1 and two practice runs were made there).
Rows with "external": true were run outside this workspace and are only counted.
Rows renamed for the report keep the name they ran under in "profile_as_run".
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ledger = json.loads((ROOT / "results/live_runs_summary.json").read_text())
    raw = {}
    # Server runs only: run_challenge.py writes run-summary.json next to the server's
    # result.json. Local simulator runs (run_local_grid.py, run_local_rehearsal.py) write a
    # result.json without a server session and are skipped. Nested caches (e.g.
    # cache/rebuild_*/<challenge>/runs) are searched too.
    roots = [ROOT / "cache"] + ([ROOT.parent / "vis_neon/cache"] if (ROOT.parent / "vis_neon/cache").exists() else [])
    for d in sorted(p for root in roots for p in root.rglob("runs/*")):
        if (d / "result.json").exists() and (d / "run-summary.json").exists():
            r = json.loads((d / "result.json").read_text())
            if "session_id" not in r:
                continue
            s = json.loads((d / "run-summary.json").read_text())
            raw[r["session_id"]] = (d, r, s)
    bad = 0
    external = 0
    for row in ledger:
        sid = row["session_id"]
        if row.get("external"):
            external += 1
            continue
        if sid not in raw:
            print(f"MISSING RAW  {sid}")
            bad += 1
            continue
        d, r, s = raw[sid]
        arr = r.get("arrival") or {}
        checks = {
            "challenge_id": s["challenge_id"],
            "score": r["points"],
            "steps": r["nav_steps"],
            "spl": r["spl"],
            "tier": r["goal_tier"],
            "profile_as_run": s["mission"]["profile"],
            "final_action": s["trace"]["final_action"],
            "localisation_rejected": s["trace"]["localisation_rejected"],
        }
        for k, v in checks.items():
            got = row.get("profile_as_run", row["profile"]) if k == "profile_as_run" else row[k]
            if got != v:
                print(f"MISMATCH {sid} {k}: ledger={got} raw={v}")
                bad += 1
        for k, v in (("distance_m", arr.get("distance_m")), ("heading_deg", arr.get("heading_deg"))):
            if v is None or row[k] is None:
                if v != row[k]:
                    print(f"MISMATCH {sid} {k}: ledger={row[k]} raw={v}")
                    bad += 1
            elif not math.isclose(row[k], v, abs_tol=1e-4):
                print(f"MISMATCH {sid} {k}: ledger={row[k]} raw={v}")
                bad += 1
    listed = {row["session_id"] for row in ledger}
    for sid, (d, r, _) in raw.items():
        if sid not in listed:
            print(f"UNLISTED {sid} {d} points={r['points']}")
            bad += 1
    v4 = [row for row in ledger if row["profile"] == "neon_v4"]
    print(f"rows={len(ledger)} raw_runs={len(raw)} neon_v4={sum(r['score'] == 10 for r in v4)}/{len(v4)} "
          f"perfect={sum(r['score'] == 10 for r in ledger)}/{len(ledger)} external={external} problems={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
