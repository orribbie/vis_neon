"""Collect the data behind the neon_v6 report figures into docs/figures/figure_data/*.json.

Run from vis_opus/ in the rob-perc env (needs the run caches and cv2 for the DVO restart replay):
    python docs/figures/collect_neon_v6_data.py
"""
import glob, json, math, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/figures/figure_data"
OUT.mkdir(parents=True, exist_ok=True)
NAME = {"opus_v8": "neon_v6", "opus_v8a": "neon_v5.5"}       # development names -> report names
# "opus_v8" changed settings during the evening: the first practice run under that name used what is
# now neon_v5.5, so these sessions are labelled by session rather than by name
SESSION_PROFILE = {"b977e95be858": "neon_v5.5", "abea072158a3": "neon_v6", "ef0277cd93b1": "neon_v6",
                   "05463103e6a2": "neon_v6", "30f7986ee19c": "neon_v6", "10dd5b727647": "neon_v5.5",
                   "1decf4f24414": "neon_v5.5"}


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# 1. every server run: practice challenges (ledger + 2026-12-09 runs) and the three final attempts
grid = {"d86a8f47a756": "21x21", "7334034f4eb3": "31x31", "fa948e96c322": "41x41", "70594c50463a": "51x51",
        "8869523a7415": "final 41x41"}
runs = {}
for r in json.load(open(ROOT / "results/live_runs_summary.json")):
    runs[r["session_id"]] = {"session": r["session_id"], "challenge": r["challenge_id"], "grid": grid.get(r["challenge_id"]),
                             "profile": r["profile"], "points": r["score"], "spl": r["spl"], "steps": r["steps"],
                             "distance_m": r["distance_m"], "heading_deg": r["heading_deg"]}
for f in sorted(glob.glob(str(ROOT / "cache/rebuild_20261209_v2/*/runs/*/run-summary.json")) +
                glob.glob(str(ROOT / "cache/8869523a7415/runs/*/run-summary.json")) +
                glob.glob(str(ROOT.parent / "vis_neon/cache/*/runs/*/run-summary.json"))):
    s = json.load(open(f)); res = s.get("result") or {}
    if not res.get("arrival"):
        continue
    prof = s.get("mission", {}).get("profile") or json.load(open(Path(f).parent / "mission.json")).get("profile")
    runs[res["session_id"]] = {"session": res["session_id"], "challenge": s["challenge_id"], "grid": grid.get(s["challenge_id"]),
                               "profile": SESSION_PROFILE.get(res["session_id"], NAME.get(prof, prof)),
                               "points": res["points"], "spl": res["spl"],
                               "steps": res["nav_steps"], "distance_m": res["arrival"]["distance_m"],
                               "heading_deg": res["arrival"]["heading_deg"]}
# final attempt #2 was run outside this workspace (vis_neon's uncommitted neon_v5); server numbers only
runs["de7781b5b449"] = {"session": "de7781b5b449", "challenge": "8869523a7415", "grid": "final 41x41", "profile": "neon_v5",
                        "points": 10.0, "spl": 1.0, "steps": 807, "distance_m": 0.00359, "heading_deg": 0.4,
                        "note": "run outside this workspace; server record only"}
json.dump(sorted(runs.values(), key=lambda r: (r["challenge"], r["session"])), open(OUT / "server_runs.json", "w"), indent=1)
print("server runs:", len(runs))

# 2. local paired A/B with simulator ground truth (9 mazes x 3 noise seeds)
def load(d, prof=None):
    o = {}
    for f in glob.glob(str(ROOT / d / "s*-ms*.log")):
        for l in open(f):
            if l.startswith("REHEARSAL RESULT"):
                r = json.loads(l[17:])
                if prof is None or r["profile"] == prof:
                    o[f"{r['seed']}-{r['motion_seed']}"] = {"distance_m": r["distance_m"], "heading_deg": r["heading_deg"],
                                                           "ticks": r["ticks"], "oracle": r["oracle"]}
    return o
local = {"neon_v4 (+goal tour, opus_v6)": load("cache/ab_v7", "opus_v6"),
         "opus_v7 (photo consensus)": load("cache/ab_truth"),
         "neon_v5.5": load("cache/ab_v8f"),
         "neon_v6": load("cache/ab_v8j")}
json.dump(local, open(OUT / "local_ab.json", "w"), indent=1)
print("local A/B:", {k: len(v) for k, v in local.items()})

# 3. estimator error vs server truth on saved check-in frames: written by estimator_vs_server.py

# 4. calibration accuracy (closed loop, ground truth): true photo-0 offset vs residual after calibration
cal = []
for f in sorted(glob.glob(str(ROOT / "cache/ab_v8d/s*-ms*.log"))):
    r = [json.loads(l[17:]) for l in open(f) if l.startswith("REHEARSAL RESULT")][-1]
    T = [json.loads(l) for l in open(r["run_dir"] + "/gridnav-trace.jsonl")]
    tr = json.load(open(r["run_dir"] + "/truth.json")); tx, ty, tth = tr["target"]; s_, c_ = math.sin(tth), math.cos(tth)
    st = next((x for x in T if x.get("fine") == "calib-start"), None); en = next((x for x in T if "fine_calib" in x), None)
    if st is None or en is None or not en["fine_calib"]["bias_mm"]:
        continue
    px, py, _ = tr["poses"][st["tick"]]; dx, dy = px - tx, py - ty
    true = np.array([dx * s_ - dy * c_, dx * c_ + dy * s_])
    actual = 1000 * (np.array(st["direct"][:2]) - true); calib = np.array(en["fine_calib"]["bias_mm"])
    cal.append({"run": f"{r['seed']}-{r['motion_seed']}", "offset_mm": float(np.hypot(*actual)),
                "residual_mm": float(np.hypot(*(actual - calib)))})
json.dump(cal, open(OUT / "calibration.json", "w"), indent=1)
print("calibration runs:", len(cal))

# 5. final attempt #1 (neon_v4): photo estimates on its recorded frames, incl. DVO restarted from RootSIFT
sys.path.insert(0, str(ROOT / "source"))
import cv2
from gridnav import observe as O
from gridnav.agent import GridNavAgent, prepare
R = ROOT.parent / "vis_neon/cache/8869523a7415/runs/20261209-202214-gridnav"
m = prepare(ROOT / "data/8869523a7415", ROOT / "cache/8869523a7415", profile="opus_v6", verbose=False)
ag = GridNavAgent(m, None, target_img=cv2.imread(str(ROOT / "data/8869523a7415/target.jpg")), profile="neon_v6", log=lambda *a, **k: None)
ag.setup(None)
T = [json.loads(l) for l in open(R / "gridnav-trace.jsonl")]
rows = []
for r in T[540:]:
    if r.get("direct") is None:
        continue
    img = cv2.imread(str(R / f"{r['tick']:05d}.jpg"))
    ag.tr.pose = np.array(r["pose"], float); ag.goal = np.array(r["goal"], float); ag.goal_meas = [1]
    sc = O.extract(img)
    d1 = ag._goal_relative_dvo(img, sc_live=sc)
    s = ag._goal_relative_sift(img)
    d2 = ag._goal_relative_dvo(img, sc_live=sc, seed_rel=s["rel"]) if s is not None else None
    cm = lambda d: None if d is None else round(100 * math.hypot(d["rel"][0], d["rel"][1]), 3)
    rows.append({"tick": r["tick"], "neon_v4_used_cm": round(100 * math.hypot(r["direct"][0], r["direct"][1]), 3),
                 "dvo_tracker_seed_cm": cm(d1), "rootsift_cm": cm(s), "dvo_restart_cm": cm(d2),
                 "rmse_tracker": None if d1 is None else round(d1["rmse"], 4), "rmse_restart": None if d2 is None else round(d2["rmse"], 4)})
json.dump({"server_truth_at_580_cm": 4.092, "rows": rows}, open(OUT / "final_attempt1_estimates.json", "w"), indent=1)
print("attempt #1 estimate rows:", len(rows))

# 6. final attempt #3 (neon_v6) trace summary for the map / timeline figures
R3 = ROOT / "cache/8869523a7415/runs/20261209-224305-gridnav"
T3 = [json.loads(l) for l in open(R3 / "gridnav-trace.jsonl")]
mi = json.load(open(ROOT / "cache/8869523a7415/gridnav-mission-opus_v6.json"))
first_photo = next(x["tick"] for x in T3 if "direct" in x)
fine0 = next(x["tick"] for x in T3 if "fine" in x)
json.dump({"plan_poses": mi["poses"], "driven": [x["pose"] for x in T3], "goal": mi["goal"], "start": mi["start"],
           "goal_final": T3[-1]["goal"],
           "first_photo_tick": first_photo, "fine_start_tick": fine0, "checkin_tick": T3[-1]["tick"], "reference_ticks": 944,
           "relax_tick": int(0.90 * 944), "calib_need": 220, "plan_ticks": mi["plan_ticks"],
           "server": runs["30f7986ee19c"]}, open(OUT / "final_attempt3.json", "w"))
print("attempt #3: photo from", first_photo, "fine from", fine0, "check-in", T3[-1]["tick"])
