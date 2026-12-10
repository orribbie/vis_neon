"""For every server run whose check-in frame was saved, re-run DVO and RootSIFT on that frame
and compare with the server's measured arrival distance/heading (ground truth).

Run from vis_opus/ in the rob-perc env:  python docs/figures/estimator_vs_server.py
"""
import json, math, sys, glob, os
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, "source")
from gridnav import observe as O
from gridnav.agent import GridNavAgent
runs = sorted(set(glob.glob("../vis_*/cache/*/runs/*/run-summary.json") + glob.glob("cache/rebuild_*/*/runs/*/run-summary.json")))
seen = set(); rows = []
for f in runs:
    d = Path(f).parent; s = json.load(open(f)); res = s.get("result") or {}
    arr = res.get("arrival"); sid = res.get("session_id")
    if not arr or sid in seen or not (d / "gridnav-trace.jsonl").exists():
        continue
    T = [json.loads(l) for l in open(d / "gridnav-trace.jsonl")]
    last = T[-1]
    img_p = d / f"{last['tick']:05d}.jpg"
    if not img_p.exists():
        continue
    seen.add(sid)
    cid = s.get("challenge_id") or d.parts[-3]
    tgt = next((im for im in (cv2.imread(q) for q in (f"data/{cid}/target.jpg", f"../vis_nav_player/data/{cid}/target.jpg", f"../vis_neon/data/{cid}/target.jpg")) if im is not None), None)
    if tgt is None:
        continue
    goal = last.get("goal") or s["mission"]["goal"]
    mission = {"occ": np.zeros((41, 41)), "start": last["pose"], "goal": goal, "actions": [], "poses": [last["pose"]]}
    ag = GridNavAgent(mission, None, target_img=tgt, profile="neon_v4", log=lambda *a, **k: None)
    ag.setup(None)
    img = cv2.imread(str(img_p))
    ag.tr.pose = np.array(last["pose"], float); ag.goal = np.array(goal, float); ag.goal_meas = [1]
    ag._last_scan = O.extract(img)
    dv = ag._goal_relative_dvo(img, sc_live=ag._last_scan)
    ag.cfg = dict(ag.cfg, use_dvo_servo=False)
    sf = ag._goal_relative(img)
    srv_cm, srv_deg = 100 * arr["distance_m"], arr["heading_deg"]
    def fmt(e):
        return (None, None) if e is None else (round(100 * math.hypot(*e["rel"][:2]), 2), round(abs(math.degrees(e["rel"][2])), 2))
    r = {"session": sid, "challenge": cid, "profile": s.get("mission", {}).get("profile"), "server": (round(srv_cm, 2), round(srv_deg, 2)),
         "dvo": fmt(dv), "sift": fmt(sf), "sift_inl": None if sf is None else sf["inliers"], "trace_direct": last.get("direct")}
    rows.append(r)
    print(f"{sid} {cid} {str(r['profile']):8} server {r['server'][0]:5.2f} cm {r['server'][1]:5.2f} deg | DVO {r['dvo']} | SIFT {r['sift']} inl {r['sift_inl']}", flush=True)
def err(k):
    e = [abs(r[k][0] - r["server"][0]) for r in rows if r[k][0] is not None]
    h = [abs(r[k][1] - r["server"][1]) for r in rows if r[k][1] is not None]
    return len(e), np.median(e), np.max(e), np.median(h), np.max(h)
for k in ("dvo", "sift"):
    n, me, mx, mh, mxh = err(k)
    print(f"{k}: n={n} |dist - server| median {me:.2f} cm max {mx:.2f} cm; |heading - server| median {mh:.2f} max {mxh:.2f} deg")
json.dump(rows, open("docs/figures/figure_data/estimator_vs_server.json", "w"), indent=1)
