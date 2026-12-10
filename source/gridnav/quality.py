"""Map-quality gate: decide whether a prepared mission is trustworthy enough to run online.

A wrong map (a lattice tracking slip during exploration SLAM) is the one failure that can
score 0, so ``assess`` re-checks the map with evidence independent of how it was built:

- exploration frames vs map raycasts (do the recorded images agree with the map?),
- contradictory wall pieces (pieces both seen and seen through),
- goal-photo match quality and its margin over spatially distinct alternatives,
- a plan exists, and the reference route cost (oracle) on the map is finite;
- no wall that blocks a much shorter route rests on weak evidence (a false wall there makes
  the plan, and our estimate of the scorer's reference, far too long: midterm 2026-10-29,
  where cell (14,29) had LLR 3 and hid a route of 878 instead of 1343 ticks).

Thresholds were calibrated on 10 maps (2026-10-28). Both challenges and 6 good local seeds
pass; local seeds 23 and 24 (147 / 273 wrong cells) fail several checks each. Worst good vs best
bad: inconsistent frames 1.9% vs 15.4%, contradictions 3.3% vs 8.4%, goal cost 0.62 vs 2.1.
The goal margin is only a warning above 1.2: seed 21 is correct but has a look-alike place
(margin 1.51).
"""
from __future__ import annotations

import heapq
import json
import math
from pathlib import Path

import cv2
import numpy as np

from . import geometry as G
from . import observe as O

FRAME_STRIDE = 10            # check every 10th exploration frame
FRAME_GOOD = 0.7             # a frame is consistent if >= 70% of its valid columns agree
MIN_FRAME_MEDIAN = 0.95      # per trajectory: median fraction of consistent columns
MAX_BAD_FRAMES = 0.08        # per trajectory: fraction of frames below FRAME_GOOD
MAX_CONTRA = 0.06            # contradictory / observed wall pieces
MAX_GOAL_COST = 1.0          # goal-photo depth match cost (good maps: about 0.4-0.5)
MAX_GOAL_COST_VIS = 2.5      # relaxed ceiling (WARN instead of FAIL) when RootSIFT verified the goal
VIS_VERIFY_INLIERS = 40      # min RootSIFT inliers required to downgrade goal_cost > 1.0 to WARN
VIS_VERIFY_SHIFT_CM = 2.0    # max geometric->visual shift (cm) for visual goal verification
# Keyframes posed by a single trajectory share that trajectory's slips, so their RootSIFT
# agreement with the goal is not independent of a map error there (2026-12-09 rehearsal,
# seed 303: cost 1.76, 146 inliers, all from one slipped tail, goal 0.8 m off). Only a
# confirmation drawn from >= VIS_VERIFY_TRAJS trajectories may relax the geometric checks.
VIS_VERIFY_TRAJS = 2
MIN_GOAL_MARGIN = 1.2        # runner-up cost (>= 0.3 m away) / best cost (hard)
WARN_GOAL_MARGIN = 2.5       # below this: warning only
DISTINCT = 0.3               # metres: alternatives closer than this are the same place
BLOCK_GAIN = 0.05            # a wall "blocks" if removing it shortens the reference by >= 5%
MIN_BLOCK_LLR = 1000.0       # evidence (log-likelihood ratio) a blocking wall needs; validated
                             # maps' weakest blocking walls: 4996 / 8537 / 39846; midterm map A: 0, 3, 191
LLR_HIT = math.log(0.88 / 0.04)     # mapping.LLR_HIT / LLR_MISS
LLR_MISS = math.log(0.12 / 0.96)


def frame_consistency(z, data_dir: Path, stride: int = FRAME_STRIDE):
    """Per trajectory: fractions of map-consistent columns on sampled exploration frames."""
    o, k = z["occ_canvas"], z["known_canvas"]
    boxes = G.wall_boxes(np.where(k, o, 0))
    out = {}
    for name in sorted(f[6:] for f in z.files if f.startswith("poses_")):
        P = z["poses_" + name]
        info = json.loads((data_dir / name / "data_info.json").read_text())
        n = min(len(P), len(info))
        good = []
        for i in range(0, n, stride):
            if not np.isfinite(P[i]).all():
                continue
            img = cv2.imread(str(data_dir / name / info[i]["image"]))
            if img is None:
                continue
            sc = O.extract(img)
            d, _ = G.raycast_boxes(boxes, P[i])
            m = (sc.weight > 0) & (sc.depth < 2.0)
            if m.sum() < 20:
                continue
            good.append(float(np.mean(np.abs(sc.depth[m] - d[m]) < 0.05 + 0.05 * d[m])))
        g = np.array(good)
        out[name] = {"frames": int(len(g)),
                     "median": float(np.median(g)) if len(g) else 0.0,
                     "bad_frac": float(np.mean(g < FRAME_GOOD)) if len(g) else 1.0}
    return out


def contradictions(z):
    hit, miss = z["hit"], z["miss"]
    contra = (hit > 2) & (miss > 2) & (np.minimum(hit, miss) > 0.3 * np.maximum(hit, miss))
    observed = (hit + miss) > 1.5
    return int(contra.sum()), int(observed.sum())


def goal_margin(m):
    """Runner-up match cost at a distinct place divided by the best cost."""
    alts = m.get("goal_alternatives") or []
    if not alts:
        return 0.0
    best = alts[0]
    for c, x, y, _ in alts[1:]:
        if math.hypot(x - best[1], y - best[2]) >= DISTINCT:
            return float(c / max(best[0], 1e-6))
    return float("inf")


def wall_support(z) -> dict:
    """Per wall cell of the 31-grid: evidence LLR summed over the stubs it renders."""
    hit, miss = z["hit"], z["miss"]
    oc = z["occ_canvas"] > 0.5
    r0, c0 = (int(v) for v in z["offset"])
    out = {}
    for r, c in np.argwhere(z["occ"] > 0.5):
        R, C = r + r0, c + c0
        st = G.cell_stubs(oc, R, C)
        llr = 0.0
        for k, (o, line, p) in enumerate(((0, R, 2 * C), (0, R, 2 * C - 1), (1, C, 2 * R), (1, C, 2 * R - 1))):
            if st[k] and 0 <= p < hit.shape[2]:
                llr += hit[o, line, p] * LLR_HIT + miss[o, line, p] * LLR_MISS
        out[(int(r), int(c))] = float(llr)
    return out


def blocking_walls(z, m, ref, gain=BLOCK_GAIN):
    """Interior wall cells whose removal shortens the reference by >= gain, weakest first:
    [((r, c), reference_without_it, llr)]."""
    occ = np.asarray(m["occ"]) > 0.5
    sup = wall_support(z)
    out = []
    for (r, c), llr in sup.items():
        if r in (0, occ.shape[0] - 1) or c in (0, occ.shape[1] - 1) or (r % 2) == (c % 2):
            continue                                   # outer border, posts
        # A wall can only shorten a 4-connected route if opposite sides are open
        if not ((not occ[r - 1, c] and not occ[r + 1, c]) or (not occ[r, c - 1] and not occ[r, c + 1])):
            continue
        o = occ.copy()
        o[r, c] = False
        v = oracle_steps(o, m["start"], m["goal_cell"], m["goal"][2])
        if v is not None and v <= (1 - gain) * ref:
            out.append(((r, c), v, round(llr, 1)))
    return sorted(out, key=lambda t: t[2])


def oracle_steps(occ, start, goal_cell, goal_yaw):
    """Reference route cost (ticks) on the 4-connected cell graph, as the scorer computes it."""
    occ = np.asarray(occ) > 0.5
    R, C = occ.shape
    dirs = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    mv = G.CELL / 0.03
    tc = lambda a, b: abs((a - b + math.pi) % (2 * math.pi) - math.pi) / 0.06  # noqa: E731
    s = (int(round(start[1] / G.CELL)), int(round(start[0] / G.CELL)))
    if not (0 <= s[0] < R and 0 <= s[1] < C) or occ[s]:
        return None
    pq = [(tc(start[2], d * math.pi / 2), s[0], s[1], d) for d in range(4)]
    heapq.heapify(pq)
    seen, best = set(), None
    while pq:
        c, r, cc, d = heapq.heappop(pq)
        if best is not None and c >= best:
            break
        if (r, cc, d) in seen:
            continue
        seen.add((r, cc, d))
        if (r, cc) == tuple(goal_cell):
            t = c + tc(d * math.pi / 2, goal_yaw)
            best = t if best is None else min(best, t)
        for nd in range(4):
            nr, nc = r + dirs[nd][0], cc + dirs[nd][1]
            if 0 <= nr < R and 0 <= nc < C and not occ[nr, nc] and (nr, nc, nd) not in seen:
                heapq.heappush(pq, (c + tc(d * math.pi / 2, nd * math.pi / 2) + mv, nr, nc, nd))
    return None if best is None else int(math.ceil(best - 1e-9))


def assess(data_dir: Path, cache_dir: Path, m: dict) -> dict:
    """Run all checks; ``ok`` is False if any hard check fails (warnings do not block)."""
    data_dir, cache_dir = Path(data_dir), Path(cache_dir)
    z = np.load(cache_dir / "gridnav-map.npz")
    checks = []

    def check(name, ok, value, limit, hard=True):
        checks.append({"name": name, "ok": bool(ok), "value": value, "limit": limit,
                       "hard": hard})

    plan_ticks = m.get("plan_ticks")
    check("plan exists", plan_ticks is not None, plan_ticks, "not None")
    ref = oracle_steps(m["occ"], m["start"], m["goal_cell"], m["goal"][2])
    check("reference route exists", ref is not None, ref, "not None")
    if plan_ticks is not None and ref is not None:
        check("plan within SPL 0.95 limit", plan_ticks <= ref / 0.95, plan_ticks,
              round(ref / 0.95, 1))
    if m.get("poses") and "known" in z.files:
        known = np.asarray(z["known"], dtype=bool)
        R, C = known.shape
        unk = set()
        for px, py, _ in m["poses"]:
            r, c = int(round(py / G.CELL)), int(round(px / G.CELL))
            if 0 <= r < R and 0 <= c < C and not known[r, c]:
                unk.add((r, c))
        check("planned path crosses unknown cells", len(unk) == 0, len(unk), 0, hard=False)
    gm = goal_margin(m)
    vt = m.get("visual_target") or {}
    vis_verified = (bool(vt.get("refined"))
                    and int(vt.get("vis_inliers") or 0) >= VIS_VERIFY_INLIERS
                    and float(vt.get("vis_shift_cm", float("inf"))) < VIS_VERIFY_SHIFT_CM)
    # A poor geometric fit (cost > 1.0) means the map itself is probably wrong at the goal, and
    # keyframes posed by the one trajectory that mapped it share that error: only an independent
    # confirmation (>= VIS_VERIFY_TRAJS trajectories) may relax it. A good fit with a small
    # margin is a look-alike-room question, which keyframes at the chosen place do answer.
    vis_independent = vis_verified and int(vt.get("vis_trajs") or 0) >= VIS_VERIFY_TRAJS
    cost_ok = m["goal_cost"] <= MAX_GOAL_COST
    cost_downgrade = (not cost_ok and vis_independent and gm >= MIN_GOAL_MARGIN
                      and m["goal_cost"] <= MAX_GOAL_COST_VIS)
    check("goal match cost", cost_ok, round(m["goal_cost"], 3),
          f"{MAX_GOAL_COST} (vis-verified warn <= {MAX_GOAL_COST_VIS})" if cost_downgrade else MAX_GOAL_COST,
          hard=not cost_downgrade)
    margin_ok = gm >= MIN_GOAL_MARGIN
    margin_downgrade = not margin_ok and vis_verified and cost_ok
    check("goal match margin", margin_ok, round(gm, 2),
          f"{MIN_GOAL_MARGIN} (vis-verified warn)" if margin_downgrade else MIN_GOAL_MARGIN,
          hard=not margin_downgrade)
    check("goal match margin (look-alike place)", gm >= WARN_GOAL_MARGIN, round(gm, 2),
          WARN_GOAL_MARGIN, hard=False)
    if ref is not None and all(k in z.files for k in ("hit", "miss", "occ_canvas")):
        weak = [b for b in blocking_walls(z, m, ref) if b[2] < MIN_BLOCK_LLR]
        check("weakly supported route-blocking walls", not weak,
              "; ".join(f"cell {b[0]} LLR {b[1 + 1]:.0f} hides a {b[1]}-tick route" for b in weak[:3])
              or "none", f"LLR >= {MIN_BLOCK_LLR:.0f}")
    nc, nobs = contradictions(z)
    check("contradictory wall pieces", nc <= MAX_CONTRA * max(nobs, 1),
          f"{nc}/{nobs}", f"<= {MAX_CONTRA:.0%}")
    if any(f.startswith("poses_") for f in z.files):
        for name, s in frame_consistency(z, data_dir).items():
            check(f"{name} frame consistency median", s["median"] >= MIN_FRAME_MEDIAN,
                  round(s["median"], 3), MIN_FRAME_MEDIAN)
            check(f"{name} inconsistent frames", s["bad_frac"] <= MAX_BAD_FRAMES,
                  round(s["bad_frac"], 3), MAX_BAD_FRAMES)
    else:
        check("exploration poses saved", False, None, "poses_* in gridnav-map.npz")
    return {"ok": all(c["ok"] for c in checks if c["hard"]),
            "warnings": [c["name"] for c in checks if not c["ok"] and not c["hard"]],
            "reference_ticks": ref, "checks": checks}


def report(q: dict) -> str:
    lines = [f"MAP QUALITY {'PASS' if q['ok'] else 'FAIL'}"]
    for c in q["checks"]:
        tag = "ok" if c["ok"] else ("FAIL" if c["hard"] else "warn")
        lines.append(f"  [{tag}] {c['name']}: {c['value']} (limit {c['limit']})")
    return "\n".join(lines)
