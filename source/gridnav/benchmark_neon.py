"""Paired Common Random Numbers (CRN) multi-tier robotics benchmark for gridnav profiles.

Inspired by sim2real-iteration: evaluates baseline ('neon') vs candidate ('neon_v2') on
IDENTICAL seeded perturbation sequences across all 4 grids (21x21..51x51) and 3 stress tiers:
  - T0 (Nominal):       10% speed noise, 1.7% yaw noise, 0% dropout, 2 cm goal bias
  - T1 (High Noise):    22% speed noise, 5.0% yaw noise, +3% wheel bias, 3 cm goal bias
  - T2 (Sensor Stress): 15% speed noise, 3.0% yaw noise, 12% loc dropout, 1.2 cm loc jitter, 4 cm goal bias

Reports rich robotics metrics: 10/10 rate, arrival distance/heading (median & p95),
SPL & ticks, safety envelope (min clearance, <7 cm breaches, collisions), compute latency
(total, mean, p95, worst-case max_ms), replans/MPC catches, steering chatter, and paired CRN verdict.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source"))

from gridnav import planner as PL, quality as Q  # noqa: E402
from gridnav.agent import GridNavAgent, prepare  # noqa: E402
from gridnav.sim_dry import rubric_points  # noqa: E402
from vis_nav_sdk import Action, Observation  # noqa: E402

TIERS = {
    "T0": dict(v_noise=0.10, w_noise=0.0167, v_bias=0.0, loc_sig=(0.005, 0.005, 0.004),
               loc_drop=0.0, goal_shift=0.02, photo_sig=(0.003, 0.003, 0.004)),
    "T1": dict(v_noise=0.22, w_noise=0.050, v_bias=0.03, loc_sig=(0.006, 0.006, 0.005),
               loc_drop=0.0, goal_shift=0.03, photo_sig=(0.004, 0.004, 0.005)),
    "T2": dict(v_noise=0.15, w_noise=0.030, v_bias=0.0, loc_sig=(0.012, 0.012, 0.009),
               loc_drop=0.12, goal_shift=0.04, photo_sig=(0.005, 0.005, 0.006)),
}

CHALLENGES = [
    ("d86a8f47a756", 21),
    ("7334034f4eb3", 31),
    ("fa948e96c322", 41),
    ("70594c50463a", 51),
]


class PerturbedAgent(GridNavAgent):
    def _localize(self, img):
        if self.tier["loc_drop"] > 0 and self.rng_obs.random() < self.tier["loc_drop"]:
            return {"n": 18, "rms": 3.5, "rejected": True}
        self.tr.pose = self.truth + self.rng_obs.normal(0, self.tier["loc_sig"])
        s = self.tier["loc_sig"]
        self.tr.cov = np.diag([s[0] ** 2, s[1] ** 2, s[2] ** 2])
        return {"n": 280, "rms": 0.6}

    def _goal_relative(self, img):
        x, y, th = self.truth
        gx, gy, gth = self.true_goal
        fwd = np.array([math.cos(gth), math.sin(gth)])
        right = np.array([math.sin(gth), -math.cos(gth)])
        d = np.array([x - gx, y - gy])
        rel = np.array([d @ right, d @ fwd, (th - gth + math.pi) % (2 * math.pi) - math.pi])
        return {"rel": rel + self.rng_obs.normal(0, self.tier["photo_sig"]), "inliers": 90, "views": 2}


TIER_OFFSET = {"T0": 0, "T1": 1, "T2": 2}


def _tier_offset(tier_name: str) -> int:
    return TIER_OFFSET.get(tier_name, zlib.crc32(tier_name.encode()) % 97)


def run_episode(m: dict, ref: int, clear: PL.Clearance, profile: str, tier_name: str, seed: int):
    tier = TIERS[tier_name]
    # Separate deterministic RNG streams for plant vs sensor so CRN stays aligned across processes
    toff = _tier_offset(tier_name)
    rng_plant = np.random.default_rng(10000 + 100 * seed + toff)
    rng_obs = np.random.default_rng(50000 + 100 * seed + toff)
    shift_ang = rng_plant.uniform(0, 2 * math.pi)
    true_goal = np.array(m["goal"], float) + np.array([
        tier["goal_shift"] * math.cos(shift_ang),
        tier["goal_shift"] * math.sin(shift_ang),
        0.0,
    ])
    max_ticks = max(2500, 3 * int(m["plan_ticks"] or 1000))
    ag = PerturbedAgent(m, None, max_ticks=max_ticks, profile=profile, ref_ticks=ref)
    ag.setup(None)
    ag.tier = tier
    ag.rng_obs = rng_obs
    ag.true_goal = true_goal
    truth = np.array(m["start"], float)
    ag.truth = truth.copy()

    min_clr = 9.0
    breaches_7cm = 0
    collisions = 0
    ticks = 0
    latencies_ms = []
    checked_in = False
    last_turn = 0
    reversals = 0

    while ticks < max_ticks:
        t0 = time.perf_counter()
        dec = ag.act(Observation(image=None, step=ticks, steps_left=max_ticks - ticks))
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        act, rep = dec if isinstance(dec, tuple) else (dec, 1)
        ai = int(act)
        if ai & int(Action.CHECKIN):
            checked_in = True
            break
        turn = (1 if ai & 4 else 0) - (1 if ai & 8 else 0)
        if turn != 0 and last_turn != 0 and turn * last_turn < 0:
            reversals += 1
        if turn != 0:
            last_turn = turn
        for _ in range(rep):
            v = (0.03 if ai & 1 else 0.0) - (0.03 if ai & 2 else 0.0)
            w = (0.06 if ai & 4 else 0.0) - (0.06 if ai & 8 else 0.0)
            if ai & 2 and not ai & 1:
                w = -w
            v *= (1.0 + tier["v_bias"] + rng_plant.normal(0, tier["v_noise"])) if v else 1.0
            w *= (1.0 + rng_plant.normal(0, tier["w_noise"])) if w else 1.0
            nxt = truth + np.array([v * math.cos(truth[2]), v * math.sin(truth[2]), w])
            c_val = clear.at(nxt[0], nxt[1])
            if c_val < 0.055:
                collisions += 1
                nxt[:2] = truth[:2]
                c_val = clear.at(truth[0], truth[1])
            if c_val < 0.070:
                breaches_7cm += 1
            truth = nxt
            ticks += 1
            min_clr = min(min_clr, c_val)
        ag.truth = truth.copy()

    d = math.hypot(truth[0] - true_goal[0], truth[1] - true_goal[1])
    h = math.degrees(abs((truth[2] - true_goal[2] + math.pi) % (2 * math.pi) - math.pi))
    spl = min(1.0, ref / max(ticks, 1)) if (checked_in and ref) else 0.0
    pts = rubric_points(d, h, spl) if checked_in else 0.0
    lat = np.array(latencies_ms) if latencies_ms else np.zeros(1)
    return dict(
        pts=pts, ticks=ticks, spl=spl, dist_cm=100 * d, head_deg=h,
        min_clr_cm=100 * min_clr, breaches=breaches_7cm, coll=collisions,
        replans=ag.replans, repairs=ag.repairs, mpc=getattr(ag, "mpc_steps", 0),
        think_s=float(lat.sum() / 1000.0), mean_ms=float(lat.mean()),
        p95_ms=float(np.percentile(lat, 95)), max_ms=float(lat.max()),
        chatter_per_100=100.0 * reversals / max(ticks, 1),
    )


def summarize(rows):
    return dict(
        n=len(rows),
        ten_rate=100.0 * sum(r["pts"] == 10.0 for r in rows) / len(rows),
        dist_med=float(np.median([r["dist_cm"] for r in rows])),
        head_med=float(np.median([r["head_deg"] for r in rows])),
        ticks_mean=float(np.mean([r["ticks"] for r in rows])),
        spl_min=float(np.min([r["spl"] for r in rows])),
        clr_min=float(np.min([r["min_clr_cm"] for r in rows])),
        clr_mean=float(np.mean([r["min_clr_cm"] for r in rows])),
        breaches=int(sum(r["breaches"] for r in rows)),
        coll=int(sum(r["coll"] for r in rows)),
        replans=float(np.mean([r["replans"] for r in rows])),
        mpc=float(np.mean([r["mpc"] for r in rows])),
        think_s=float(np.mean([r["think_s"] for r in rows])),
        max_ms=float(np.max([r["max_ms"] for r in rows])),
        chatter=float(np.mean([r["chatter_per_100"] for r in rows])),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--tiers", default="T0,T1,T2")
    ap.add_argument("--profiles", default="neon,neon_v2")
    a = ap.parse_args()
    tiers = [t.strip() for t in a.tiers.split(",")]
    profiles = [p.strip() for p in a.profiles.split(",")]

    all_res = {p: [] for p in profiles}
    print(f"PAIRED CRN BENCHMARK | profiles={profiles} | tiers={tiers} | seeds={a.seeds}/tier/grid "
          f"({len(CHALLENGES)*len(tiers)*a.seeds} paired episodes each)\n", flush=True)

    for cid, size in CHALLENGES:
        data, cache = ROOT / "data" / cid, ROOT / "cache" / cid
        missions = {p: prepare(data, cache, verbose=False, profile=p, size=size) for p in profiles}
        m0 = missions[profiles[0]]
        ref = Q.oracle_steps(m0["occ"], m0["start"], m0["goal_cell"], m0["goal"][2])
        clear = PL.Clearance(m0["occ"])
        print(f"=== {size}x{size} ({cid}) | ref={ref} | plan_ticks="
              + str({p: missions[p]["plan_ticks"] for p in profiles}) + " ===", flush=True)
        for p in profiles:
            p_rows = []
            for tn in tiers:
                for sd in range(a.seeds):
                    r = run_episode(missions[p], ref, clear, p, tn, sd)
                    r["grid"], r["tier"], r["seed"] = size, tn, sd
                    p_rows.append(r)
            all_res[p].extend(p_rows)
            s = summarize(p_rows)
            print(f"  {p:8s} | 10/10={s['ten_rate']:5.1f}% | dist={s['dist_med']:4.2f}cm | head={s['head_deg'] if 'head_deg' in s else s['head_med']:4.2f}deg "
                  f"| ticks={s['ticks_mean']:5.1f} | minClr={s['clr_mean']:4.1f}cm(worst {s['clr_min']:4.1f}) "
                  f"| <7cm={s['breaches']:3d} coll={s['coll']} | replans={s['replans']:4.1f} mpc={s['mpc']:5.1f} "
                  f"| think={s['think_s']:4.2f}s max={s['max_ms']:6.0f}ms | chat={s['chatter']:4.1f}/100", flush=True)

    print("\n=== OVERALL PAIRED CRN SUMMARY ACROSS ALL 4 GRIDS × T0..T2 ===", flush=True)
    for p in profiles:
        s = summarize(all_res[p])
        print(f"  {p:8s} ({s['n']} eps) | 10/10={s['ten_rate']:5.1f}% | dist_med={s['dist_med']:4.2f}cm | head_med={s['head_med']:4.2f}deg "
              f"| ticks={s['ticks_mean']:5.1f} | clr_mean={s['clr_mean']:4.1f}cm(min {s['clr_min']:4.1f}) | <7cm={s['breaches']:3d} coll={s['coll']} "
              f"| replans={s['replans']:4.1f} | think={s['think_s']:4.2f}s worst_max={s['max_ms']:6.0f}ms | chat={s['chatter']:4.1f}", flush=True)

    if len(profiles) == 2:
        b_rows, c_rows = all_res[profiles[0]], all_res[profiles[1]]
        print("\n=== PAIRED DELTAS (candidate - baseline on identical seeds) ===", flush=True)
        for metric, better_low in [
            ("dist_cm", True), ("head_deg", True), ("ticks", True),
            ("min_clr_cm", False), ("replans", True), ("think_s", True), ("max_ms", True), ("chatter_per_100", True)
        ]:
            diffs = np.array([c[metric] - b[metric] for b, c in zip(b_rows, c_rows)])
            wins = int(((diffs < -1e-6) if better_low else (diffs > 1e-6)).sum())
            losses = int(((diffs > 1e-6) if better_low else (diffs < -1e-6)).sum())
            print(f"  {metric:16s}: mean_delta={diffs.mean():+8.2f} | med_delta={np.median(diffs):+8.2f} | wins={wins:2d} losses={losses:2d} ties={len(diffs)-wins-losses:2d}")


if __name__ == "__main__":
    main()
