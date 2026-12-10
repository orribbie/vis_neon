"""Offline kinematic dry-run simulator for gridnav missions (no network, no attempt spent).

    python source/gridnav/sim_dry.py --challenge fa948e96c322 --size 41 --profile neon --seeds 10
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source"))

from gridnav import planner as PL, quality as Q  # noqa: E402
from gridnav.agent import DEFAULT_PROFILE, PROFILES, GridNavAgent, parse_size, prepare  # noqa: E402
from vis_nav_sdk import Action, Observation  # noqa: E402


def rubric_points(dist_m: float, head_deg: float, spl: float) -> float:
    if dist_m > 0.20 or head_deg > 20.0:
        return 0.0
    dp = 3.0 if dist_m <= 0.10 else (2.0 if dist_m <= 0.15 else 1.0)
    hp = 3.0 if head_deg <= 10.0 else (2.0 if head_deg <= 15.0 else 1.0)
    sp = 4.0 if spl >= 0.95 else (3.0 if spl >= 0.85 else (2.0 if spl >= 0.75 else (1.0 if spl >= 0.50 else 0.0)))
    return dp + hp + sp


class SimAgent(GridNavAgent):
    def _localize(self, img):
        self.tr.pose = self.truth + self.rng.normal(0, [0.005, 0.005, 0.004])
        self.tr.cov = np.diag([0.005**2, 0.005**2, 0.004**2])
        return {"n": 300, "rms": 0.5}

    def _goal_relative(self, img):
        x, y, th = self.truth
        gx, gy, gth = self.true_goal
        fwd = np.array([math.cos(gth), math.sin(gth)])
        right = np.array([math.sin(gth), -math.cos(gth)])
        d = np.array([x - gx, y - gy])
        rel = np.array([d @ right, d @ fwd, (th - gth + math.pi) % (2 * math.pi) - math.pi])
        return {"rel": rel + self.rng.normal(0, [0.003, 0.003, 0.004]), "inliers": 100, "views": 2}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--challenge", required=True)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--size", type=parse_size, default=None, metavar="auto|N",
                    help="maze size override (default: auto-inferred)")
    ap.add_argument("--profile", choices=sorted(PROFILES), default=DEFAULT_PROFILE)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--goal-shift", type=float, default=0.02, help="simulated map-vs-photo bias (m)")
    a = ap.parse_args(argv)
    data = a.data or ROOT / "data" / a.challenge
    cache = a.cache or ROOT / "cache" / a.challenge
    m = prepare(data, cache, verbose=False, profile=a.profile, size=a.size)
    ref = Q.oracle_steps(m["occ"], m["start"], m["goal_cell"], m["goal"][2])
    clear = PL.Clearance(m["occ"])
    max_ticks = max(3000, 3 * int(m["plan_ticks"] or 1000))
    print(f"DRY-RUN {a.challenge} ({m['occ'].shape[0]}x{m['occ'].shape[1]}) profile={a.profile} "
          f"plan={m['plan_ticks']} ref={ref} spl0.95_limit={ref/0.95:.1f}", flush=True)
    scores = []
    for ms in range(a.seeds):
        rng = np.random.default_rng(ms)
        shift_ang = rng.uniform(0, 2 * math.pi)
        true_goal = np.array(m["goal"], float) + np.array([a.goal_shift * math.cos(shift_ang),
                                                           a.goal_shift * math.sin(shift_ang), 0.0])
        ag = SimAgent(m, None, max_ticks=max_ticks, profile=a.profile, ref_ticks=ref)
        ag.setup(None)
        ag.rng = rng
        ag.true_goal = true_goal
        truth = np.array(m["start"], float)
        ag.truth = truth.copy()
        minclr = 9.0
        ticks = 0
        collisions = 0
        think = 0.0
        tmax = 0.0
        checked_in = False
        while ticks < max_ticks:
            t0 = time.perf_counter()
            dec = ag.act(Observation(image=None, step=ticks, steps_left=max_ticks - ticks))
            dt = time.perf_counter() - t0
            think += dt
            tmax = max(tmax, dt)
            act, rep = dec if isinstance(dec, tuple) else (dec, 1)
            if int(act) & int(Action.CHECKIN):
                checked_in = True
                break
            for _ in range(rep):
                v = (0.03 if int(act) & 1 else 0.0) - (0.03 if int(act) & 2 else 0.0)
                w = (0.06 if int(act) & 4 else 0.0) - (0.06 if int(act) & 8 else 0.0)
                if int(act) & 2 and not int(act) & 1:
                    w = -w
                v *= (1.0 + rng.normal(0, 0.1)) if v else 1.0
                w *= (1.0 + rng.normal(0, 0.0167)) if w else 1.0
                nxt = truth + np.array([v * math.cos(truth[2]), v * math.sin(truth[2]), w])
                if clear.at(nxt[0], nxt[1]) < 0.055:
                    collisions += 1
                    nxt[:2] = truth[:2]
                truth = nxt
                ticks += 1
                minclr = min(minclr, clear.at(truth[0], truth[1]))
            ag.truth = truth.copy()
        d = math.hypot(truth[0] - true_goal[0], truth[1] - true_goal[1])
        h = math.degrees(abs((truth[2] - true_goal[2] + math.pi) % (2 * math.pi) - math.pi))
        spl = min(1.0, ref / max(ticks, 1)) if (checked_in and ref) else 0.0
        pts = rubric_points(d, h, spl) if checked_in else 0.0
        scores.append(pts)
        print(f"  seed {ms:2d}: pts={pts:4.1f}/10 ticks={ticks:4d} spl={spl:.3f} dist={100*d:4.2f}cm "
              f"head={h:4.2f}deg min_clr={100*minclr:4.1f}cm coll={collisions} "
              f"replans={ag.replans:2d}({ag.repairs} rep) think={think:4.1f}s(max {tmax:.2f}s)", flush=True)
    print(f"SUMMARY: {sum(s == 10.0 for s in scores)}/{len(scores)} at 10/10", flush=True)


if __name__ == "__main__":
    main()
