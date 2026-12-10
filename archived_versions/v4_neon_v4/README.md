[← Main Report (`neon_v6`)](../../README.md) · [All Archived Versions](../README.md)

# Version 4 — `neon_v4` (Flagship Release)

**Profile definition:** [`source/gridnav/agent.py#L107-L119`](../../source/gridnav/agent.py#L107-L119)

`neon_v4` is our **flagship production controller**, combining `3.3×` lower live runtime (`17.78 s` combined across all 4 grids), **zero `CHECKIN-noplan`** across all 8 `neon_v4` server runs and the offline suites, **`100.0%` (`48/48`)** Paired CRN robustness, RootSIFT goal refinement (moved the goal `0.37–1.00 cm` on the 4 grids), and dormant 360° kidnapped-robot recovery.

---

## Six Tier-1 Upgrades Over `v3` (`neon_v3`)

| # | Upgrade | Technical Mechanism & Verified Speedup / Impact | Code Pointer |
|---|---|---|---|
| **1** | **Vectorized `float32` Horizon-Sliced Perception (`8.2×`)** | Eliminated `float64` upcasting in `floor_mask()` and sliced sky/floor search to `[:123]` and `[117:]`: **`4.651 → 0.569 ms`** (`0.00e+00` numerical depth difference) | [`observe.py : floor_mask()`](../../source/gridnav/observe.py#L37-L49), [`extract()`](../../source/gridnav/observe.py#L61-L103) |
| **2** | **Closed-Form Vectorized 2×2 PCA Normals (`40.3×`)** | Replaced per-column SVD/eigen loops in `_orient()` with closed-form vectorized 2×2 covariance eigenvectors: **`5.873 → 0.146 ms`** (`max_eigvec_err = 3.33e-16`). Total perception + EKF dropped **`11.38 → 1.60 ms/tick`** | [`track.py : _orient()`](../../source/gridnav/track.py#L130-L170) |
| **3** | **C99 5 mm `micro_dock_c` + Reachable `TURN/2` Yaw Floor** | Added tube-free `5 mm` final-approach A\* in C99 (`0.05–2.10 ms`) and enforced `eff_yaw_tol ≥ 0.5*TURN + 0.0015 = 0.0315 rad` (`aim_yaw_tol=0.032`, `servo_yaw_tol=0.034`). Fixed `sub_cm_touchup_9mm` from `80,001`-node timeout (`46.6 ms`) to **`60` nodes (`0.06 ms`, `1.87 mm`)** — **zero `CHECKIN-noplan`** | [`astar_c.c : micro_dock_c()`](../../source/gridnav/astar_c.c#L436), [`planner.py : micro_dock()`](../../source/gridnav/planner.py#L485-L529), [`agent.py : _replan()`](../../source/gridnav/agent.py#L1075-L1167) |
| **4** | **3-DOF Diagonal Kalman Goal Filter + Plan Hysteresis** | Replaces 7-frame sliding median with recursive diagonal Kalman filtering and preserves active docking plans unless endpoint error exceeds tolerance — cut `51×51` approach ticks **`138 → 58`** (`594 → 526` total steps) | [`agent.py : _servo_update()`](../../source/gridnav/agent.py#L531-L609) |
| **5** | **Joint Geometric + Visual Offline Target Localization** | Matches top raycast hypotheses against tracked offline keyframes within `0.65 m` using RootSIFT (`joint_cost = geo - min(3.0, 0.025*inliers)`). Refined on **4/4 real grids** (`276`, `59`, `40`, `77` inliers; shift `0.89 / 1.00 / 0.62 / 0.37 cm`). The geometric winner was never re-ranked (`reranked = false`), so aliasing resistance is untested on these grids | [`target.py : localize_visual()`](../../source/gridnav/target.py#L146-L338) |
| **6** | **Dormant 360° Kidnapped-Robot Recovery** | Zero overhead (`0 ms`) on healthy ticks; activates only at `rej_streak ≥ 3` to relocalize globally across the lattice. Verified: recovers `+57 cm / +125°` teleport to **`0.24 cm / 0.15°` in `177 ms`** and `180°` spin to **`0.01 cm / 0.18°` in `154 ms`** | [`agent.py : _global_recover()`](../../source/gridnav/agent.py#L669-L749) |

---

## Profile Parameters ([`agent.py#L107-L119`](../../source/gridnav/agent.py#L107-L119))

```python
"neon_v4": dict(
    clearance=0.10, plan_pos_tol=GOAL_POS_TOL - 0.01, plan_yaw_tol=GOAL_YAW_TOL - 0.02,
    servo_pos_tol=0.0085, servo_yaw_tol=0.034,
    aim_pos_tol=0.006, aim_yaw_tol=0.032, local_repair=True,
    single_view_inliers=20, confirm_ticks=30,
    tight_ticks=16, relaxed_pos_tol=0.018, relaxed_aim_pos_tol=0.010,
    plan_eps=1.00, replan_eps=1.08, max_replan_nodes=250_000,
    tight_replan_nodes=120_000, rejoin_nodes=60_000,
    optimistic_llr=150.0, verify_online=True, verify_range=1.85,
    clr_pref=0.135, clr_weight=35.0,
    use_ct_steer=False, error_weighted_servo=True,
    use_dvo_servo=True, use_kalman_servo=True,
    use_micro_dock_c=True, visual_target_refine=True,
    global_recovery=True,
)
```

---

## Live Evaluation Server Results

**4-grid summary:** **`4/4` `10.0/10` (`SPL = 1.000`)**, **`1,948` total steps**, **`17.78 s` combined think time** (`3.3×` faster than `v3`'s `58.28 s`), **`190 ms` worst peak**, **`0` `CHECKIN-noplan`**, **`0` rejected localizations**.

| Grid | Challenge ID | Session ID | Score | SPL | Steps (`Plan`) | Approach (`Photo`) | Distance | Heading | Min Clr | Think Total (`Mean / Max`) | Final Action |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`21×21`** | `d86a8f47a756` | `9c99e8e0105f` | **`10.0/10`** | `1.000` | **`324`** (`323`) | `25` (`18`) | `1.16 cm` | `0.41°` | `8.6 cm` | **`2.32 s`** (`7.1 / 164 ms`) | `CHECKIN` |
| **`31×31`** | `7334034f4eb3` | `a3cf645d48af` | **`10.0/10`** | `1.000` | `653` (`533`) | `40` (`20`) | **`0.67 cm`** | **`0.20°`** | `7.0 cm` | **`5.41 s`** (`8.3 / 162 ms`) | `CHECKIN` |
| **`41×41`** | `fa948e96c322` | `e7f01c018c69` | **`10.0/10`** | `1.000` | **`445`** (`436`) | `46` (`26`) | `1.07 cm` | `1.13°` | `8.1 cm` | **`4.99 s`** (`11.2 / 190 ms`) | `CHECKIN` |
| **`51×51`** | `70594c50463a` | **`545f81b75788`** | **`10.0/10`** | `1.000` | **`526`** (`512`) | **`58`** (`32`) | **`0.93 cm`** | `0.64°` | **`8.9 cm`** | **`5.06 s`** (`9.6 / 174 ms`) | `CHECKIN` |

**2026-12-02 repeat runs** (source byte-identical to release `e1ffeb2`):

| Grid | Challenge ID | Session ID | Score | SPL | Steps (`Plan`) | Approach (`Photo`) | Distance | Heading | Min Clr | Think Total (`Mean / Max`) | Final Action |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`21×21`** | `d86a8f47a756` | `476a82f50386` | **`10.0/10`** | `1.000` | `325` (`323`) | `16` (`9`) | `0.66 cm` | `2.39°` | `9.0 cm` | `2.06 s` (`6.3 / 163 ms`) | `CHECKIN` |
| **`31×31`** | `7334034f4eb3` | `ebb9c4ac3c6e` | **`10.0/10`** | `1.000` | `701` (`533`) | `36` (`18`) | `0.65 cm` | `1.12°` | `6.0 cm` | `5.32 s` (`7.6 / 150 ms`) | `CHECKIN` |
| **`41×41`** | `fa948e96c322` | `2cb27080c505` | **`10.0/10`** | `1.000` | `424` (`436`) | `33` (`15`) | `0.78 cm` | `1.75°` | `8.9 cm` | `3.75 s` (`8.8 / 148 ms`) | `CHECKIN` |
| **`51×51`** | `70594c50463a` | `7426735b0d2a` | **`10.0/10`** | `1.000` | `545` (`512`) | `71` (`51`) | `0.85 cm` | `1.08°` | `8.5 cm` | `4.42 s` (`8.1 / 149 ms`) | `CHECKIN` |

Across both sets: **8/8 at `10.0/10`**, worst arrival `1.16 cm` and `2.39°`.

---

## Offline Stress & Generalization Benchmarks

- **48-Episode Paired CRN (`T0–T2`, all 4 grids):** **`100.0%` (`48/48`)** vs. `neon_v3` `97.9%` (`47/48`), `-40.7` mean ticks (`536.2 → 495.5`), `0` collisions, `0` `<7 cm` wall-clearance breaches.
- **4-Maze Unseen-RGB Gauntlet, known occupancy (`rgb_gauntlet.py`, `21:101, 31:202, 41:303, 51:404`):** closed-loop RGB tracking, depth target loc, planning & docking given ground-truth occupancy (not full SLAM) — **`4/4` `10.0/10`**, **`0.55 cm`** median distance (vs. `v3` `0.74 cm`), **`1.95 s`** mean think time (`-106` ticks on unseen `41×41`: `692 → 586`).
- **3-Paradigm Head-to-Head (`31×31` noisy local, `seed=202`):** **`10.0/10`**, `545` steps, `1.06 cm / 0.36°`, `1.83 s` think (`3.36 ms/tick`) vs. VLAD `0/10` (`28.4 s`), VisualMap `0/10` (`42.3 s`), and `neon` v1 `10/10` (`605` steps, `4.87 s`).

---

## How to Run

```bash
make   # Build source/gridnav/libastar_c.so
python source/gridnav/run_challenge.py --challenge <CHALLENGE_ID> --profile neon_v4 --prepare-only   # offline (default); --size auto
python source/gridnav/run_challenge.py --challenge <CHALLENGE_ID> --profile neon_v4 --online-approved  # ONE counted attempt; explicit approval only
```

Run `make` first. See the [main README](../../README.md#reproduce--repo-layout) for data placement, `--size`, caching and the approval rule.
