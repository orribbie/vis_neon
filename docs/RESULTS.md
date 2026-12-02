# Complete Results Ledger (`neon_vis`)

All numbers below are backed by machine-readable logs in [`results/live_runs_summary.json`](../results/live_runs_summary.json) and [`results/approaches_benchmark.json`](../results/approaches_benchmark.json).

| | |
|---|---|
| ![51x51 map](assets/slide4_fig1_51x51_map.png) | ![51x51 live run](assets/slide4_fig2_51x51_live_run.png) |

---

## 1. All 23 Live Evaluation Server Sessions (`21×21` through `51×51`)

23 server runs in total, 22 of them at `10.0/10`. `neon_v4` is **8/8 at `10.0/10`**: 4 runs on 2026-11-24, and 4 repeat runs on 2026-12-02 (`476a82f50386`, `ebb9c4ac3c6e`, `2cb27080c505`, `7426735b0d2a`) whose source files are byte-identical to release `e1ffeb2` (sha256 recorded in each `run-summary.json`). Every row is checked against the raw server `result.json` by `python results/verify_ledger.py`.

| Grid | Challenge ID | Profile | Session ID | Score | SPL | Steps (`Plan`) | Appr (`Ph`) | Dist (cm) | Head (°) | Min Clr (cm) | Think Total (`Mean / Max`) | Rej | Final Action |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`21×21`** | `d86a8f47a756` | `neon` | `e3a02bf34de4` | `10.0` | `1.000` | `356` (`347`) | `29` (`17`) | `0.98` | `0.25` | `9.0` | `7.39 s` (`20.7 / 140 ms`) | `0` | `CHECKIN` |
| **`21×21`** | `d86a8f47a756` | `neon_v2` | `a197a556c54f` | `10.0` | `1.000` | `367` (`340`) | `27` (`16`) | `1.42` | `0.89` | `8.1` | `11.60 s` (`31.5 / 455 ms`) | `0` | `CHECKIN` |
| **`21×21`** | `d86a8f47a756` | `neon_v3` | `37693b4dac54` | `10.0` | `1.000` | `356` (`333`) | `44` (`22`) | `0.61` | `1.20` | `7.0` | `11.30 s` (`31.7 / 203 ms`) | `0` | `CHECKIN` |
| **`21×21`** | `d86a8f47a756` | **`neon_v4`** | **`9c99e8e0105f`** | **`10.0`** | **`1.000`** | **`324`** (`323`) | `25` (`18`) | `1.16` | `0.41` | `8.6` | **`2.32 s`** (`7.1 / 164 ms`) | `0` | **`CHECKIN`** |
| **`21×21`** | `d86a8f47a756` | **`neon_v4`** | **`476a82f50386`** | **`10.0`** | **`1.000`** | **`325`** (`323`) | `16` (`9`) | `0.66` | `2.39` | `9.0` | **`2.06 s`** (`6.3 / 163 ms`) | `0` | **`CHECKIN`** |
| **`31×31`** | `7334034f4eb3` | `neon` | `c02d1accbd6f` | `10.0` | `1.000` | `606` (`557`) | `21` (`6`) | `1.06` | `1.40` | `8.0` | `11.70 s` (`19.3 / 1642 ms`) | `0` | `CHECKIN` |
| **`31×31`** | `7334034f4eb3` | `neon_v2` | `15697bf2dbfd` | `10.0` | `1.000` | `664` (`550`) | `14` (`3`) | `0.62` | `0.34` | `7.8` | `20.39 s` (`30.7 / 643 ms`) | `0` | `CHECKIN` |
| **`31×31`** | `7334034f4eb3` | `neon_v3` | `4da99a7c55b8` | `10.0` | `1.000` | `580` (`534`) | `32` (`17`) | `0.80` | `1.05` | `8.5` | `16.54 s` (`28.5 / 178 ms`) | `0` | `CHECKIN` |
| **`31×31`** | `7334034f4eb3` | **`neon_v4`** | **`a3cf645d48af`** | **`10.0`** | **`1.000`** | `653` (`533`) | `40` (`20`) | **`0.67`** | **`0.20`** | `7.0` | **`5.41 s`** (`8.3 / 162 ms`) | `0` | **`CHECKIN`** |
| **`31×31`** | `7334034f4eb3` | **`neon_v4`** | **`ebb9c4ac3c6e`** | **`10.0`** | **`1.000`** | `701` (`533`) | `36` (`18`) | `0.65` | `1.12` | `6.0` | **`5.32 s`** (`7.6 / 150 ms`) | `0` | **`CHECKIN`** |
| **`41×41`** | `fa948e96c322` | `neon` | `89ed4e0a4563` | `10.0` | `1.000` | `490` (`459`) | `45` (`11`) | `0.34` | `1.80` | `8.0` | `16.43 s` (`33.5 / 1586 ms`) | `0` | `CHECKIN` |
| **`41×41`** | `fa948e96c322` | `neon_v2` | `d65d7df415eb` | `10.0` | `1.000` | `471` (`445`) | `39` (`5`) | `0.86` | `0.01` | `7.0` | `14.26 s` (`30.2 / 730 ms`) | `0` | `CHECKIN` |
| **`41×41`** | `fa948e96c322` | `neon_v2` | `92d2a707e4d4` | `10.0` | `1.000` | `487` (`445`) | `41` (`6`) | `0.36` | `2.11` | `8.5` | `16.29 s` (`33.4 / 2287 ms`) | `0` | `CHECKIN` |
| **`41×41`** | `fa948e96c322` | `neon_v3` | `517fb66faa10` | `10.0` | `1.000` | `445` (`433`) | `45` (`25`) | `0.44` | `1.26` | `8.9` | `12.51 s` (`28.1 / 303 ms`) | `0` | `CHECKIN-noplan` |
| **`41×41`** | `fa948e96c322` | **`neon_v4`** | **`e7f01c018c69`** | **`10.0`** | **`1.000`** | **`445`** (`436`) | `46` (`26`) | `1.07` | `1.13` | `8.1` | **`4.99 s`** (`11.2 / 190 ms`) | `0` | **`CHECKIN`** |
| **`41×41`** | `fa948e96c322` | **`neon_v4`** | **`2cb27080c505`** | **`10.0`** | **`1.000`** | **`424`** (`436`) | `33` (`15`) | `0.78` | `1.75` | `8.9` | **`3.75 s`** (`8.8 / 148 ms`) | `0` | **`CHECKIN`** |
| **`51×51`** | `70594c50463a` | `neon` *(pre-fix)* | `4014f8c1b137` | `0.0` | `0.000` | `582` (`450`) | `124` (`0`) | `N/A` | `N/A` | `8.0` | `20.54 s` (`35.2 / 1826 ms`) | `65` | `CHECKIN-noplan` |
| **`51×51`** | `70594c50463a` | `neon` | `fedcd5faa711` | `10.0` | `1.000` | `556` (`523`) | `53` (`23`) | `1.52` | `0.53` | `7.3` | `19.16 s` (`34.4 / 1331 ms`) | `0` | `CHECKIN` |
| **`51×51`** | `70594c50463a` | `neon_v2` | `f0aa86f08a87` | `10.0` | `1.000` | `581` (`527`) | `55` (`24`) | `0.77` | `0.26` | `8.0` | `19.71 s` (`33.9 / 1551 ms`) | `0` | `CHECKIN` |
| **`51×51`** | `70594c50463a` | `neon_v2` | `2997400be86b` | `10.0` | `1.000` | `559` (`527`) | `55` (`18`) | `1.38` | `1.61` | `8.0` | `17.66 s` (`31.5 / 535 ms`) | `0` | `CHECKIN-noplan` |
| **`51×51`** | `70594c50463a` | `neon_v3` | `7146171f24c8` | `10.0` | `1.000` | `594` (`513`) | `138` (`96`) | **`0.51`** | **`0.08`** | `8.0` | `17.94 s` (`30.2 / 209 ms`) | `0` | `CHECKIN` |
| **`51×51`** | `70594c50463a` | **`neon_v4`** | **`545f81b75788`** | **`10.0`** | **`1.000`** | **`526`** (`512`) | **`58`** (`32`) | `0.93` | `0.64` | **`8.9`** | **`5.06 s`** (`9.6 / 174 ms`) | `0` | **`CHECKIN`** |
| **`51×51`** | `70594c50463a` | **`neon_v4`** | **`7426735b0d2a`** | **`10.0`** | **`1.000`** | `545` (`512`) | `71` (`51`) | `0.85` | `1.08` | `8.5` | **`4.42 s`** (`8.1 / 149 ms`) | `0` | **`CHECKIN`** |

---

## 2. Three-Paradigm Distinct-Approach Benchmark (`source/gridnav/benchmark_approaches.py`)

Identical fresh `31×31` noisy local maze (`seed=202`, 3 exploration routes, `capture_every=3`, `student_files=True`, `DEFAULT_NOISE`, `ref=886` ticks, zero ground truth):

| Approach | Outcome | Score | SPL | Steps (`Plan`) | Final Dist / Head | Build Time | Think Total (`Mean / P95 / Max`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Course VLAD Baseline** (`AutoVLADBaselineAgent`, `vlad.py`) | `budget_exhausted` | `0.0/10` | `0.000` | `1,500` | `606.44 cm / 61.6°` | `1.96 s` | `28.40 s` (`18.9 / 28.3 / 86 ms`) |
| **Topological Keyframe Graph** (`VisualMap` + `PerceptionAgent`) | `budget_exhausted` | `0.0/10` | `0.000` | `1,500` | `608.28 cm / 7.08°` | `126.20 s` | `42.33 s` (`141.1 / 254.2 / 281 ms`) |
| **Metric Lattice SLAM (`gridnav neon` v1)** | `checkin` | **`10.0/10`** | **`1.000`** | `605` (`560`) | `1.67 cm / 0.87°` | `66.41 s` | `4.87 s` (`8.1 / 51.7 / 78 ms`) |
| **Metric Lattice SLAM + DVO + C99 (`gridnav neon_v4`)** | **`checkin`** | **`10.0/10`** | **`1.000`** | **`545`** (`537`) | **`1.06 cm / 0.36°`** | **`9.42 s`** | **`1.83 s`** (`3.4 / 6.3 / 54 ms`) |

### Goal localization evidence (`target.py : localize_visual`, `neon_v4`)
- **Course VLAD top-1 on `51×51` (`traj_1/415.jpg`, `sim=0.229`):** `223.11 s` runtime. Its frame position is `9.3 cm` from the `neon_v4` goal estimate. The server maze has no ground truth, so this is not an absolute error. VLAD gives no heading.
- **RootSIFT refinement shift (geometric → refined goal), from `visual_target.vis_shift_cm` in each `gridnav-mission-neon_v4.json`:** `0.89 / 1.00 / 0.62 / 0.37 cm` on `21/31/41/51`, with `276 / 59 / 40 / 77` inliers.
  - `reranked = false` on all 4 grids (1–2 candidates checked), so the geometric winner was always kept.
  - The refinement has not been shown to resolve look-alike rooms on these grids.
- **Closed-loop RGB accuracy on unseen mazes (known occupancy):** median arrival error `0.55 cm` on the 4-maze unseen-RGB gauntlet (`rgb_gauntlet.py`, seeds `21:101, 31:202, 41:303, 51:404`), which uses ground-truth occupancy (`sim.occupancy`, `known=True`) and exercises closed-loop RGB tracking, geometric target localization (`target.localize`), planning, and docking (not full SLAM or `localize_visual`).
- *Withdrawn:* the earlier "`0.40 cm` depth-only / `0.04 cm` joint" pre-tick-0 errors. They were measured against the refined goal itself, which is circular.

---

## 3. Component & Stress Benchmarks

### 5-Tick Offline Visual Odometry Ablation (75 Ground-Truth Pairs)
| VO Method | Coverage | Outliers | Median Pos Error | Mean Runtime |
|---|---:|---:|---:|---:|
| Legacy ORB (`vo.py`) | `94.7%` | `8.5%` | `~1.8 cm` | `14.4 ms` |
| RootSIFT (`wall_localization.py`) | `73.3%` | `0.0%` | `~0.9 cm` | `28.4 ms` |
| **`DVO-SE2` (`vo_v2.py : direct_se2_vo`)** | **`100.0%`** | **`0.0%`** | **`0.56 cm`** | **`5.8 ms`** |
| **`ORB+DVO` Hybrid (`vo_v2.py : hybrid_dvo_vo`)** | **`100.0%`** | **`0.0%`** | **`0.49 cm`** | `~10 ms` |

### Micro-Benchmarks & Robustness Suites (`neon_v4` vs. `neon_v3`)
- **Per-tick Perception + EKF Speedup:** `observe.py` `4.651 → 0.569 ms` (`8.2×`, `0.00e+00` diff); `track.py:_orient()` `5.873 → 0.146 ms` (`40.3×`, `max_eigvec_err = 3.33e-16`); total perception + EKF **`11.38 → 1.601 ms/tick`**.
- **Micro-Dock Reachability Stress (`sub_cm_touchup_9mm`, `Δθ₀ = 0.03 rad`):** `v3` timed out at `80,001` nodes (`46.56 ms`) → `v4` `micro_dock_c` solved in **`0.06 ms` (`60` nodes, `1.87 mm`)**.
- **48-Episode Paired CRN Stress Gauntlet (`T0–T2`, all 4 grids):** `neon_v4` **`100.0%` (`48/48`)** vs. `neon_v3` `97.9%` (`47/48`), `-40.7` mean ticks (`536.2 → 495.5`), `0` collisions, `0` `<7 cm` wall-clearance breaches.
- **4-Maze Unseen-RGB Gauntlet, known occupancy (`rgb_gauntlet.py`, `21:101, 31:202, 41:303, 51:404`):** tests closed-loop RGB tracking, depth target localization, planning & docking on unseen mazes with ground-truth occupancy (not full SLAM) — **`4/4` `10.0/10`**, `0.55 cm` median arrival error (vs. `v3` `0.74 cm`), `1.95 s` mean think, `-106` ticks on unseen `41×41` (`692 → 586`).
- **Dormant 360° Kidnapped-Robot Recovery (offline test; never triggered in the 23 live runs):** `0 ms` overhead on healthy ticks; recovers `+57 cm / +125°` teleport to **`0.24 cm / 0.15°` in `177 ms`**, and `180°` spin to **`0.01 cm / 0.18°` in `154 ms`**.

![Failure Analysis: Attempt 1 Full-FOV Scrape Shift and Discrete Turn Lattice Reachability](assets/report_fig3_failure_analysis.png)

*Fig 3 is regenerated by [`docs/figures/make_fig3_failure.py`](figures/make_fig3_failure.py). RMS 2.5 triggers a lattice retry; RMS > 3.0 (or > 1.6 with a jump > 7 cm) rejects the fix (`agent.py : GridNavAgent._localize`). Ticks with no valid fit are drawn clipped.*
