[← Main Report (`neon_v6`)](../README.md) · [All Archived Versions](README.md)

# ROB-GY 6203 Final Report — mock on the 51×51 challenge `70594c50463a`

This is the report rehearsed on a practice challenge, in the order of the course's
7-slide template. Paste-ready text with word counts is in
[`SLIDES_PASTE.md`](SLIDES_PASTE.md). Everything marked **TODO(final)** must be replaced
with the official Final Challenge values once the scored run has been made (with the user's
explicit approval). Every other number below comes from `results/live_runs_summary.json`,
which matches the server's `result.json` files (check with `python results/verify_ledger.py`).

---

## Slide 1 — Title and Declaration

**Robot Perception Course Project**
**Final Report: TODO(team)[Team Name]**
TODO(team)[Team Member1 Name] (TODO(team)NetID1)
TODO(team)[Team Member2 Name] (TODO(team)NetID2)

| Declaration | Your answer |
|---|---|
| Challenge ID | TODO(final)[Final Challenge ID] *(mock: `70594c50463a`, 51×51 practice challenge)* |
| Selected run ID | TODO(final)[Final Run ID, marked * on slide 6] *(mock: `545f81b75788`, neon_v4, 10.0/10)* |
| Autonomous or human in the loop | Autonomous. A person only launches `run_challenge.py` (offline prepare, then the approved online run). No person chooses the goal or route, drives, or checks in. |
| AI tools used | Antigravity coding agent (Gemini): drafted code (C99 A\*, DVO-SE2 servo, benchmarks), audited code and results, and drafted the report. We verified every result locally and on the server. |

---

## Slide 2 — Description of the Problem and References (2 pts)

### Problem (1 pt) — 48 words (limit 60)

> Drive a simulated robot from its spawn to a hidden goal pose in an unseen maze, using only 320×240 RGB frames, the offline exploration recordings and four goal photos. Success: CHECKIN within 0.10 m and 10° of the goal (arrival requires ≤0.20 m, ≤20°) with SPL ≥ 0.95.

### References (1 pt)

| Paper, tool or library | Used in function (1 to 6) |
|---|---|
| OpenCV (`cv2`): SIFT + BFMatcher, `pyrDown`, `Sobel`, `remap` | 3, 4, 6 |
| Arandjelović & Zisserman (2012), *Three things everyone should know to improve object retrieval* (RootSIFT) | 4, 6 |
| NumPy & SciPy: `sliding_window_view`, `ndimage.distance_transform_edt`, `csgraph.dijkstra` | 1, 2, 3, 5 |
| Engel, Sturm & Cremers (2013), *Semi-Dense Visual Odometry for a Monocular Camera* (direct photometric alignment, adapted to planar SE(2)) | 3, 6 |
| Hart, Nilsson & Raphael (1968), *A Formal Basis for the Heuristic Determination of Minimum Cost Paths* (A\*) | 5 |
| Kalman (1960), *A New Approach to Linear Filtering and Prediction Problems* | 2, 6 |

Tag evidence, from the code:
- **OpenCV.** `cv2.cvtColor` in `build_map.py:106`. `vo_v2.direct_se2_vo` uses `pyrDown`, `Sobel` and `remap`; it runs in `build_map` (function 3) and in the servo (function 6). `cv2.SIFT_create`/`BFMatcher` are in `wall_localization.py:99,157`, called by `target.localize_visual` (function 4) and `agent._goal_relative` (function 6).
- **RootSIFT.** `wall_localization.py:128`.
- **NumPy/SciPy.**
  - `observe.py` is pure NumPy (function 1).
  - `sliding_window_view` is in `track.py:150` (function 2).
  - `mapping.WallEvidence` and the `planner.Clearance` EDT (`planner.py:95`) belong to function 3.
  - `csgraph.dijkstra` (`planner.py:143`) belongs to function 5.
- **Kalman.** `track.Tracker` (covariance-weighted update, function 2) and `use_kalman_servo` (`agent.py`, function 6).

---

## Slide 3 — Method: the Six Functions (4 pts)

Constants are for profile `neon_v4` (`source/gridnav/agent.py` `PROFILES["neon_v4"]`).
TODO(final): if the final run uses `opus_v5`, add its check-in changes to row 6 (see [`README.md`](../README.md#reproduce--repo-layout)).

| Function (points) | Technique | Input to output | Key parameter, with value | Why this choice |
|---|---|---|---|---|
| 1 Perception (0.5) | Horizon-sliced `float32` wall-edge segmentation (sky mask + checkerboard floor mask, 3-px run filter) | 320×240 BGR frame → `Scan(top, bottom, depth, weight)`, 320 metric rays | `WALL_ABOVE = 0.0910 m`, `FX = 92.0`, sky thresh 244, floor tol 9.0 | Fixed wall height turns wall edges into a texture-invariant 2-D LiDAR scan that ignores repeated wallpaper. Slicing cut the time from 4.65 to 0.57 ms per frame with identical output. |
| 2 Localization (1) | Vectorized 2×2 PCA wall normals + Huber point-to-line Gauss-Newton update against a 1 cm `MapField`, jump gate, dormant 360° recovery | Action + `Scan` + `MapField` → SE(2) pose and 3×3 covariance | `k = 4`, Huber `z < 2.0`, reject if `rms > 3.0` or (`rms > 1.6` and jump `> 0.07 m`), recovery at `rej_streak ≥ 3` | Axis-aligned normals stop corridor sliding. PCA vectorization cut `_orient` from 5.87 to 0.15 ms. Recovery is dormant (0 triggers in 23 live runs). In offline tests it recovered a +57 cm/125° teleport or a 180° spin in 154–177 ms. |
| 3 Environment representation (0.5) | Offline multi-pass 0.40 m lattice SLAM with 5-tick DVO-SE2 VO, front-cone scrape gating, prefix-sum slip trimming, log-odds wall evidence; built before tick 0, checked online by `_verify_walls` | Unposed `traj_0..4` recordings → cropped `occ`/`known` grid + 1 cm `Clearance` EDT and `MapField` | `CELL = 0.20 m`, `LATTICE = 0.40 m`, scrape if `depth[100:220] < 0.13 m`, `verify_range = 1.85 m`, wall vote `≥ 25` with 2.5× margin | 5-tick jumps (~15 cm/17°) break sparse ORB (8.5 % outliers). DVO-SE2 tracked 100 % with 0 % outliers. Front-cone gating removed the −0.40 m corridor error on 51×51 (98.9 % coverage, 0 unknown cells on the path). |
| 4 Goal localization (1) | Coarse-to-fine 360° raycast depth matching of the 4 target views, then RootSIFT refinement against tracked exploration keyframes | `target.jpg` (4 views) + map + keyframe poses → goal `(x, y, θ)` | `TARGET_TOP_K = 13.00`, `TARGET_BOT_K = 14.89`, keyframe radius 0.65 m (`qual ≥ 100`), `inliers ≥ 14` | Target photos sit 0.048 m below the live camera, so depth matching uses a rescaled K (13.00/14.89). On 51×51 it wins at cost 0.525 (margin 5.54). RootSIFT refinement moved the goal 0.37–1.00 cm on the 4 grids. On 4 unseen mazes with known occupancy (`rgb_gauntlet.py`), closed-loop RGB tracking, target localization, planning and docking reached 0.55 cm median arrival error. |
| 5 Planning and control (0.5) | C99 continuous-action A\* (`plan_route_c`) with soft ESDF wall centering, local repair, and C99 5 mm `micro_dock_c` | Pose, goal, `Clearance` → action sequence (F, F+L, F+R, L, R, B, B+L, B+R) | `clearance = 0.10 m`, `clr_pref = 0.135 m`, `plan_eps = 1.00`, `micro_res = 0.005 m`, `aim_yaw_tol = 0.032 rad` (≥ TURN/2) | Curved F+turn arcs beat the 829-tick reference by 303 ticks on 51×51 (526 live steps, SPL 1.000). The C99 initial plan takes 0.14 s, against 1.14 s in Python. The 0.032 rad floor removes unreachable headings (0 CHECKIN-noplan in 8 neon_v4 server runs). |
| 6 Check-in decision (0.5) | Live→target direct SE(2) photometric servo (DVO-SE2, `dz = +0.048 m`) with RootSIFT fallback, fused in a 3-DOF Kalman filter | Live RGB + 4 target views (within 0.40 m) + map pose → `CHECKIN` when the photo estimate confirms arrival | `servo_pos_tol = 0.0085 m`, `servo_yaw_tol = 0.034 rad`, `tight_ticks = 16`, `relaxed_pos_tol = 0.018 m`, map distance ≤ 5 cm | Photo confirmation is at least 2× inside the 0.10 m/10° top tier. The worst of the 22 successful server runs was 1.52 cm/2.39°. The Kalman filter cut approach ticks from 138 to 58 on 51×51 (0.93 cm/0.64°). |

---

## Slide 4 — Method in Figures (part of Method)

| Figure 1 | Figure 2 |
|---|---|
| ![51x51 map](../docs/assets/slide4_fig1_51x51_map.png) | ![51x51 live run](../docs/assets/slide4_fig2_51x51_live_run.png) |
| **Caption:** The 51×51 occupancy map was built offline only from the exploration recordings: 7,908 tracked 5-tick frames (blue), 98.9 % coverage. Depth matching plus RootSIFT puts the goal at cell [33, 20] (red, cost 0.525, margin 5.54). The pre-fix map put it 0.40 m short at [31, 20] (orange ×). | **Caption:** Server run `545f81b75788` (neon_v4, orange) follows the 512-tick C99 plan (blue dashed) and checks in after 526 steps (SPL 1.000) at 0.93 cm/0.64°. Inset: the Kalman servo docks in 58 approach ticks; neon_v3 took 138. |

TODO(final): regenerate both figures for the Final Challenge map and selected run.

---

## Slide 5 — Approaches Tried and Your Own Idea

Local comparison: one fresh 31×31 maze (seed 202), 3 noisy exploration routes, the same motion noise, a 1,500-step budget, reference 886 ticks.

| Approach | Idea | Result (score, steps) | Why kept or dropped |
|---|---|---|---|
| Course baseline: RootSIFT + VLAD graph | VLAD retrieval (k = 128) + visual shortcut graph + action replay | 0.0/10, 1,500 steps (budget exhausted, 6.06 m off) | Dropped: repeated wallpaper collapses VLAD similarity (0.229); open-loop replay drifts. |
| Topological keyframe graph + RootSIFT servo | Sparse keyframe graph (1,330 nodes) + local relative-pose servo | 0.0/10, 1,500 steps (graph disconnected, 6.08 m off) | Dropped: matching fails across 3–5-tick jumps; 141 ms/tick. |
| Metric lattice SLAM + Python A\* (neon v1) | Wall-edge LiDAR + lattice SLAM + weighted A\* + RootSIFT servo | 10.0/10, 605 steps; server 51×51 10.0/10, 556 steps | Upgraded: Python A\* spikes of 1.3–2.3 s. |
| Metric lattice SLAM + DVO-SE2 + C99 A\* + Kalman (neon_v4) | Above + DVO-SE2 VO/servo, C99 A\* + 5 mm micro-dock, Kalman check-in | 10.0/10, 545 steps; server 8/8 runs 10.0/10 (51×51: 526 steps) | Kept: fastest (5.06 s total think on 51×51 vs 19.16 s), 0 CHECKIN-noplan. |

![Approaches and evolution](../docs/assets/report_fig2_approaches_and_evolution.png)

### Your own idea — 42 words (limit 50)

> Treat each RGB frame as a 2-D LiDAR: fixed wall height turns wall edges into metric depth, enabling lattice SLAM, metric A*, photometric docking. On one local maze VLAD and keyframe-graph baselines scored 0/10, ours 10/10; 8/8 neon_v4 server runs scored 10/10.

---

## Slide 6 — Results and Failure Analysis (2 pts)

### Results (1 pt): every server run on the reported challenge; selected run marked *

TODO(final): replace this table with every server run on the Final Challenge, failed or aborted runs included.

| Run ID | Score /10 | Steps | Distance (m) | Heading (deg) | SPL |
|---|---:|---:|---:|---:|---:|
| 4014f8c1b137 | 0.0 | 582 | — | — | 0.000 |
| fedcd5faa711 | 10.0 | 556 | 0.0152 | 0.53 | 1.000 |
| f0aa86f08a87 | 10.0 | 581 | 0.0077 | 0.26 | 1.000 |
| 2997400be86b | 10.0 | 559 | 0.0138 | 1.61 | 1.000 |
| 7146171f24c8 | 10.0 | 594 | 0.0051 | 0.08 | 1.000 |
| 545f81b75788 * | 10.0 | 526 | 0.0093 | 0.64 | 1.000 |
| 7426735b0d2a | 10.0 | 545 | 0.0085 | 1.08 | 1.000 |

### Failure analysis (1 pt)

**Failure 1: Attempt 1 (`4014f8c1b137`, 0/10), map corridor 0.40 m too short.**
- **Cause.** During mapping, scrape detection used the full field of view (`nanmin(depth) < 0.11`). It fired whenever the robot drove past a parallel side wall, which clamped forward steps from 0.15 m to 0.055 m and shortened corridor c = 1 by one cell (0.40 m).
- **Evidence.**
  - The goal landed at [31, 20] (y = 6.20 m) instead of [33, 20] (y = 6.60 m).
  - Trace, tick 104: `"loc": {"n": 176, "rms": 3.567, "rejected": true}` is the first of 65 rejected localizations.
  - Tick 582: `"dg": 0.0116, "action": "CHECKIN-noplan"` with 0 photo frames.
  - The Attempt 1 map was a pipeline build plus a manual `complete_map.py` pass. The fixed map was rebuilt by the pipeline alone.
- **Fix.** Scrape detection now uses only the front cone (`depth[100:220] < 0.13`), plus DVO-SE2 VO. Coverage reached 98.9 %, and runs 2–7 on this challenge all scored 10.0/10 with 0 rejections.

---

## Slide 6b — Failure Analysis (continued)

![Failure analysis](../docs/assets/report_fig3_failure_analysis.png)

*Left: scan-to-map RMS per tick. 2.5 triggers a lattice retry; 3.0 (or 1.6 with a 7 cm jump) rejects the fix; "no valid fit" ticks are clipped. Right: why heading tolerances below TURN/2 are unreachable.*

**Failure 2: docking churn and CHECKIN-noplan (neon_v2/v3).**
- **Cause.** Turns are quantized to 0.06 rad. With `aim_yaw_tol = 0.024 < TURN/2`, some goal headings could not be reached by any action sequence, so the 80k-node micro-planner timed out. A 7-frame median also cleared the plan on small shifts.
- **Evidence.**
  - `7146171f24c8` spent 138 approach ticks (96 photo frames).
  - Stress case `sub_cm_touchup_9mm` timed out at 80,001 nodes.
  - `517fb66faa10` and `2997400be86b` ended with CHECKIN-noplan.
- **Fix.** A yaw floor of 0.032 rad (≥ TURN/2), C99 `micro_dock_c` (touch-up in 0.06 ms, 60 nodes), and a 3-DOF Kalman goal filter. Approach dropped to 58 ticks with 0 CHECKIN-noplan in 8/8 neon_v4 server runs.

**Remaining limit (SPL margin).** On 31×31 neon_v4 used 653 and 701 steps, with 23 and 31 replans around unknown cells. The SPL 0.95 limit is 856 steps (reference 813/0.95), so 701 steps leaves 155 steps of headroom. TODO(final): report the Final Challenge's steps vs. reference.

---

## Slide 6c — All other server runs (practice challenges)

| Challenge | Run ID | Profile | Score /10 | Steps | Distance (m) | Heading (deg) | SPL |
|---|---|---|---:|---:|---:|---:|---:|
| d86a8f47a756 (21×21) | e3a02bf34de4 | neon | 10.0 | 356 | 0.0098 | 0.25 | 1.000 |
| d86a8f47a756 (21×21) | a197a556c54f | neon_v2 | 10.0 | 367 | 0.0142 | 0.89 | 1.000 |
| d86a8f47a756 (21×21) | 37693b4dac54 | neon_v3 | 10.0 | 356 | 0.0061 | 1.20 | 1.000 |
| d86a8f47a756 (21×21) | 9c99e8e0105f | neon_v4 | 10.0 | 324 | 0.0116 | 0.41 | 1.000 |
| d86a8f47a756 (21×21) | 476a82f50386 | neon_v4 | 10.0 | 325 | 0.0066 | 2.39 | 1.000 |
| 7334034f4eb3 (31×31) | c02d1accbd6f | neon | 10.0 | 606 | 0.0106 | 1.40 | 1.000 |
| 7334034f4eb3 (31×31) | 15697bf2dbfd | neon_v2 | 10.0 | 664 | 0.0062 | 0.34 | 1.000 |
| 7334034f4eb3 (31×31) | 4da99a7c55b8 | neon_v3 | 10.0 | 580 | 0.0080 | 1.05 | 1.000 |
| 7334034f4eb3 (31×31) | a3cf645d48af | neon_v4 | 10.0 | 653 | 0.0067 | 0.20 | 1.000 |
| 7334034f4eb3 (31×31) | ebb9c4ac3c6e | neon_v4 | 10.0 | 701 | 0.0065 | 1.12 | 1.000 |
| fa948e96c322 (41×41) | 89ed4e0a4563 | neon | 10.0 | 490 | 0.0034 | 1.80 | 1.000 |
| fa948e96c322 (41×41) | d65d7df415eb | neon_v2 | 10.0 | 471 | 0.0086 | 0.01 | 1.000 |
| fa948e96c322 (41×41) | 92d2a707e4d4 | neon_v2 | 10.0 | 487 | 0.0036 | 2.11 | 1.000 |
| fa948e96c322 (41×41) | 517fb66faa10 | neon_v3 | 10.0 | 445 | 0.0044 | 1.26 | 1.000 |
| fa948e96c322 (41×41) | e7f01c018c69 | neon_v4 | 10.0 | 445 | 0.0107 | 1.13 | 1.000 |
| fa948e96c322 (41×41) | 2cb27080c505 | neon_v4 | 10.0 | 424 | 0.0078 | 1.75 | 1.000 |

Profiles of the 7 runs on `70594c50463a`, in order: neon (pre-fix), neon, neon_v2, neon_v2, neon_v3, neon_v4, neon_v4.
Total: 23 server runs, 22 at 10.0/10, and neon_v4 8/8.

---

## Slide 7 — Code Map and Disclosure (2 pts)

### Code map (1 pt)

| Function | File : function |
|---|---|
| Perception | [`source/gridnav/observe.py : extract`](../source/gridnav/observe.py#L61-L103) |
| Localization | [`source/gridnav/track.py : Tracker.update`](../source/gridnav/track.py#L361-L425), called from [`source/gridnav/agent.py : GridNavAgent._localize`](../source/gridnav/agent.py#L630-L667) |
| Environment representation | [`source/gridnav/build_map.py : build`](../source/gridnav/build_map.py#L428-L537) + [`source/gridnav/mapping.py : WallEvidence`](../source/gridnav/mapping.py#L22-L150) |
| Goal localization | [`source/gridnav/target.py : localize_visual`](../source/gridnav/target.py#L146-L338) |
| Planning and control | [`source/gridnav/planner.py : plan_route`](../source/gridnav/planner.py#L305-L482) (C99 core [`astar_c.c : plan_route_c`](../source/gridnav/astar_c.c#L222)) |
| Check-in decision | [`source/gridnav/agent.py : GridNavAgent.act`](../source/gridnav/agent.py#L1194-L1309) (`_servo_update`) |

### Disclosure (1 pt)

| Item | Answer |
|---|---|
| Steps done by a person (goal, route, driving, check-in) | none. The operator only runs `make`, then `run_challenge.py --prepare-only`, then the approved `--online-approved` run from a local terminal. |
| A person must be present during the run | no |
| Weights or data outside the submitted zip | No learned weights. Course exploration recordings + `target.jpg` (downloaded through the SDK, not in the zip). `odom_c3.json`/`odom_c5.json` action priors were calibrated offline from local-simulator ground-truth poses (`vis_nav_sim` seeds 21–26); they are in the zip. |
| Files not submitted | `data/`, `cache/` (rebuilt by `--prepare-only`), `libastar_c.so` (built by the root `Makefile`), `.env`, `vis_nav_player/scratch/odom_table.py` (odometry-prior generator) |

TODO(final):
- If the final run passes an explicit `--size N`, add "operator passes `--size N`" to the first row and to Slide 1.
- If any manual map step is used, list it.
