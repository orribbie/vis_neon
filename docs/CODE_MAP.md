# Code Map — Direct Function & Module Index

This document maps every conceptual component of **`neon_vis`** directly to its source file and exact line range so reviewers, teammates, and course graders can jump straight to any function implementation.

---

## 1. Six-Function Rubric Code Map

| Rubric Function | Primary Implementation | Supporting / Helper Functions | Notes |
|---|---|---|---|
| **1. Perception** | [`source/gridnav/observe.py : extract()`](../source/gridnav/observe.py#L61-L103) | [`floor_mask()`](../source/gridnav/observe.py#L37-L49), [`sky_mask()`](../source/gridnav/observe.py#L52-L53), [`Scan`](../source/gridnav/observe.py#L30-L34), [`geometry.py : depth_from_top()`](../source/gridnav/geometry.py#L109-L110), [`depth_from_bottom()`](../source/gridnav/geometry.py#L113-L114) | Horizon-sliced `float32` sky/floor wall-edge extraction (`0.57 ms/frame`, `320` metric rays) |
| **2. Localization** | [`source/gridnav/track.py : Tracker.update()`](../source/gridnav/track.py#L361-L425) | [`_orient()`](../source/gridnav/track.py#L130-L170), [`MapField`](../source/gridnav/track.py#L651-L700), [`field_residuals()`](../source/gridnav/track.py#L703-L735), [`agent.py : _localize()`](../source/gridnav/agent.py#L630-L667), [`_global_recover()`](../source/gridnav/agent.py#L669-L749) | Vectorized 2×2 PCA wall normals (`0.15 ms`), Huber EKF against `1 cm` `MapField`, dormant 360° kidnapped-robot recovery |
| **3. Environment Representation** | [`source/gridnav/build_map.py : build()`](../source/gridnav/build_map.py#L428-L537) | [`track_traj()`](../source/gridnav/build_map.py#L132-L249), [`clean_prefix_len()`](../source/gridnav/build_map.py#L336-L400), [`build_auto()`](../source/gridnav/build_map.py#L702-L719), [`mapping.py : WallEvidence`](../source/gridnav/mapping.py#L22-L150), [`vo_v2.py : direct_se2_vo()`](../source/gridnav/vo_v2.py#L300-L443), [`agent.py : _verify_walls()`](../source/gridnav/agent.py#L751-L812) | Multi-pass `0.40 m` lattice SLAM with front-cone scrape gating, 5-tick `DVO-SE2` VO, log-odds `WallEvidence` grid, and online `1.85 m` wall verification |
| **4. Goal Localization** | [`source/gridnav/target.py : localize_visual()`](../source/gridnav/target.py#L146-L338) | [`localize()`](../source/gridnav/target.py#L98-L139), [`range_profile()`](../source/gridnav/target.py#L47-L73), [`score_profile()`](../source/gridnav/target.py#L76-L83), [`candidates()`](../source/gridnav/target.py#L86-L95) | Coarse-to-fine 360° depth raycast (`nb=720→2880`) + offline RootSIFT keyframe confirmation (`joint_cost`) |
| **5. Planning & Control** | [`source/gridnav/planner.py : plan_route()`](../source/gridnav/planner.py#L305-L482) & [`micro_dock()`](../source/gridnav/planner.py#L485-L529) | [`astar_c.c : plan_route_c()`](../source/gridnav/astar_c.c#L222), [`string_pull_c()`](../source/gridnav/astar_c.c#L393), [`micro_dock_c()`](../source/gridnav/astar_c.c#L436), [`Clearance`](../source/gridnav/planner.py#L80-L107), [`geodesic()`](../source/gridnav/planner.py#L110-L146), [`agent.py : _replan()`](../source/gridnav/agent.py#L1075-L1167), [`_local_repair()`](../source/gridnav/agent.py#L1047-L1073) | Compiled C99 exact continuous-action A\* (`eps=1.00`) with ESDF wall centering + C99 5 mm tube-free micro-docking enforcing `TURN/2` yaw reachability |
| **6. Check-in Decision** | [`source/gridnav/agent.py : GridNavAgent.act()`](../source/gridnav/agent.py#L1194-L1309) | [`_servo_update()`](../source/gridnav/agent.py#L531-L609), [`_goal_relative_dvo()`](../source/gridnav/agent.py#L435-L486), [`_goal_relative()`](../source/gridnav/agent.py#L488-L529), [`wall_localization.py : estimate_pose()`](../source/wall_localization.py#L147-L224) | Cross-height (`dz=+0.048 m`) Direct SE(2) photometric goal servo + RootSIFT fallback, fused in a 3-DOF diagonal Kalman filter with plan-endpoint hysteresis |

---

## 2. Version Profile Definitions (`source/gridnav/agent.py`)

All four versions live cleanly side by side in [`PROFILES`](../source/gridnav/agent.py#L44-L138):

- **`"neon"` (v1):** [`source/gridnav/agent.py#L70-L75`](../source/gridnav/agent.py#L70-L75) → [`versions/v1_neon/README.md`](../versions/v1_neon/README.md)
- **`"neon_v2"` (v2):** [`source/gridnav/agent.py#L80-L89`](../source/gridnav/agent.py#L80-L89) → [`versions/v2_neon_v2/README.md`](../versions/v2_neon_v2/README.md)
- **`"neon_v3"` (v3):** [`source/gridnav/agent.py#L93-L102`](../source/gridnav/agent.py#L93-L102) → [`versions/v3_neon_v3/README.md`](../versions/v3_neon_v3/README.md)
- **`"neon_v4"` (v4 flagship of scored runs):** [`source/gridnav/agent.py#L107-L119`](../source/gridnav/agent.py#L107-L119) → [`versions/v4_neon_v4/README.md`](../versions/v4_neon_v4/README.md)
- **`"opus_v5"` (v4 + robustness fixes):** [`source/gridnav/agent.py#L136-L138`](../source/gridnav/agent.py#L136-L138) → see [`README.md`](../README.md#2-run-on-a-challenge)

---

## 3. Core `source/gridnav/` Module Reference

### [`observe.py`](../source/gridnav/observe.py) — Monocular Wall-Edge Perception
| Symbol | Lines | Purpose |
|---|---|---|
| `Scan` | [`L30-L34`](../source/gridnav/observe.py#L30-L34) | Dataclass holding per-column `top`, `bottom`, metric `depth`, and `weight` |
| `floor_mask()` | [`L37-L49`](../source/gridnav/observe.py#L37-L49) | Vectorized `float32` two-tone checkerboard floor detector (`tol=9.0`) |
| `sky_mask()` | [`L52-L53`](../source/gridnav/observe.py#L52-L53) | Constant-luminance sky-band mask (`thresh=244`) |
| `extract()` | [`L61-L103`](../source/gridnav/observe.py#L61-L103) | Horizon-sliced (`[:123]`/`[117:]`) 3-px run-filtered wall-edge extraction → 320 metric rays (`0.57 ms`) |

### [`geometry.py`](../source/gridnav/geometry.py) — Maze & Pinhole Geometry
| Symbol | Lines | Purpose |
|---|---|---|
| `cell_stubs()` / `wall_boxes()` | [`L29-L72`](../source/gridnav/geometry.py#L29-L72) | Converts occupancy grid cells into metric axis-aligned wall segments & boxes |
| `raycast_boxes()` | [`L75-L98`](../source/gridnav/geometry.py#L75-L98) | Analytical ray-vs-AABB intersection for 360° synthetic range profiles |
| `depth_from_top()` / `depth_from_bottom()` | [`L109-L114`](../source/gridnav/geometry.py#L109-L114) | Inverse pinhole projection from wall top/bottom row to horizontal metric depth |
| `grid_xy()` / `xy_to_room()` / `room_center()` | [`L117-L127`](../source/gridnav/geometry.py#L117-L127) | Coordinate transforms between metric `(x, y)` and `(row, col)` cells |

### [`track.py`](../source/gridnav/track.py) — Pose Tracking, Lattice Alignment & MapField EKF
| Symbol | Lines | Purpose |
|---|---|---|
| `predict()` / `motion()` | [`L30-L45`](../source/gridnav/track.py#L30-L45) | Discrete kinematics forward model (`STEP=0.03 m`, `TURN=0.06 rad`) |
| `scan_points()` | [`L52-L66`](../source/gridnav/track.py#L52-L66) | Unprojects valid depth rays into 2D camera-frame `(x, y)` points |
| `_orient()` | [`L130-L170`](../source/gridnav/track.py#L130-L170) | Closed-form vectorized 2×2 PCA wall-normal orientation estimator (`0.146 ms`, `40.3×` speedup) |
| `lattice_candidates()` / `lattice_search()` | [`L228-L318`](../source/gridnav/track.py#L228-L318) | Global/local alignment of a scan against the `0.40 m` orthogonal maze lattice |
| `Tracker` / `Tracker.update()` | [`L321-L425`](../source/gridnav/track.py#L321-L425) | Huber-reweighted point-to-line Gauss-Newton SE(2) EKF with innovation gating |
| `FrameOdometry` | [`L428-L453`](../source/gridnav/track.py#L428-L453) | Calibrated multi-tick action-odometry lookup (`odom_c3.json`, `odom_c5.json`) |
| `MapField` | [`L651-L700`](../source/gridnav/track.py#L651-L700) | Precomputed `1 cm` nearest-wall signed-distance and normal lookup table |
| `field_residuals()` | [`L703-L735`](../source/gridnav/track.py#L703-L735) | Fast vectorized residual & Jacobian evaluation against `MapField` |

### [`vo_v2.py`](../source/gridnav/vo_v2.py) — Direct SE(2) Photometric Odometry & Hybrid VO
| Symbol | Lines | Purpose |
|---|---|---|
| `_wall_mask()` / `_pixel_to_metric()` | [`L29-L74`](../source/gridnav/vo_v2.py#L29-L74) | Wall-region masking and metric 3D point lift from monocular scan depth |
| `features()` / `relative_motion()` | [`L96-L122`](../source/gridnav/vo_v2.py#L96-L122), [`L259-L297`](../source/gridnav/vo_v2.py#L259-L297) | *Unused in live/mapping pipeline:* spatial-bucketed ORB/KLT + MSAC rigid SE(2) prototype |
| `direct_se2_vo()` | [`L300-L443`](../source/gridnav/vo_v2.py#L300-L443) | Coarse-to-fine Gauss-Newton direct photometric alignment over planar SE(2) wall depths with optional vertical camera offset `dz` (`0.0` for frame-to-frame VO, `+0.048 m` for live→target servo) |
| `hybrid_dvo_vo()` | [`L446-L465`](../source/gridnav/vo_v2.py#L446-L465) | *Unused in live/mapping pipeline:* benchmarked hybrid ORB+DVO prototype (pipeline calls `direct_se2_vo()` directly) |

### [`pgo.py`](../source/gridnav/pgo.py) — Legacy, unused
`pgo.py : optimize_se2()` (an SE(2) pose-graph optimizer with GNC/DCS weights) is an **unused legacy prototype**. No module imports it (`grep -rn pgo source/ --include=*.py` finds no reference), and no profile, including `neon_v4`, calls it. It is kept only for history and is **not** part of any rubric function. Function 3 is `build_map.build` + `mapping.WallEvidence`.

### [`mapping.py`](../source/gridnav/mapping.py) & [`build_map.py`](../source/gridnav/build_map.py) — Offline Metric Lattice SLAM
| Symbol | Lines | Purpose |
|---|---|---|
| `WallEvidence` (`add_scan`, `to_grid`) | [`mapping.py#L22-L150`](../source/gridnav/mapping.py#L22-L150) | Log-odds wall-piece and stub evidence accumulator converting scans into `occ`/`known`/`llr` grids |
| `crop_maze()` | [`mapping.py#L153-L186`](../source/gridnav/mapping.py#L153-L186) | Trims canvas padding to tight maze bounds while recording origin offsets |
| `capture_interval()` | [`build_map.py#L63-L79`](../source/gridnav/build_map.py#L63-L79) | Auto-detects 1-, 3-, or 5-tick exploration recording stride |
| `track_traj()` | [`build_map.py#L132-L249`](../source/gridnav/build_map.py#L132-L249) | Per-trajectory multi-tick tracking with front-cone scrape gating (`depth[100:220] < 0.13 m`) and `DVO-SE2` VO |
| `clean_prefix_len()` / `first_slip()` | [`build_map.py#L336-L400`](../source/gridnav/build_map.py#L336-L400), [`L553-L562`](../source/gridnav/build_map.py#L553-L562) | Prefix-sum slip detection that trims drifted trajectory tails before map fusion |
| `build()` | [`build_map.py#L428-L537`](../source/gridnav/build_map.py#L428-L537) | Multi-pass offline SLAM pipeline producing `gridnav-map.npz` (`occ`, `known`, `llr`, `poses_traj_*`) (`retrack()` at [`L573-L614`](../source/gridnav/build_map.py#L573-L614) is unused legacy) |
| `infer_size()` / `build_auto()` / `preflight()` | [`L622-L681`](../source/gridnav/build_map.py#L622-L681), [`L702-L719`](../source/gridnav/build_map.py#L702-L719), [`L722-L755`](../source/gridnav/build_map.py#L722-L755) | Canvas-level automatic maze-size inference (`--size auto`, 95% observed outer border check) and input-data preflight validation |
| `complete_map.py : complete()` | [`complete_map.py#L284-L490`](../source/gridnav/complete_map.py#L284-L490) | **Manual-only** VLAD-assisted segment recovery, never called by `run_challenge.py`. It overwrites `gridnav-map.npz` and deletes the mission/quality cache, so do not run it on a live cache. Attempt 1 on `70594c50463a` used it once by hand. |

### [`target.py`](../source/gridnav/target.py) — Goal Localization
| Symbol | Lines | Purpose |
|---|---|---|
| `range_profile()` / `score_profile()` | [`L47-L83`](../source/gridnav/target.py#L47-L83) | Synthesizes 360° metric depth profiles and scores against the 4 target views (`TARGET_TOP_K=13.00`, `TARGET_BOT_K=14.89`) |
| `localize()` | [`L98-L139`](../source/gridnav/target.py#L98-L139) | Coarse-to-fine (`nb=720→2880`) pure-geometric raycast goal localization |
| `localize_visual()` | [`L146-L338`](../source/gridnav/target.py#L146-L338) | **Joint Geometric + Visual** refinement: matches top geometric hypotheses against tracked exploration keyframes within `0.65 m` using RootSIFT (`joint_cost = geo - min(3.0, 0.025 * inliers)`) |

### [`astar_c.c`](../source/gridnav/astar_c.c) & [`planner.py`](../source/gridnav/planner.py) — C99 Planning & Micro-Docking
| Symbol | Lines | Purpose |
|---|---|---|
| `plan_route_c()` | [`astar_c.c#L222`](../source/gridnav/astar_c.c#L222) | C99 exact continuous-action A\* over discrete action bitmasks (`F, F+L, F+R, L, R, B, B+L, B+R`) with ESDF soft wall-centering cost |
| `string_pull_c()` | [`astar_c.c#L393`](../source/gridnav/astar_c.c#L393) | Line-of-sight waypoint smoothing over the ESDF clearance field |
| `micro_dock_c()` | [`astar_c.c#L436`](../source/gridnav/astar_c.c#L436) | C99 `5 mm` tube-free final-approach A\* planner solving sub-cm docking maneuvers in `0.05–2.1 ms` |
| `Clearance` / `geodesic()` | [`planner.py#L80-L146`](../source/gridnav/planner.py#L80-L146) | `1 cm` Euclidean Distance Transform (`distance_transform_edt`) and Dijkstra geodesic heuristic |
| `shortest_route()` | [`planner.py#L247-L302`](../source/gridnav/planner.py#L247-L302) | Corridors-to-waypoints path extraction with C99/Python string pulling |
| `plan_route()` | [`planner.py#L305-L482`](../source/gridnav/planner.py#L305-L482) | Main planning API calling `plan_route_c` (with transparent pure-Python fallback) |
| `micro_dock()` | [`planner.py#L485-L529`](../source/gridnav/planner.py#L485-L529) | Enforces the reachable discrete yaw floor `eff_yaw_tol = max(yaw_tol, 0.5*TURN + 0.0015)` and invokes `micro_dock_c` |

### [`agent.py`](../source/gridnav/agent.py) — Closed-Loop Navigation & Check-in Controller
| Symbol | Lines | Purpose |
|---|---|---|
| `PROFILES` | [`L44-L138`](../source/gridnav/agent.py#L44-L138) | Versioned parameter presets (`v1`, `neon`, `neon_v2`, `neon_v3`, `neon_v4`, `opus_v5`) |
| `prepare()` / `_prepare_mission()` | [`L215-L356`](../source/gridnav/agent.py#L215-L356) | Offline mission preparation: preflight check, auto-size map build/load with sha256 cache keys, target localization, and atomic map publication |
| `GridNavAgent._goal_relative_dvo()` | [`L435-L486`](../source/gridnav/agent.py#L435-L486) | Live→Target Direct SE(2) Photometric alignment (`dz=+0.048 m`) across visible target views |
| `GridNavAgent._goal_relative()` | [`L488-L529`](../source/gridnav/agent.py#L488-L529) | Wall-masked RootSIFT relative-pose fallback (`wall_localization.py`) |
| `GridNavAgent._servo_update()` | [`L531-L609`](../source/gridnav/agent.py#L531-L609) | Fuses live photo goal measurements via 3-DOF diagonal Kalman filter (`use_kalman_servo`) with plan-endpoint hysteresis |
| `GridNavAgent._localize()` | [`L630-L667`](../source/gridnav/agent.py#L630-L667) | Per-tick EKF localization with innovation/jump gating and rejection-streak tracking |
| `GridNavAgent._global_recover()` | [`L669-L749`](../source/gridnav/agent.py#L669-L749) | Dormant 360° kidnapped-robot global relocalization (`0 ms` when healthy; triggers at `rej_streak ≥ 3`) |
| `GridNavAgent._verify_walls()` | [`L751-L812`](../source/gridnav/agent.py#L751-L812) | Online verification of weak/optimistic map walls within `verify_range=1.85 m` |
| `GridNavAgent._micro_dock_plan()` / `_mpc_follow()` | [`L824-L977`](../source/gridnav/agent.py#L824-L977) | *Unused prototypes* (no profile sets `use_micro_dock` or `use_mpc`; `neon_v4`/`opus_v5` call `planner.micro_dock()` directly inside `_replan()`) |
| `GridNavAgent._local_repair()` / `_replan()` | [`L1047-L1167`](../source/gridnav/agent.py#L1047-L1167) | Bounded `+30`-tick plan rejoin with full C99 A\* fallback |
| `GridNavAgent.act()` | [`L1194-L1309`](../source/gridnav/agent.py#L1194-L1309) | Per-tick closed-loop decision loop returning action bitmask or `Action.CHECKIN` |

---

## 4. Runner, Audit, Benchmark & Baseline Scripts

| File | Key Symbol(s) | Purpose |
|---|---|---|
| [`source/gridnav/run_challenge.py`](../source/gridnav/run_challenge.py) | [`main()`](../source/gridnav/run_challenge.py#L130-L245), [`robust_act()`](../source/gridnav/run_challenge.py#L89-L127), [`clib_status()`](../source/gridnav/run_challenge.py#L69-L77) | Official evaluation-server runner (`--prepare-only`, `--online-approved`, `--size auto|N`, `--profile`), C99 library gate, exception-safe live loop, trace & record saving |
| [`source/gridnav/quality.py`](../source/gridnav/quality.py) | [`assess()`](../source/gridnav/quality.py#L167-L229), [`blocking_walls()`](../source/gridnav/quality.py#L117-L134) | Offline map quality audit (contradictions, goal margin, weak blocking walls) |
| [`source/gridnav/benchmark_approaches.py`](../source/gridnav/benchmark_approaches.py) | [`AutoVLADBaselineAgent`](../source/gridnav/benchmark_approaches.py#L48-L110), [`run_benchmark()`](../source/gridnav/benchmark_approaches.py#L166-L287) | Head-to-head 3-paradigm comparison (VLAD vs. VisualMap vs. `gridnav`) |
| [`source/gridnav/benchmark_neon.py`](../source/gridnav/benchmark_neon.py) | [`PerturbedAgent`](../source/gridnav/benchmark_neon.py#L49-L65), [`run_episode()`](../source/gridnav/benchmark_neon.py#L75-L151) | 48-episode Paired CRN perturbation gauntlet (`T0–T2`) |
| [`source/gridnav/rgb_gauntlet.py`](../source/gridnav/rgb_gauntlet.py) | [`run_rgb_episode()`](../source/gridnav/rgb_gauntlet.py#L49-L120) | Closed-loop RGB tracking, depth target loc, planning & docking on unseen mazes (`21×21` to `51×51`) with known ground-truth occupancy (not full SLAM) |
| [`source/vlad.py`](../source/vlad.py) & [`source/baseline_agent.py`](../source/baseline_agent.py) | [`VLADExtractor`](../source/vlad.py#L54-L123), [`BaselineAgent`](../source/baseline_agent.py#L39-L160) | Approach 1: Course RootSIFT + VLAD topological baseline |
| [`source/visual_map.py`](../source/visual_map.py) & [`source/autonomous_agent.py`](../source/autonomous_agent.py) | [`VisualMap`](../source/visual_map.py#L40-L600), [`PerceptionAgent`](../source/autonomous_agent.py#L116-L539) | Approach 2: Sparse topological keyframe graph + RootSIFT servo |
| [`source/wall_localization.py`](../source/wall_localization.py) | [`extract_features()`](../source/wall_localization.py#L67-L129), [`estimate_pose()`](../source/wall_localization.py#L147-L224) | Wall-masked RootSIFT relative SE(2) estimator shared across approaches |


---

## 5. `neon_v6` check-in pipeline (`source/gridnav/agent.py`, 2026-12-09)

| Piece | Function | What it does |
|---|---|---|
| Profile | [`PROFILES["neon_v6"]`](../source/gridnav/agent.py#L191) | all `neon_v6` settings; `neon_v5.5` at [L205](../source/gridnav/agent.py#L205) |
| Photo estimate | [`_goal_relative`](../source/gridnav/agent.py#L595) | DVO once locked, else RootSIFT |
| Agreement / restart | [`_consensus`](../source/gridnav/agent.py#L610) | DVO vs RootSIFT; on conflict DVO restarted from RootSIFT, lower RMSE kept |
| DVO-SE2 | [`_goal_relative_dvo`](../source/gridnav/agent.py#L540) | `seed_rel` restarts the alignment from another estimate |
| RootSIFT | [`_goal_relative_sift`](../source/gridnav/agent.py#L641) | four goal views, mutual ratio test, RANSAC rigid fit |
| Goal filter | [`_servo_update`](../source/gridnav/agent.py#L677) | 3-DOF Kalman goal estimate from the photo measurements |
| Tolerances | [`_relaxed`](../source/gridnav/agent.py#L766), [`_servo_pos_tol`](../source/gridnav/agent.py#L775) | stepped tolerance, tick-budget relax |
| Fine docking | [`_fine_dock`](../source/gridnav/agent.py#L1634), [`_fine_macro_ok`](../source/gridnav/agent.py#L1625), [`_fine_leave`](../source/gridnav/agent.py#L1783) | calibration tour, nudges, re-rolls, corrective steps, check-in |
| Check-in decision | [`act`](../source/gridnav/agent.py#L1790) | agreement gate, fine-docking hold, final `CHECKIN` |
| Video | [`make_run_video.py`](../source/gridnav/make_run_video.py) | frames saved during a run; `run-video.mp4` and stills afterwards |
| Local ground truth | [`run_local_rehearsal.py`](../source/gridnav/run_local_rehearsal.py) | builds a maze from scratch, drives it, logs `truth.json` |
