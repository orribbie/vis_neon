# `vis_neon`: Monocular Visual Navigation (`neon_v6`)

**Robot Perception Course Project, Final Report: `neer`** · Neer Patel (`np3312`)  
Full report (15 slides, vector figures): **[`docs/FINAL_REPORT_neon_v6.pdf`](docs/FINAL_REPORT_neon_v6.pdf)**

| Declaration | Answer |
|---|---|
| Challenge ID | `8869523a7415` (Final challenge, `41×41`) |
| Selected run ID | **`30f7986ee19c*`** (`neon_v6`, the best of our six versions v1–v6): `10.0/10`, SPL `1.000`, `3.18 mm`, `1.34°`, `698` steps |
| Autonomous or human in the loop | Fully autonomous |
| AI tools used | Antigravity and Claude |

| Final Score | SPL | Arrival Error | Steps (Plan / Reference) | Think Time | Learned Weights |
|---:|---:|---:|---:|---:|---:|
| **`10.0 / 10`** | **`1.000`** | **`3.18 mm`** (`1.34°`) | **`698`** (`567` / `944`) | **`9.15 s`** total (`13.1 ms` mean per tick) | **None** |

[Pipeline](#pipeline) · [Method](#method-the-six-functions) · [Figures](#method-in-figures) · [Approaches](#approaches-tried-and-our-own-idea) · [Six Versions](#six-versions-neon_v1--neon_v6) · [Results](#results) · [Failure Analysis](#failure-analysis) · [Code Map](#code-map) · [Disclosure](#disclosure) · [References](#references) · [Reproduce](#reproduce) · [Archived Versions](#archived-versions)

---

## Pipeline

![neon_v6 end-to-end pipeline: offline once per challenge, online every tick](docs/assets/report/fig_s5_flow_emerald.png)

- **Offline, once per challenge (no live session):** turns `27,760` unposed exploration frames into wallpaper-invariant 320-ray wall-edge depth scans (`23,984` kept, `86.4%`), builds a `0.40 m` lattice SLAM occupancy map (`98.51%` known, `3.00%` contradictory evidence), locks the goal with a 360° raycast match plus RootSIFT (`10.33×` margin, `114` inliers), and plans an exact C99 A\* route (`567` ticks vs. the `944`-tick reference).
- **Online, every tick:** extracts the wall-edge scan (`0.57 ms`), tracks the SE(2) pose with vectorized `2×2` PCA wall normals (`0.15 ms`) and a Huber EKF (`0` rejected updates in `698` ticks), and follows or repairs the route with a `5 mm` C99 `micro_dock` down to the `40 cm` approach ring.
- **New in `neon_v6` (from v4):** inside `10 cm`, DVO-SE2 must agree with an independent RootSIFT estimate (`≤ 10 mm`, `0.035 rad`); on disagreement DVO restarts from RootSIFT and the lower-RMSE estimate is kept (`45` agreed, `12` restarts, `1` kept, `49` with no RootSIFT match). Inside `12 mm`, exact turns drive millimetre lateral nudges `(turn k, F, −k, B) ≈ 1.8k mm`, with a 360° four-photo calibration spin when `room ≥ 220` ticks, before `CHECKIN`.

| Zero Learned Weights | Auto-Size Map Gate | `13.1 ms` Mean Tick | Modular Profiles (v1–v6) |
|---|---|---|---|
| Geometry, EKF, C99 A\*, DVO and RootSIFT. CPU only, no training. | Infers `21×21` to `51×51` grids automatically; online fork checks at `1.85 m`. | `9.15 s` total over `698` ticks (p95 `52 ms`); perception + EKF `1.60 ms` per tick. | One `source/gridnav/` stack; every version is a named entry in `PROFILES`. |

---

## Problem

Navigate a robot from spawn to an unseen goal pose in a 2D maze using monocular RGB images, unposed exploration trajectories, four orthogonal target photos, and discrete actions without ground truth state. Success requires calling `CHECKIN` within `0.2 m` and `20°` (full credit: `0.1 m`, `10°`, SPL `≥ 0.95`).

---

## Method: the Six Functions

| Function | Technique | Input → Output | Key Parameters | Why This Choice | Code |
|---|---|---|---|---|---|
| **1. Perception** | Horizon-sliced `float32` wall-edge scan (sky + floor filter) | `320×240` BGR → 320 metric depths and weights | `WALL_ABOVE = 0.091 m`, `CAM_ABOVE_FLOOR = 0.211 m`, `FX = 92.0`, `sky ≥ 244` | Wallpaper-invariant 2D LiDAR; `0.57 ms`/frame (`8.2×` vs. v1–v3) | [`observe.py : extract`](source/gridnav/observe.py#L61) |
| **2. Localization** | Vectorized `2×2` PCA normals + Huber EKF + 360° recovery | Action, scan, `MapField` → SE(2) pose and covariance | `k = 4` PCA, `gate = 0.06 m`, Huber `z < 2.0`, reject `rms > 3.0` | `0.15 ms` PCA (`40.3×` vs. v1–v3); `0` EKF rejections in `698` ticks | [`track.py : Tracker.update`](source/gridnav/track.py#L361), [`agent.py : _localize`](source/gridnav/agent.py#L788) |
| **3. Environment representation** | Offline `0.40 m` lattice SLAM (`WallEvidence`) + `_verify_walls` | `traj_0..2` (`27,760` RGB, `c = 1`) → `41×41` occupancy and EDT | `CELL = 0.20 m`, `size = auto`, `passes = 2`, `clean = True`, `verify = 1.85 m` | `23,984` kept (`86.4%`) → `98.51%` known; `3.00%` contradictions | [`build_map.py : build`](source/gridnav/build_map.py#L428), [`mapping.py : WallEvidence`](source/gridnav/mapping.py#L22) |
| **4. Goal localization** | Offline 360° raycast match + Vis-Geo RootSIFT lock | 4-view `target.jpg` + map → goal SE(2) | `TARGET_TOP_K = 13.00`, `TARGET_BOT_K = 14.89`, `inl ≥ 14`, `d ≤ 0.65 m` | Locks `[35, 34]` at `10.33×` margin, `114` inliers (`0.39 cm` shift) | [`target.py : localize_visual`](source/gridnav/target.py#L146), [`localize`](source/gridnav/target.py#L98) |
| **5. Planning and control** | C99 exact ESDF A\* + `5 mm` `micro_dock` + mm nudges | Pose, goal, EDT → discrete action bitmask | `clr = 0.10`, `clr_pref = 0.135`, `eps = 1.00`, `fine_enter = 12 mm` | `567`-tick plan / `698` live vs. `944` reference (SPL `1.000`); `≈ 1.8k mm` step | [`planner.py : plan_route`](source/gridnav/planner.py#L305), [`astar_c.c : micro_dock_c`](source/gridnav/astar_c.c#L436) |
| **6. Check-in decision** | DVO-SE2 / RootSIFT `_consensus` restart + KF + fine dock | Live BGR, scan, 4 targets → `Action.CHECKIN` | `cons_xy = 10 mm`, `yaw = 0.035 rad`, `reseed_dvo = True`, `tol = 1–4 mm` | `12` restarts beat corridor drift → `3.18 mm` / `1.34°` (`10/10`, SPL `1.000`) | [`agent.py : act`](source/gridnav/agent.py#L1790), [`_consensus`](source/gridnav/agent.py#L610), [`_fine_dock`](source/gridnav/agent.py#L1634) |

---

## Method in Figures

<table>
  <tr>
    <td width="42%"><img src="docs/assets/report/fig_s4a_open_map.png" alt="Final 41x41 map with plan and tracked path" /><br/><sub><b>Fig. 1.</b> <code>41×41</code> map of <code>8869523a7415</code> built offline from the exploration video (<code>98.51%</code> of cells observed; <code>3.00%</code> contradictory wall evidence). Walls are drawn as segments; unseen and doubtful slots are left open. Grey dashed: <code>567</code>-tick plan; emerald: <code>neon_v6</code>'s <code>698</code>-tick tracked path.</sub></td>
    <td width="58%"><img src="docs/assets/report/fig_s4b_approach_views.png" alt="Last 147 ticks near the goal and the check-in camera view" /><br/><sub><b>Fig. 2.</b> Selected run <code>30f7986ee19c*</code> (<code>neon_v6</code>): the last <code>147</code> ticks around the goal (photo servo from <code>t = 551</code>, fine docking from <code>t = 641</code>, <code>12</code> DVO restarts) and the check-in camera view next to the front goal photo: <code>0.6 mm</code> photo estimate, <code>3.18 mm</code> measured by the server. Light red ring: <code>40 cm</code>, where the photo servo starts; light green ring: <code>10 cm</code>.</sub></td>
  </tr>
</table>

### Perception and Localization

![Functions 1 and 2: wall-edge depth, PCA normals and vectorized speedup](docs/assets/report/fig_s6_perception_ekf.png)

| Horizon Wall-Edge Scan | Huber EKF on `MapField` | Dormant 360° Recovery |
|---|---|---|
| `float32` sky/floor runs extract 320 metric depths: wallpaper-invariant, `0.57 ms` (`8.2×` vs. v1–v3). | `k = 4` PCA normals (`0.15 ms`, `40.3×`) + Huber EKF (`0.06 m` gate) → `0 / 698` rejected live. | Runs `_global_recover()` only after `≥ 3` EKF rejects, so it costs `0.0 ms` when tracking is healthy. |

<sub>References: Kalman (1960); Huber (1964); Thrun, Burgard & Fox (2005), *Probabilistic Robotics*.</sub>

### Consensus Servo and Fine Docking

![Function 6: dual-estimator consensus gate and discrete fine docking](docs/assets/report/fig_s7_consensus_finedock.png)

| DVO / RootSIFT Consensus | Discrete Millimetre Macros | Guarded 4-Photo Bias Spin |
|---|---|---|
| At `d ≤ 0.10 m`, restarts DVO from RootSIFT if `Δxy > 10 mm` or `Δyaw > 2°`; keeps the lower RMSE. | Inside `12 mm`, `(turn k, F, −k, B)` nudges move `≈ 1.8k mm` laterally; stepped gate `1.0 → 4.0 mm`. | If `room ≥ 220` ticks, a 360° four-photo spin removes the photo-0 bias (`1.63 → 0.76 mm` median, `n = 23`). |

<sub>References: Lucas & Kanade (1981); Engel, Sturm & Cremers (2013); Lowe (2004); Arandjelović & Zisserman (2012); Fischler & Bolles (1981); Umeyama (1991).</sub>

---

## Approaches Tried and Our Own Idea

All local results are on the same unseen noisy `31×31` maze (`seed = 202`, 3 trajectories, `ref = 886` ticks, no ground truth; `neon_v6` result in [`seed202_neon_v6.json`](docs/figures/figure_data/seed202_neon_v6.json)).

| Approach | Idea | Result (Score, Steps) | Why Kept or Dropped |
|---|---|---|---|
| **1. VLAD Baseline** ([`vlad.py`](source/vlad.py)) | RootSIFT + k-means (`k = 128`) VLAD graph + Dijkstra; no metric map | Local (s202): `0.0/10`, `1500t`, `6.06 m` off (`28.4 s`). `51×51` goal: `223.1 s`, `9.3 cm` | Dropped: wallpaper aliasing (`sim 0.23`), open-loop drift, no yaw estimate |
| **2. VisualMap Topological** ([`visual_map.py`](source/visual_map.py)) | Pose-less keyframe graph (RootSIFT) + local `motion_toward` | Local (s202): `0.0/10`, `1500t`, `6.08 m` off, `141 ms/t` (`126.2 s` build) | Dropped: disconnected matches on multi-tick jumps; slow tracking |
| **3. Lattice SLAM + Python A\*** (`neon_v1`) | Wall-edge depth scan + `0.4 m` lattice SLAM + raycast goal + RootSIFT servo | Local (s202): `10/10`, `605t`, `16.7 mm`. Practice: `4/5` at `10/10`, median `10.2 mm` | Superseded: Python A\* ticks up to `2.3 s`; docking `3–15 mm` |
| **4. + C99 A\* + DVO servo** (`neon_v4`) | C99 exact A\*, `5 mm` micro-dock, DVO-SE2 servo + Kalman goal filter | Local (s202): `10/10`, `545t`, `10.6 mm`. Practice: `9/9` at `10/10`, median `8.5 mm`; final #1: `40.9 mm` | Superseded: DVO alone misjudged the corridor goal on final #1 |
| **5. Lattice SLAM + C99 A\* + Fine Dock** (`neon_v6`) | Wall-edge LiDAR + `0.4 m` SLAM + Vis-Geo lock + DVO/SIFT consensus + mm nudge | **Local (s202): `10/10`, `642t`, `2.7 mm`. Final live: `10/10`, `698t`, `3.18 mm` (`9.15 s`)** | **Kept:** `14×` less think per tick than VisualMap on the same maze (`10.1` vs. `141 ms`); `3/3` final runs at `10.0/10` (`3.18 mm` best) |

> **Our own idea:** converting monocular wall edges into synthetic LiDAR anchored to the maze lattice, paired with RMSE-arbitrated DVO/RootSIFT consensus and discrete lateral-nudge docking. Versus retrieval and topological baselines (`0/10`), all three final runs (v4, v5, v6) scored `10/10`, and `neon_v6` cut the error from `40.9` to `3.18 mm`.

![Distinct paradigms on seed 202, 5-tick offline VO and live 51x51 evolution v1 to neon_v6](docs/assets/report/fig_s9_benchmarks_v6.png)

| 48-Episode Paired CRN (v4) | Unseen RGB Gauntlet (v4) | Per-Tick Vectorization (v4–v6) | `neon_v6` Across All 5 Mazes |
|---|---|---|---|
| `100%` (48/48) vs. `97.9%` v3; `−40.7` mean ticks; `0` collisions | `4/4` at `10.0/10`, `0.55 cm` median; `1.95 s` think; `41×41` `−106` ticks | `11.38 → 1.60 ms/tick` (`7.1×`); `observe.extract` `8.2×`, PCA `40.3×` | Final: `10/10`, `3.18 mm`, `698` steps. Practice: `0.44–4.32 mm` (all `10/10`) |

---

## Six Versions, `neon_v1` → `neon_v6`

![Six versions on the practice mazes: median 8.5 mm with v4, 0.87 mm with v6](docs/assets/report/fig_evolution_v1_v6.png)

| v1–v3: Map, Route, Servo | v4: Fast and Robust (Final #1) | v5 → v5.5: A Better Check-In | v6: Best So Far (Final #3) |
|---|---|---|---|
| `13` of `14` practice runs at `10/10`. Lattice SLAM, C99 A\*, DVO servo; medians `5.6–10.2 mm`. | `9/9` practice at `10/10`, median `8.5 mm`. `5 mm` dock, Kalman goal filter; final #1: `40.9 mm`. | v5.5: `3/3` at `10/10`, median `0.89 mm`. v5 servo, final #2: `3.59 mm`; v5.5 adds the agreement gate + fine docking. | `5/5` practice at `10/10`, median `0.87 mm`. Adds the four-photo calibration; final #3: `3.18 mm`. |

### Version Progression on the Final Challenge

| Version | Key Change | Final `41×41` Outcome |
|---|---|---|
| `neon_v4` (Attempt #1) | Vectorized LiDAR/PCA EKF, C99 A\* + `5 mm` dock, DVO-SE2 servo (`16t` tight) | `ebd92e8dfadf`: `40.92 mm`, `1.20°`, `580t`, `2.98 s` |
| `neon_v5` (Attempt #2) | Subpixel observations, DVO v5 gates, PnP check, `3 mm` dock (tag [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip)) | `de7781b5b449`: `3.59 mm`, `0.40°`, `807t`, `60.13 s` |
| **`neon_v6*` (Attempt #3)** | v4 map/planner + DVO/SIFT `_consensus`, `reseed_dvo`, mm nudges, 4-photo spin | **`30f7986ee19c*`: `3.18 mm`, `1.34°`, `698t`, `9.15 s`** |

![Paired local ablation: 27 unseen 41x41 runs](docs/assets/report/fig_s10_local_ablation.png)

**Local ablation CDF:** 27 paired unseen `41×41` runs (9 mazes × 3 noise seeds, [`local_ab.json`](docs/figures/figure_data/local_ab.json)); the median drops `7.83 → 1.37 mm` (`5.7×`; `33.3% < 1 mm`, p90 `5.01 mm`; calibrated `1.06` vs. uncalibrated `2.21 mm`).

**Dropped local ideas:**
- Fixed `5 mm` gate (no stages): worse tail when a macro stalled.
- `8/12 mm` gate (`2.64 mm`) and unbudgeted calibration (`2.35 mm`).
- Greedy moves (`2.15 mm`) and a `97%` exit (`2–4 cm` off on a short reference).

---

## Results

### Final Challenge `8869523a7415`: Every Server Run (Selected Run Marked \*)

| Run ID | Version | Score /10 | Steps | Distance (m) | Heading (°) | SPL | Think Total | Code |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `ebd92e8dfadf` | `neon_v4` | `10.0` | `580` | `0.0409` | `1.20` | `1.000` | `2.98 s` | [`archived_versions/v4_neon_v4`](archived_versions/v4_neon_v4/README.md) |
| `de7781b5b449` | `neon_v5` | `10.0` | `807` | `0.0036` | `0.40` | `1.000` | `60.13 s` | tag [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip) |
| **`30f7986ee19c*`** | **`neon_v6`** | **`10.0`** | **`698`** | **`0.0032`** | **`1.34`** | **`1.000`** | **`9.15 s`** | `main` |

<sub>Raw server <code>distance_m</code> for <code>30f7986ee19c*</code> is <code>0.0031845 m</code> (<code>3.18 mm</code>). The run ledger logs its profile under the development name <code>opus_v8</code>, which is defined as <code>PROFILES["opus_v8"] = PROFILES["neon_v6"]</code>.</sub>

### Failure Analysis

1. **#1 `neon_v4` (`40.92 mm`) → #3 `neon_v6*` (`3.18 mm`, `12.85×` cut)**
   - **Cause:** unverified tracked-seed DVO slid down the low-gradient corridor; `tight_ticks = 16` expired (`8.5 → 18 mm`).
   - **Evidence:** tick `580`: DVO `1.47 cm` vs. RootSIFT `4.16 cm` vs. restarted DVO `3.96 cm` vs. server `4.09 cm`.
   - **Fix:** #2 `neon_v5` (subpixel / DVO-v5 / PnP, `neon_v5-wip`) → `3.59 mm`. #3 `neon_v6*` added `_consensus` + `reseed_dvo` (`12` restarts, largest disagreement `4.50 cm`) + fine-dock macros → `3.18 mm` / `1.34°`, `698t`, `9.15 s`.
2. **#3 `neon_v6*` residual `2.6 mm` (`0.63 mm` photo vs. `3.18 mm` server)**
   - **Cause and fix:** `room = 0.90 × 944 − 641 = 208.6 < 220` skipped the 105-tick four-photo calibration spin; lower `fine_calib_need` to `180`.

![Estimator proof, agreement gate and log convergence](docs/assets/report/fig_s12_estimators_v2.png)

| (a) DVO vs. RootSIFT Truth (`n = 12`) | (b) Agreement Gate (`30f7986ee19c*`) | (c) Log Convergence (`399 → 0.6 mm`) |
|---|---|---|
| DVO median `0.8`, max `60.2 mm` vs. RootSIFT `2.65` / `4.0 mm`. `neon_v6` cuts #1's error `26.2 → 1.3 mm`. | `107` ticks within `0.10 m`: `45` agreed, `12` restarted from RootSIFT, `1` kept the original DVO, `49` had no RootSIFT match. Largest disagreement `4.50 cm` (`t = 669`). | Fine docking from `t = 641` (`12 mm`): `3` nudges, then check-in on a `0.6 mm` photo estimate; server `3.18 mm`. The `2.6 mm` gap is the skipped calibration. |

### `neon_v6` on All Five Mazes

![Live server arrival distance: final challenge and practice mazes](docs/assets/report/fig_s13_crossgrid_server.png)

| Maze / Challenge (`neon_v6`) | Session ID | Score / SPL | Steps (Approach) | Distance / Heading | Think (Mean / Peak) | Min Clearance / Status |
|---|---|---:|---:|---:|---:|---|
| `21×21` `d86a8f47` (Small) | `3628a7743434` | `10.0 / 1.000` | `359` (`47`) | `4.32 mm` / `0.88°` | `2.50 s` (`6.9` / `122 ms`) | `9.0 cm`, uncalibrated |
| `31×31` `7334034f` (Midterm) | `a5a1f52bde6f` | `10.0 / 1.000` | `690` (`96`) | `1.69 mm` / `0.64°` | `4.83 s` (`7.0` / `109 ms`) | `7.0 cm`, uncalibrated |
| `41×41` `fa948e96` (Large) | `05463103e6a2` | `10.0 / 1.000` | `730` (`324`) | `0.72 mm` / `0.14°` | `16.22 s` (`22.2` / `147 ms`) | `7.0 cm`, calibrated |
| `51×51` `70594c50` (XL) | `ef0277cd93b1` | `10.0 / 1.000` | `723` (`259`) | `0.44 mm` / `1.33°` | `12.93 s` (`17.9` / `154 ms`) | `7.1 cm`, calibrated |
| **Final `41×41` `8869523a` (\* best run)** | **`30f7986ee19c*`** | **`10.0 / 1.000`** | **`698` (`147`)** | **`3.18 mm` / `1.34°`** | **`9.15 s` (`13.1` / `166 ms`)** | **`7.0 cm`, uncalibrated** |

<sub>Latest <code>neon_v6</code> run per maze (<code>5/5</code> at <code>10/10</code>, SPL <code>1.000</code>, <code>0</code> rejected localizations; uncalibrated = <code>room &lt; 220</code> ticks). All 39 server runs are in <a href="docs/RESULTS.md"><code>docs/RESULTS.md</code></a> and <a href="results/live_runs_summary.json"><code>results/live_runs_summary.json</code></a>, checked against the raw <code>result.json</code> files by <a href="results/verify_ledger.py"><code>results/verify_ledger.py</code></a>.</sub>

---

## Code Map

| Function | File : Function |
|---|---|
| Perception | `source/gridnav/observe.py : extract` (`sky_mask`, `floor_mask`) |
| Localization | `source/gridnav/track.py : Tracker.update` (`_orient`, `MapField`); `source/gridnav/agent.py : GridNavAgent._localize`, `_global_recover` |
| Environment representation | `source/gridnav/build_map.py : build`, `build_auto` (`capture_interval`); `source/gridnav/mapping.py : WallEvidence.add_scan`, `to_grid`, `crop_maze`; `source/gridnav/agent.py : GridNavAgent._verify_walls` |
| Goal localization | `source/gridnav/target.py : localize`, `localize_visual`, `target_scans`, `range_profile`; dormant tour: `source/gridnav/agent.py : GridNavAgent._tour_tick` |
| Planning and control | `source/gridnav/planner.py : plan_route`, `micro_dock`; `source/gridnav/astar_c.c : plan_route_c`, `micro_dock_c`; `source/gridnav/agent.py : GridNavAgent._replan`, `_follow`, `_fine_dock` |
| Check-in decision | `source/gridnav/agent.py : GridNavAgent.act`, `_goal_relative`, `_consensus`, `_fine_dock`, `_servo_update`; `source/gridnav/vo_v2.py : direct_se2_vo`; `source/wall_localization.py : estimate_pose` |

Line-by-line notes: [`docs/CODE_MAP.md`](docs/CODE_MAP.md).

---

## Disclosure

| Question | Answer |
|---|---|
| Steps done by a person (goal, route, driving, check-in) | None: fully autonomous (the runs were launched manually) |
| A person must be present during the run | No (a person watched the run live in the browser, not in the loop) |
| Weights or data outside the submitted zip | None: no neural weights. Multi-tick odom tables `source/gridnav/odom_c3.json` and `odom_c5.json` (unused at `c = 1`) are inside the zip. |
| Files not submitted | Excluded: `data/`, `cache/`, `.env`, `libastar_c.so` (rebuilt via `make`). Unused (not called in `30f7986ee19c*`): `complete_map.py`, `pgo.py`, `source/rl/*`, `source/my_agent.py`. |

---

## References

| Paper, Tool or Library | Used in Function (1 to 6) |
|---|---|
| Lowe (2004), SIFT; Arandjelović & Zisserman (2012), RootSIFT; Fischler & Bolles (1981), RANSAC; Umeyama (1991), least-squares rigid fit; OpenCV (`cv2`) | Functions 3, 4, 6 |
| Kalman (1960), linear filtering (EKF, goal filter); Thrun, Burgard & Fox (2005), *Probabilistic Robotics* (EKF localization, log-odds occupancy grid); Huber (1964), robust loss; NumPy | Kalman: 2, 6 · Thrun et al.: 2, 3 · Huber: 2, 6 · NumPy: 1–6 |
| Lucas & Kanade (1981), iterative image alignment; Engel, Sturm & Cremers (2013), semi-dense direct visual odometry (our planar SE(2) DVO) | Functions 3 (`c > 1`), 6 |
| Hart, Nilsson & Raphael (1968), A\* search; Dijkstra (1959), shortest paths; SciPy (distance transform, `csgraph`) | Function 5 |

---

## Reproduce

Requires `gcc` and the `rob-perc` conda environment (Python 3.12, `numpy`, `scipy`, `opencv`, course `vis_nav_sdk` / `vis_nav_sim`). Put the exploration data under `data/<CHALLENGE_ID>/`.

```bash
make    # builds source/gridnav/libastar_c.so (C99 exact A* and micro_dock)
```

```bash
python source/gridnav/run_challenge.py --challenge 8869523a7415 --profile neon_v6 --prepare-only
```

```bash
python source/gridnav/run_challenge.py --challenge 8869523a7415 --profile neon_v6 --online-approved
```

`--prepare-only` runs the offline steps (map, goal lock, plan) without a live session; `--online-approved` starts a scored server attempt. Defaults: `--size auto`, `--passes 2`, `clean = True`.

```text
vis_neon/
├── README.md            # this report
├── Makefile             # builds source/gridnav/libastar_c.so
├── source/              # gridnav package (PROFILES["neon_v6"]), baselines and prototypes
├── results/             # 39-run server ledger (live_runs_summary.json) and verify_ledger.py
├── docs/                # FINAL_REPORT_neon_v6.pdf, CODE_MAP.md, RESULTS.md, VERSIONS.md, figures/
└── archived_versions/   # v1–v5.5 write-ups and earlier report drafts
```

---

## Archived Versions

`main` is the only branch and holds `neon_v6`. Earlier versions are documented in [`archived_versions/`](archived_versions/README.md) (full matrix in [`docs/VERSIONS.md`](docs/VERSIONS.md)); each is a named profile in [`agent.py`](source/gridnav/agent.py#L44). The final attempt #2 code (`neon_v5`) is kept as the tag [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip).

| Folder | Summary | Server Result |
|---|---|---|
| [`v1_neon`](archived_versions/v1_neon/README.md) | Wall-edge depth scan, `0.40 m` lattice SLAM, weighted A\*, RootSIFT servo | `4/5` at `10/10` (median `10.20 mm`) |
| [`v2_neon_v2`](archived_versions/v2_neon_v2/README.md) | Soft ESDF wall centering, cross-track steering, error-weighted servo | `6/6` at `10/10` (`0.36–1.42 cm`) |
| [`v3_neon_v3`](archived_versions/v3_neon_v3/README.md) | C99 exact ESDF A\* (`35×`) + cross-height DVO-SE2 servo | `4/4` at `10/10` (`51×51`: `0.51 cm`) |
| [`v4_neon_v4`](archived_versions/v4_neon_v4/README.md) | Vectorized `1.60 ms` stack, C99 `5 mm` `micro_dock_c`, Kalman servo, Vis-Geo lock | `9/9` practice (median `8.51 mm`); final #1 `40.92 mm` |
| [`v5_neon_v5`](archived_versions/v5_neon_v5/README.md) | Subpixel edges, `direct_se2_vo_v5`, zero-seed `pnp_se2_target` (tag [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip)) | `41×41` dev `4.41 mm`; final #2 `3.59 mm` |
| [`v5_5_dev_ablation`](archived_versions/v5_5_dev_ablation/README.md) | `neon_v5.5` (uncalibrated fine dock) and dropped local ideas | `neon_v5.5`: `3/3` (`0.81 / 0.89 / 1.02 mm`) |
