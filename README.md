<div align="center">

# vis_neon

**Monocular visual navigation in a 2D maze: camera frames in, a millimetre-accurate check-in out, no learned weights.**

Robot Perception Course Project · Final Report: `neer` · Neer Patel (`np3312`)

| Final Score | SPL | Distance to Goal | Steps | Think Time |
|:---:|:---:|:---:|:---:|:---:|
| **10.0 / 10** | **1.000** | **3.18 mm** · 1.34° | **698** (reference 944) | **9.15 s** |

[**Report (PDF)**](docs/FINAL_REPORT_neon_v6.pdf) · [**Demo video (YouTube)**](https://youtu.be/oJGltCdUzms) · [Versions](#versions) · [Pipeline](#pipeline) · [Method](#method) · [Approaches](#approaches) · [Results](#results) · [Reproduce](#reproduce)

</div>

---

## Versions

This repository holds six versions of one navigation stack, `neon_v1` → `neon_v6`. **`main` runs the newest and best, `neon_v6`.** Every earlier version is still in the code as a named profile (`--profile <name>`); only `neon_v5` lives apart, on the tag [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip).

| Version | What It Adds | Practice Mazes | Final Challenge | Links |
|---|---|---|---|---|
| **v1** · `neon` | Wall-edge depth scan from each frame, 0.40 m lattice SLAM map, raycast goal, Python weighted A\*, RootSIFT photo servo | 4/5 at 10/10, median 10.2 mm | | [Write-up](archived_versions/v1_neon/README.md) · [Code](source/gridnav/agent.py#L70) |
| **v2** · `neon_v2` | Routes kept off the walls (ESDF centring), cross-track steering, capped A\*, error-weighted servo | 6/6, median 8.2 mm | | [Write-up](archived_versions/v2_neon_v2/README.md) · [Code](source/gridnav/agent.py#L80) |
| **v3** · `neon_v3` | C99 exact A\* (35× faster), walls checked 1.85 m ahead, DVO-SE2 photometric servo | 4/4, median 5.6 mm | | [Write-up](archived_versions/v3_neon_v3/README.md) · [Code](source/gridnav/agent.py#L93) |
| **v4** · `neon_v4` | 1.6 ms perception + EKF, 5 mm C99 micro-dock, Kalman goal filter, RootSIFT goal refinement, 360° recovery | 9/9, median 8.5 mm | Attempt 1: 40.92 mm | [Write-up](archived_versions/v4_neon_v4/README.md) · [Code](source/gridnav/agent.py#L107) |
| **v5** · `neon_v5` | Subpixel wall edges, DVO v5, PnP check, 3 mm dock (separate code line) | 1/1, 4.41 mm | Attempt 2: 3.59 mm | [Write-up](archived_versions/v5_neon_v5/README.md) · [Code (tag)](https://github.com/orribbie/vis_neon/tree/neon_v5-wip) |
| **v5.5** · `neon_v5.5` | DVO checked against RootSIFT (restart on disagreement) + millimetre fine docking | 3/3, median 0.89 mm | | [Write-up](archived_versions/v5_5_dev_ablation/README.md) · [Code](source/gridnav/agent.py#L205) |
| 🏆 **v6** · `neon_v6` | v5.5 + a 360° four-photo calibration spin. **The version on `main`.** | **5/5, median 0.87 mm** | **Attempt 3: 3.18 mm** (selected) | [This page](#pipeline) · [Code](source/gridnav/agent.py#L191) |

<sub>Every practice and final run scored by the course server; "at 10/10" is the full score. v1's one miss was a <code>51×51</code> run whose goal landed one lattice period (<code>0.4 m</code>) off. All 39 runs: <a href="docs/RESULTS.md"><code>docs/RESULTS.md</code></a> · side-by-side architecture: <a href="docs/VERSIONS.md"><code>docs/VERSIONS.md</code></a>.</sub>

![Six versions on the practice mazes: median 8.5 mm with v4, 0.87 mm with v6](docs/assets/report/fig_evolution_v1_v6.png)

<details>
<summary><b>How v4 became v6:</b> 27 paired local runs with ground truth (median <code>7.83 → 1.37 mm</code>)</summary>

<br/>

![Paired local ablation: 27 unseen 41x41 runs](docs/assets/report/fig_s10_local_ablation.png)

27 paired unseen `41×41` runs (9 mazes × 3 noise seeds, [`local_ab.json`](docs/figures/figure_data/local_ab.json)): the median drops `7.83 → 1.37 mm` (`5.7×`; `33.3% < 1 mm`, p90 `5.01 mm`; calibrated `1.06` vs. uncalibrated `2.21 mm`).

Ideas tried and dropped on the way:
- Fixed `5 mm` gate (no stages): worse tail when a macro stalled.
- `8/12 mm` gate (`2.64 mm`) and unbudgeted calibration (`2.35 mm`).
- Greedy moves (`2.15 mm`) and a `97%` exit (`2–4 cm` off on a short reference).

</details>

---

## Video

### ▶ [Watch the demo on YouTube](https://youtu.be/oJGltCdUzms)

<a href="https://youtu.be/oJGltCdUzms"><img src="docs/assets/video/neon_v6_final_run_preview.gif" alt="Replay of the best final run, 30f7986ee19c (neon_v6): camera view, map, distance to goal and actions, ending at a 3.18 mm check-in" width="100%" /></a>

The preview above is the best final run, `30f7986ee19c*` (`neon_v6`), replayed from its saved log: each frame is the robot's own camera view at that tick, next to the map, the distance to the goal and the action it took. It follows the planned route, steers by the goal photos inside `40 cm` (DVO checked against RootSIFT, `12` restarts), docks in millimetre steps inside `12 mm`, and checks in `3.18 mm` from the goal.

Click the preview to open the full demo on YouTube. The run replay alone is also in this repo: **[MP4, 42 s, 1280×720](docs/assets/video/neon_v6_final_run.mp4)**.

---

## Pipeline

![neon_v6 end-to-end pipeline: offline once per challenge, online every tick](docs/assets/report/fig_s5_flow_emerald.png)

- **Offline, once per challenge (no live session):** turns `27,760` unposed exploration frames into wallpaper-invariant 320-ray wall-edge scans (`23,984` kept), builds a `0.40 m` lattice SLAM map (`98.51%` known), locks the goal with a 360° raycast match plus RootSIFT (`10.33×` margin, `114` inliers), and plans an exact C99 A\* route (`567` ticks vs. the `944`-tick reference).
- **Online, every tick:** extracts the wall-edge scan (`0.57 ms`), tracks the SE(2) pose with `2×2` PCA wall normals (`0.15 ms`) and a Huber EKF (`0` rejected updates in `698` ticks), and follows or repairs the route with a `5 mm` micro-dock down to the `40 cm` approach ring.
- **New in `neon_v6` (from v4):** inside `10 cm`, DVO-SE2 must agree with an independent RootSIFT estimate (`≤ 10 mm`, `0.035 rad`); if not, DVO restarts from RootSIFT and the lower-RMSE answer wins. Inside `12 mm`, exact turns drive millimetre side-steps `(turn k, F, −k, B) ≈ 1.8k mm`, with a four-photo calibration spin when `≥ 220` ticks remain, before `CHECKIN`.

| No Learned Weights | Auto-Sized Map | `13.1 ms` Mean Tick | One Code Base |
|:---:|:---:|:---:|:---:|
| Geometry, EKF, C99 A\*, DVO, RootSIFT. CPU only. | `21×21` to `51×51` inferred automatically; forks checked `1.85 m` ahead. | `9.15 s` over `698` ticks (p95 `52 ms`); perception + EKF `1.60 ms`. | `source/gridnav/`; each version is a profile in `PROFILES`. |

---

## Method

The six functions the course asks for, as `neon_v6` runs them on the final challenge:

| # | Function | How `neon_v6` Does It | On the Final Run | Code |
|:---:|---|---|---|---|
| 1 | **Perception** | Horizon-sliced `float32` wall-edge scan: 320 metric depths per frame, unaffected by wallpaper | `0.57 ms` per frame (`8.2×` vs. v1–v3) | [`observe.py`](source/gridnav/observe.py#L61) |
| 2 | **Localization** | `2×2` PCA wall normals + Huber EKF on the map; 360° recovery only when lost | `0` rejected updates in `698` ticks | [`track.py`](source/gridnav/track.py#L361) · [`agent.py`](source/gridnav/agent.py#L788) |
| 3 | **Environment representation** | Offline `0.40 m` lattice SLAM from the exploration video; walls re-checked online | `98.51%` of cells known, `3.00%` contradictions | [`build_map.py`](source/gridnav/build_map.py#L428) · [`mapping.py`](source/gridnav/mapping.py#L22) |
| 4 | **Goal localization** | 360° raycast match + RootSIFT lock on the four goal photos | Goal `[35, 34]`, `10.33×` margin, `114` inliers | [`target.py`](source/gridnav/target.py#L146) |
| 5 | **Planning and control** | C99 exact ESDF A\*, `5 mm` micro-dock, millimetre nudges | `698` ticks vs. `944` reference (SPL `1.000`) | [`planner.py`](source/gridnav/planner.py#L305) · [`astar_c.c`](source/gridnav/astar_c.c#L436) |
| 6 | **Check-in decision** | DVO-SE2 cross-checked with RootSIFT (restart on disagreement), Kalman goal filter, fine docking | `12` restarts; check-in at `3.18 mm`, `1.34°` | [`agent.py`](source/gridnav/agent.py#L1790) |

<details>
<summary><b>Full parameters</b> (as in the report)</summary>

<br/>

| Function | Technique | Input → Output | Key Parameters | Why This Choice |
|---|---|---|---|---|
| **1. Perception** | Horizon-sliced `float32` wall-edge scan (sky + floor filter) | `320×240` BGR → 320 metric depths and weights | `WALL_ABOVE = 0.091 m`, `CAM_ABOVE_FLOOR = 0.211 m`, `FX = 92.0`, `sky ≥ 244` | Wallpaper-invariant 2D LiDAR; `0.57 ms`/frame (`8.2×` vs. v1–v3) |
| **2. Localization** | Vectorized `2×2` PCA normals + Huber EKF + 360° recovery | Action, scan, `MapField` → SE(2) pose and covariance | `k = 4` PCA, `gate = 0.06 m`, Huber `z < 2.0`, reject `rms > 3.0` | `0.15 ms` PCA (`40.3×` vs. v1–v3); `0` EKF rejections in `698` ticks |
| **3. Environment representation** | Offline `0.40 m` lattice SLAM (`WallEvidence`) + `_verify_walls` | `traj_0..2` (`27,760` RGB, `c = 1`) → `41×41` occupancy and EDT | `CELL = 0.20 m`, `size = auto`, `passes = 2`, `clean = True`, `verify = 1.85 m` | `23,984` kept (`86.4%`) → `98.51%` known; `3.00%` contradictions |
| **4. Goal localization** | Offline 360° raycast match + Vis-Geo RootSIFT lock | 4-view `target.jpg` + map → goal SE(2) | `TARGET_TOP_K = 13.00`, `TARGET_BOT_K = 14.89`, `inl ≥ 14`, `d ≤ 0.65 m` | Locks `[35, 34]` at `10.33×` margin, `114` inliers (`0.39 cm` shift) |
| **5. Planning and control** | C99 exact ESDF A\* + `5 mm` `micro_dock` + mm nudges | Pose, goal, EDT → discrete action bitmask | `clr = 0.10`, `clr_pref = 0.135`, `eps = 1.00`, `fine_enter = 12 mm` | `567`-tick plan / `698` live vs. `944` reference (SPL `1.000`); `≈ 1.8k mm` step |
| **6. Check-in decision** | DVO-SE2 / RootSIFT `_consensus` restart + KF + fine dock | Live BGR, scan, 4 targets → `Action.CHECKIN` | `cons_xy = 10 mm`, `yaw = 0.035 rad`, `reseed_dvo = True`, `tol = 1–4 mm` | `12` restarts beat corridor drift → `3.18 mm` / `1.34°` (`10/10`, SPL `1.000`) |

</details>

<table>
  <tr>
    <td width="42%"><img src="docs/assets/report/fig_s4a_open_map.png" alt="Final 41x41 map with plan and tracked path" /><br/><sub><b>Fig. 1.</b> <code>41×41</code> map of <code>8869523a7415</code> built offline from the exploration video (<code>98.51%</code> of cells observed; <code>3.00%</code> contradictory wall evidence). Walls are drawn as segments; unseen and doubtful slots are left open. Grey dashed: <code>567</code>-tick plan; emerald: <code>neon_v6</code>'s <code>698</code>-tick tracked path.</sub></td>
    <td width="58%"><img src="docs/assets/report/fig_s4b_approach_views.png" alt="Last 147 ticks near the goal and the check-in camera view" /><br/><sub><b>Fig. 2.</b> Selected run <code>30f7986ee19c*</code>: the last <code>147</code> ticks around the goal (photo servo from <code>t = 551</code>, fine docking from <code>t = 641</code>, <code>12</code> DVO restarts) and the check-in camera view next to the front goal photo: <code>0.6 mm</code> photo estimate, <code>3.18 mm</code> measured by the server. Light red ring: <code>40 cm</code>, where the photo servo starts; light green ring: <code>10 cm</code>.</sub></td>
  </tr>
</table>

<details>
<summary><b>Perception and localization</b> (functions 1 and 2)</summary>

<br/>

![Functions 1 and 2: wall-edge depth, PCA normals and vectorized speedup](docs/assets/report/fig_s6_perception_ekf.png)

| Horizon Wall-Edge Scan | Huber EKF on `MapField` | Dormant 360° Recovery |
|---|---|---|
| `float32` sky/floor runs extract 320 metric depths: wallpaper-invariant, `0.57 ms` (`8.2×` vs. v1–v3). | `k = 4` PCA normals (`0.15 ms`, `40.3×`) + Huber EKF (`0.06 m` gate) → `0 / 698` rejected live. | Runs `_global_recover()` only after `≥ 3` EKF rejects, so it costs `0.0 ms` when tracking is healthy. |

<sub>References: Kalman (1960); Huber (1964); Thrun, Burgard & Fox (2005), <i>Probabilistic Robotics</i>.</sub>

</details>

<details>
<summary><b>Consensus servo and fine docking</b> (function 6)</summary>

<br/>

![Function 6: dual-estimator consensus gate and discrete fine docking](docs/assets/report/fig_s7_consensus_finedock.png)

| DVO / RootSIFT Consensus | Discrete Millimetre Macros | Guarded 4-Photo Bias Spin |
|---|---|---|
| At `d ≤ 0.10 m`, restarts DVO from RootSIFT if `Δxy > 10 mm` or `Δyaw > 2°`; keeps the lower RMSE. | Inside `12 mm`, `(turn k, F, −k, B)` nudges move `≈ 1.8k mm` laterally; stepped gate `1.0 → 4.0 mm`. | If `room ≥ 220` ticks, a 360° four-photo spin removes the photo-0 bias (`1.63 → 0.76 mm` median, `n = 23`). |

<sub>References: Lucas & Kanade (1981); Engel, Sturm & Cremers (2013); Lowe (2004); Arandjelović & Zisserman (2012); Fischler & Bolles (1981); Umeyama (1991).</sub>

</details>

---

## Approaches

Three different approaches on the same unseen noisy `31×31` maze (`seed = 202`, 3 trajectories, `ref = 886` ticks, no ground truth), with the lattice-SLAM approach shown at three of its versions:

| Approach | Idea | Result (Score, Steps) | Why Kept or Dropped |
|---|---|---|---|
| **1. VLAD Baseline** ([`vlad.py`](source/vlad.py)) | RootSIFT + k-means (`k = 128`) VLAD graph + Dijkstra; no metric map | `0.0/10`, `1500t`, `6.06 m` off (`28.4 s`). `51×51` goal: `223.1 s`, `9.3 cm` | Dropped: wallpaper aliasing (`sim 0.23`), open-loop drift, no yaw estimate |
| **2. VisualMap Topological** ([`visual_map.py`](source/visual_map.py)) | Pose-less keyframe graph (RootSIFT) + local `motion_toward` | `0.0/10`, `1500t`, `6.08 m` off, `141 ms/t` (`126.2 s` build) | Dropped: disconnected matches on multi-tick jumps; slow tracking |
| **3. Lattice SLAM + Python A\*** (`neon_v1`) | Wall-edge depth scan + `0.4 m` lattice SLAM + raycast goal + RootSIFT servo | `10/10`, `605t`, `16.7 mm`. Practice: `4/5` at `10/10`, median `10.2 mm` | Superseded: Python A\* ticks up to `2.3 s`; docking `3–15 mm` |
| **4. + C99 A\* + DVO servo** (`neon_v4`) | C99 exact A\*, `5 mm` micro-dock, DVO-SE2 servo + Kalman goal filter | `10/10`, `545t`, `10.6 mm`. Practice: `9/9` at `10/10`, median `8.5 mm`; final attempt 1: `40.9 mm` | Superseded: DVO alone misjudged the corridor goal on final attempt 1 |
| **5. + Consensus + Fine Dock** (`neon_v6`) | Wall-edge LiDAR + `0.4 m` SLAM + Vis-Geo lock + DVO/SIFT consensus + mm nudge | **`10/10`, `642t`, `2.7 mm`. Final live: `10/10`, `698t`, `3.18 mm` (`9.15 s`)** | **Kept:** `14×` less think per tick than VisualMap on the same maze (`10.1` vs. `141 ms`); all `3` final runs at `10.0/10` |

> **Our own idea:** turn monocular wall edges into synthetic LiDAR anchored to the maze lattice, then dock with RMSE-arbitrated DVO/RootSIFT consensus and discrete side-step macros. The retrieval and topological baselines scored `0/10`; all three final runs (v4, v5, v6) scored `10/10`, and `neon_v6` cut the error from `40.9` to `3.18 mm`.

![Distinct paradigms on seed 202, 5-tick offline VO and live 51x51 evolution v1 to neon_v6](docs/assets/report/fig_s9_benchmarks_v6.png)

| 48-Episode Paired CRN (v4) | Unseen RGB Gauntlet (v4) | Per-Tick Vectorization (v4–v6) | `neon_v6` on All 5 Mazes |
|:---:|:---:|:---:|:---:|
| `100%` (48/48) vs. `97.9%` v3; `−40.7` mean ticks; `0` collisions | `4/4` at `10.0/10`, `0.55 cm` median; `1.95 s` think | `11.38 → 1.60 ms/tick` (`7.1×`) | Final `3.18 mm`; practice `0.44–4.32 mm`, all `10/10` |

---

## Results

### Final Challenge `8869523a7415` (`41×41`): Every Server Run

| Attempt | Version | Run ID | Score | SPL | Steps | Distance | Heading | Think |
|:---:|---|---|:---:|:---:|---:|---:|---:|---:|
| 1 | `neon_v4` | `ebd92e8dfadf` | `10.0` | `1.000` | `580` | `40.92 mm` | `1.20°` | `2.98 s` |
| 2 | `neon_v5` | `de7781b5b449` | `10.0` | `1.000` | `807` | `3.59 mm` | `0.40°` | `60.13 s` |
| **3\*** | **`neon_v6`** | **`30f7986ee19c*`** | **`10.0`** | **`1.000`** | **`698`** | **`3.18 mm`** | **`1.34°`** | **`9.15 s`** |

<sub>\* Selected run. Raw server <code>distance_m</code> is <code>0.0031845 m</code>. The run ledger logs its profile under the development name <code>opus_v8</code>, defined as <code>PROFILES["opus_v8"] = PROFILES["neon_v6"]</code>.</sub>

### Failure Analysis

1. **Attempt 1, `neon_v4` (`40.92 mm`) → attempt 3, `neon_v6` (`3.18 mm`, `12.85×` cut)**
   - **Cause:** unverified tracked-seed DVO slid down the low-gradient corridor; `tight_ticks = 16` expired (`8.5 → 18 mm`).
   - **Evidence:** tick `580`: DVO `1.47 cm` vs. RootSIFT `4.16 cm` vs. restarted DVO `3.96 cm` vs. server `4.09 cm`.
   - **Fix:** `neon_v5` (subpixel / DVO-v5 / PnP) → `3.59 mm`. `neon_v6` added `_consensus` + `reseed_dvo` (`12` restarts, largest disagreement `4.50 cm`) + fine-dock macros → `3.18 mm` / `1.34°`, `698t`, `9.15 s`.
2. **Attempt 3, `neon_v6`: residual `2.6 mm` (`0.63 mm` photo estimate vs. `3.18 mm` server)**
   - **Cause and fix:** `room = 0.90 × 944 − 641 = 208.6 < 220` skipped the 105-tick four-photo calibration spin; lower `fine_calib_need` to `180`.

<details>
<summary><b>Estimator proof and convergence</b> for the selected run</summary>

<br/>

![Estimator proof, agreement gate and log convergence](docs/assets/report/fig_s12_estimators_v2.png)

| (a) DVO vs. RootSIFT Truth (`n = 12`) | (b) Agreement Gate (`30f7986ee19c*`) | (c) Log Convergence (`399 → 0.6 mm`) |
|---|---|---|
| DVO median `0.8`, max `60.2 mm` vs. RootSIFT `2.65` / `4.0 mm`. `neon_v6` cuts attempt 1's error `26.2 → 1.3 mm`. | `107` ticks within `0.10 m`: `45` agreed, `12` restarted from RootSIFT, `1` kept the original DVO, `49` had no RootSIFT match. Largest disagreement `4.50 cm` (`t = 669`). | Fine docking from `t = 641` (`12 mm`): `3` nudges, then check-in on a `0.6 mm` photo estimate; server `3.18 mm`. The `2.6 mm` gap is the skipped calibration. |

</details>

### `neon_v6` on All Five Mazes

![Live server arrival distance: final challenge and practice mazes](docs/assets/report/fig_s13_crossgrid_server.png)

| Maze | Session | Score / SPL | Steps (Approach) | Distance / Heading | Think (Mean / Peak) | Min Clearance |
|---|---|:---:|---:|---:|---:|---|
| `21×21` `d86a8f47` (Small) | `3628a7743434` | `10.0 / 1.000` | `359` (`47`) | `4.32 mm` / `0.88°` | `2.50 s` (`6.9` / `122 ms`) | `9.0 cm`, uncalibrated |
| `31×31` `7334034f` (Midterm) | `a5a1f52bde6f` | `10.0 / 1.000` | `690` (`96`) | `1.69 mm` / `0.64°` | `4.83 s` (`7.0` / `109 ms`) | `7.0 cm`, uncalibrated |
| `41×41` `fa948e96` (Large) | `05463103e6a2` | `10.0 / 1.000` | `730` (`324`) | `0.72 mm` / `0.14°` | `16.22 s` (`22.2` / `147 ms`) | `7.0 cm`, calibrated |
| `51×51` `70594c50` (XL) | `ef0277cd93b1` | `10.0 / 1.000` | `723` (`259`) | `0.44 mm` / `1.33°` | `12.93 s` (`17.9` / `154 ms`) | `7.1 cm`, calibrated |
| **Final `41×41` `8869523a`** | **`30f7986ee19c*`** | **`10.0 / 1.000`** | **`698` (`147`)** | **`3.18 mm` / `1.34°`** | **`9.15 s` (`13.1` / `166 ms`)** | **`7.0 cm`, uncalibrated** |

<sub>Latest <code>neon_v6</code> run per maze (<code>0</code> rejected localizations; uncalibrated = fewer than <code>220</code> ticks left for the calibration spin). All 39 server runs are in <a href="docs/RESULTS.md"><code>docs/RESULTS.md</code></a> and <a href="results/live_runs_summary.json"><code>results/live_runs_summary.json</code></a>, checked against the raw <code>result.json</code> files by <a href="results/verify_ledger.py"><code>results/verify_ledger.py</code></a>.</sub>

---

## Reproduce

Needs `gcc` and the `rob-perc` conda environment (Python 3.12, `numpy`, `scipy`, `opencv`, course `vis_nav_sdk` / `vis_nav_sim`). Put the exploration data under `data/<CHALLENGE_ID>/`.

```bash
make    # builds source/gridnav/libastar_c.so (C99 exact A* and micro_dock)
```

```bash
python source/gridnav/run_challenge.py --challenge 8869523a7415 --profile neon_v6 --prepare-only
```

```bash
python source/gridnav/run_challenge.py --challenge 8869523a7415 --profile neon_v6 --online-approved
```

`--prepare-only` runs the offline steps (map, goal lock, plan) without a live session; `--online-approved` starts a scored server attempt. Defaults: `--size auto`, `--passes 2`, `clean = True`. Swap `neon_v6` for any profile in the [Versions](#versions) table to run an earlier version.

```text
vis_neon/
├── README.md            # this page
├── Makefile             # builds source/gridnav/libastar_c.so
├── source/              # gridnav package (all version profiles), baselines and prototypes
├── results/             # 39-run server ledger (live_runs_summary.json) and verify_ledger.py
├── docs/                # FINAL_REPORT_neon_v6.pdf, CODE_MAP.md, RESULTS.md, VERSIONS.md, figures/
└── archived_versions/   # write-ups for v1–v5.5 and earlier report drafts
```

---

## Report Details

<details>
<summary><b>Code map</b></summary>

<br/>

| Function | File : Function |
|---|---|
| Perception | `source/gridnav/observe.py : extract` (`sky_mask`, `floor_mask`) |
| Localization | `source/gridnav/track.py : Tracker.update` (`_orient`, `MapField`); `source/gridnav/agent.py : GridNavAgent._localize`, `_global_recover` |
| Environment representation | `source/gridnav/build_map.py : build`, `build_auto` (`capture_interval`); `source/gridnav/mapping.py : WallEvidence.add_scan`, `to_grid`, `crop_maze`; `source/gridnav/agent.py : GridNavAgent._verify_walls` |
| Goal localization | `source/gridnav/target.py : localize`, `localize_visual`, `target_scans`, `range_profile`; dormant tour: `source/gridnav/agent.py : GridNavAgent._tour_tick` |
| Planning and control | `source/gridnav/planner.py : plan_route`, `micro_dock`; `source/gridnav/astar_c.c : plan_route_c`, `micro_dock_c`; `source/gridnav/agent.py : GridNavAgent._replan`, `_follow`, `_fine_dock` |
| Check-in decision | `source/gridnav/agent.py : GridNavAgent.act`, `_goal_relative`, `_consensus`, `_fine_dock`, `_servo_update`; `source/gridnav/vo_v2.py : direct_se2_vo`; `source/wall_localization.py : estimate_pose` |

Line-by-line notes: [`docs/CODE_MAP.md`](docs/CODE_MAP.md).

</details>

### Disclosure

| Question | Answer |
|---|---|
| Steps done by a person (goal, route, driving, check-in) | None: fully autonomous (the runs were launched manually) |
| A person must be present during the run | No (a person watched the run live in the browser, not in the loop) |
| Weights or data outside the submitted zip | None: no neural weights. Multi-tick odom tables `source/gridnav/odom_c3.json` and `odom_c5.json` (unused at `c = 1`) are inside the zip. |
| Files not submitted | Excluded: `data/`, `cache/`, `.env`, `libastar_c.so` (rebuilt via `make`). Unused (not called in `30f7986ee19c*`): `complete_map.py`, `pgo.py`, `source/rl/*`, `source/my_agent.py`. |
| AI tools used | Antigravity and Claude |

### References

| Paper, Tool or Library | Used in Function |
|---|---|
| Lowe (2004), SIFT; Arandjelović & Zisserman (2012), RootSIFT; Fischler & Bolles (1981), RANSAC; Umeyama (1991), least-squares rigid fit; OpenCV (`cv2`) | 3, 4, 6 |
| Kalman (1960), linear filtering (EKF, goal filter); Thrun, Burgard & Fox (2005), *Probabilistic Robotics* (EKF localization, log-odds occupancy grid); Huber (1964), robust loss; NumPy | Kalman: 2, 6 · Thrun et al.: 2, 3 · Huber: 2, 6 · NumPy: 1–6 |
| Lucas & Kanade (1981), iterative image alignment; Engel, Sturm & Cremers (2013), semi-dense direct visual odometry (our planar SE(2) DVO) | 3 (`c > 1`), 6 |
| Hart, Nilsson & Raphael (1968), A\* search; Dijkstra (1959), shortest paths; SciPy (distance transform, `csgraph`) | 5 |
