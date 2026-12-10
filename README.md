# `vis_neon` — Monocular Visual Navigation (`neon_v6`)

**NYU ROB-GY 6203 Robot Perception (Fall 2026) · Final Report** · Team `neer` — Neer Patel (`np3312`, solo)  
Challenge `8869523a7415` (`41×41` Final) · Selected run **`30f7986ee19c*`** (`job_id: eb4265e0-e193-4fce-9984-b8e44e235064`, profile `neon_v6`, dev alias `opus_v8`)

| Final Score | SPL | Best Arrival | Leaderboard Rank | Steps (vs. Ref) | Mean Think Time | Learned Weights |
|---:|---:|---:|---:|---:|---:|---:|
| **`10.0 / 10`** | **`1.000`** | **`3.18 mm`** (`1.34°`) | **`#6 / 20`** | **`698 / 944`** | **`13.10 ms`** (`9.15 s` total) | **None** |

[Architecture](#neon_v6-architecture) · [Method](#method-the-six-functions) · [Results](#results) · [Approaches](#approaches-compared) · [Failure Analysis](#failure-analysis) · [Reproduce](#reproduce--repo-layout) · [Archived Versions](#archived-versions) · [Code Map](docs/CODE_MAP.md) · [Slide Deck PDF](docs/FINAL_REPORT_neon_v6.pdf)

---

## `neon_v6` Architecture

![neon_v6 end-to-end flow diagram](docs/assets/report/fig_neon_v6_flow.png)

- **Offline prep (once per challenge, zero live session):** extracts wallpaper-invariant 320-ray wall-edge depth from `27,760` unposed RGB frames (`23,984` kept, `86.4%`), builds a `0.40 m` lattice SLAM occupancy map (`98.51%` known, `194/6,472` [`3.00%`] contradictions), locks the goal with 360° raycast + RootSIFT (`10.33×` margin, `114` inliers), and plans an exact `567`-tick C99 ESDF A\* route (`ref = 944t`).
- **Online cruise (every tick, `13.10 ms` mean, `0` rejected localizations):** tracks SE(2) pose via vectorized `2×2` PCA wall normals (`0.15 ms`) and a Huber EKF (`0.57 ms` perception), executing/repairing the route with a `5 mm` C99 `micro_dock` fallback down to the `0.40 m` approach ring.
- **New in `neon_v6` — consensus & fine docking:** inside `cons_range = 0.10 m`, `DVO-SE2` must agree with independent `RootSIFT` (`≤ 10 mm`, `0.035 rad`; `45 dvo+sift`, `12 dvo@sift` RMSE-arbitrated restarts, `1 dvo-kept`, `49 dvo-unverified (no SIFT match)` steer-only), then within `12 mm` exact zero-translation turns drive lateral nudges `(turn k, F, −k, B) ≈ 1.8k mm` and `(F, B)` re-rolls (with a budget-guarded 360° 4-photo calibration spin when `room ≥ 220` ticks) to check in at `3.18 mm`.

<details>
<summary>Editable Mermaid source</summary>

```mermaid
flowchart LR
  subgraph Offline["Offline Prep (once · zero live session)"]
    A["traj_0..2 (27,760 RGB)<br/>+ 4 goal photos"] --> B["[Fn 1] Wall-edge depth<br/>320-ray LiDAR"]
    B --> C["[Fn 3] 0.40 m lattice SLAM<br/>auto, 2-pass · 98.51% known"]
    C --> D["[Fn 4] 360° raycast +<br/>RootSIFT lock (10.33×)"]
    D --> E["[Fn 5] C99 exact ESDF A*<br/>567t plan vs. 944t ref"]
  end
  subgraph Online["Online Loop (13.10 ms mean · 0 rejected)"]
    F["Live 320×240 BGR"] --> G["[Fn 1] observe.extract<br/>0.57 ms"]
    G --> H["[Fn 2] PCA + Huber EKF<br/>0.15 ms"]
    H --> I["[Fn 5] Follow / repair /<br/>5 mm micro_dock"]
    I --> J["[Fn 6] Photo consensus<br/>d ≤ 0.10 m · DVO vs SIFT<br/>restart on conflict"]
    J --> K["[Fn 6] Fine dock (d ≤ 12 mm)<br/>calib if room ≥ 220t · nudges"]
    K --> L["Action.CHECKIN<br/>3.18 mm · 1.34° · 10/10"]
  end
  E --> F
  style J fill:#e9f1fb,stroke:#2563eb
  style K fill:#ecfdf5,stroke:#059669
  style L fill:#ecfdf5,stroke:#059669
```

</details>

---

## Problem

Navigate a robot from spawn to an unseen goal pose in a 2D maze using monocular RGB images, unposed exploration trajectories, four orthogonal target photos, and discrete actions without ground truth state. Success requires calling CHECKIN within 0.2 m and 20 degrees (full credit: 0.1 m, 10 degrees, SPL ≥ 0.95).

---

## Method: The Six Functions

| Fn | Function | Technique | Key `neon_v6` Parameters | Primary Code |
|---:|---|---|---|---|
| **1** | **Perception** | Horizon-sliced `float32` wall-edge depth scan | `WALL_ABOVE = 0.091 m`, `CAM_ABOVE_FLOOR = 0.211 m`, `FX = 92.0`, `sky ≥ 244` (`0.57 ms`, `8.2×`) | [`observe.py : extract`](source/gridnav/observe.py#L61) |
| **2** | **Localization** | Vectorized `2×2` PCA normals + Huber EKF + dormant 360° recovery | `k = 4` PCA (`0.15 ms`, `40.3×`), `gate = 0.06 m`, Huber `z < 2.0`, reject `rms > 3.0` | [`track.py : Tracker.update`](source/gridnav/track.py#L361), [`agent.py : _localize`](source/gridnav/agent.py#L788) |
| **3** | **Environment rep.** | Offline `0.40 m` lattice SLAM (`WallEvidence`) + online wall verify | `CELL = 0.20 m`, `size = auto`, `passes = 2`, `clean = True`, `verify_range = 1.85 m` | [`build_map.py : build`](source/gridnav/build_map.py#L428), [`mapping.py : WallEvidence`](source/gridnav/mapping.py#L22) |
| **4** | **Goal localization** | Offline 360° raycast match + Vis-Geo RootSIFT refinement | `TARGET_TOP_K = 13.00`, `TARGET_BOT_K = 14.89`, `inl ≥ 14`, `d ≤ 0.65 m` (`0.39 cm` shift) | [`target.py : localize_visual`](source/gridnav/target.py#L146), [`localize`](source/gridnav/target.py#L98) |
| **5** | **Planning & control** | C99 exact ESDF A\* + `5 mm` `micro_dock` + discrete mm nudges | `clr = 0.10 m`, `clr_pref = 0.135`, `eps = 1.00`, `fine_enter = 12 mm`, step `≈ 1.8k mm` | [`planner.py : plan_route`](source/gridnav/planner.py#L305), [`astar_c.c : micro_dock_c`](source/gridnav/astar_c.c#L436) |
| **6** | **Check-in decision** | `DVO-SE2` / `RootSIFT` consensus restart + KF + fine dock + calib | `cons_range = 0.10 m`, `cons_xy = 10 mm`, `0.035 rad`, `reseed_dvo = True`, `tol = 1→4 mm` | [`agent.py : act`](source/gridnav/agent.py#L1790), [`_consensus`](source/gridnav/agent.py#L610), [`_fine_dock`](source/gridnav/agent.py#L1634) |

<table>
  <tr>
    <td width="50%"><img src="docs/assets/report/fig_s4a_map_goal.png" alt="Final 41x41 map and goal lock" /><br/><sub><b>Fig. 1.</b> Final <code>8869523a7415</code> map (<code>98.51%</code> known, <code>23,984/27,760</code> frames) and 4-view raycast goal lock at <code>[35, 34]</code> (<code>margin = 10.33×</code>, <code>114</code> inliers).</sub></td>
    <td width="50%"><img src="docs/assets/report/fig_s4b_live_route_zoom.png" alt="Final live route and approach zoom" /><br/><sub><b>Fig. 2.</b> Selected run <code>30f7986ee19c*</code> (<code>698t</code> vs. <code>567t</code> plan, <code>ref = 944t</code>), <code>±44 cm</code> approach zoom (<code>12 dvo@sift</code> restarts), and step-698 vs. <code>target.jpg</code>.</sub></td>
  </tr>
</table>

<details>
<summary>Deep dive: Perception &amp; EKF localization (real frame <code>t = 140</code> + speedups)</summary>

![Perception and EKF localization on live frame t=140](docs/assets/report/fig_s6_perception_ekf.png)

</details>

<details>
<summary>Deep dive: Consensus servo gate, discrete nudge macro &amp; settled fine-dock path</summary>

![Consensus gate, nudge macro geometry, and fine-dock endpoints](docs/assets/report/fig_s7_consensus_finedock.png)

</details>

---

## Results

### Final Challenge `8869523a7415` (`41×41`, 3 / 3 server attempts)

| Attempt | Pipeline | Session ID | Score | SPL | Steps | Distance | Heading | Think Total | Source |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| #1 | `neon_v4` | `ebd92e8dfadf` | `10.0/10` | `1.000` | `580` | `40.92 mm` | `1.20°` | `2.98 s` | [`archived_versions/v4_neon_v4`](archived_versions/v4_neon_v4/README.md) |
| #2 | `neon_v5` | `de7781b5b449` | `10.0/10` | `1.000` | `807` | `3.59 mm` | `0.40°` | `60.13 s`† | Branch [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip) ([notes](archived_versions/v5_neon_v5/README.md)) |
| **#3\*** | **`neon_v6`** | **`30f7986ee19c*`** | **`10.0/10`** | **`1.000`** | **`698`** | **`3.18 mm`** | **`1.34°`** | **`9.15 s`** | `main` · **`12.85×` vs. #1 · Rank `#6/20`** |

<sub>\*Selected best run (<code>PROFILES["neon_v6"]</code>, executed under identical alias <code>opus_v8</code>); raw server <code>distance_m = 0.0031845 m</code> (rounded <code>0.003185 m</code> in the ledger; <code>3.18 mm</code>). †Attempt #2 <code>60.13 s</code> across 144 measured steps is from the server record (<code>external: true</code> in ledger; no local trace file archived).</sub>

### `neon_v6` Across All 4 Practice Mazes (vs. `neon_v4` 2026-12-02 verified sweep)

| Maze / Challenge | Session ID | Score / SPL | Steps (`Appr`) | `neon_v6` Dist (`Head`) | `neon_v4` Baseline | Gain | Status |
|---|---|---:|---:|---:|---:|---:|---|
| `21×21` `d86a8f47a756` (Small) | `3628a7743434` | `10.0 / 1.000` | `359` (`47`) | **`4.32 mm`** (`0.88°`) | `6.65 mm` | `1.5×` | uncalib (`room < 220t`) |
| `31×31` `7334034f4eb3` (Midterm) | `a5a1f52bde6f` | `10.0 / 1.000` | `690` (`96`) | **`1.69 mm`** (`0.64°`) | `6.54 mm` | `3.9×` | uncalib (`room < 220t`) |
| `41×41` `fa948e96c322` (Large)‡ | `05463103e6a2` | `10.0 / 1.000` | `730` (`324`) | **`0.72 mm`** (`0.14°`) | `7.81 mm` | `10.8×` | calibrated |
| `51×51` `70594c50463a` (XL) | `ef0277cd93b1` | `10.0 / 1.000` | `723` (`259`) | **`0.44 mm`** (`1.33°`) | `8.51 mm` | `19.3×` | calibrated |

<sub>‡An earlier <code>41×41</code> <code>neon_v6</code> run (<code>abea072158a3</code>) also scored <code>10.0/10</code> at <code>0.87 mm</code> (<code>631t</code>). All <strong>39 server runs</strong> are logged in <a href="docs/RESULTS.md"><code>docs/RESULTS.md</code></a> and verified against raw <code>result.json</code> files by <a href="results/verify_ledger.py"><code>results/verify_ledger.py</code></a>.</sub>

![Final and practice server results](docs/assets/report/fig_s13_crossgrid_server.png)

---

## Approaches Compared

Three distinct navigation paradigms on the identical unseen noisy `31×31` local maze (`seed = 202`, 3 trajectories, `ref = 886t`, zero ground truth; `neon_v6` JSON in [`docs/figures/figure_data/seed202_neon_v6.json`](docs/figures/figure_data/seed202_neon_v6.json)):

| Approach | Core Representation | Local `seed = 202` Result | Why Kept or Dropped |
|---|---|---|---|
| **1. VLAD Baseline** ([`vlad.py`](source/vlad.py)) | RootSIFT + `k=128` VLAD graph + Dijkstra | `0.0/10`, `1,500t`, `6.06 m` off (`28.4 s`) | Dropped: wallpaper aliasing (`sim = 0.23`), drift, no yaw |
| **2. Topological `VisualMap`** ([`visual_map.py`](source/visual_map.py)) | Pose-less RootSIFT keyframe graph | `0.0/10`, `1,500t`, `6.08 m` off (`141 ms/t`) | Dropped: broken edges on multi-tick jumps; slow live tracking |
| **3. Lattice SLAM + Fine Dock (`neon_v6`)** | Wall-edge LiDAR + `0.40 m` SLAM + C99 A\* + consensus/nudge | **`10.0/10`, `642t`, `2.72 mm`** (`neon_v4`: `10.6 mm / 545t`) | **Kept:** `10.8×` faster live than `VisualMap`; Final live `3.18 mm / 698t` |

> **Core idea:** Converting monocular wall edges into synthetic LiDAR anchored to the maze lattice, paired with RMSE-arbitrated DVO/RootSIFT consensus and discrete lateral-nudge docking. Versus retrieval and topological baselines (0/10), this pipeline scored 10/10 on all three final runs, cutting error to 0.32 cm.

![Distinct paradigms, VO and 51x51 evolution](docs/assets/report/fig_s9_benchmarks_v6.png)

<details>
<summary>27-run paired local ground-truth ablation CDF (<code>7.83 → 5.29 → 2.01 → 1.37 mm</code>)</summary>

Across 9 unseen `41×41` mazes × 3 motion-noise seeds ([`local_ab.json`](docs/figures/figure_data/local_ab.json)): `neon_v4` baseline (`opus_v6`) `7.83 mm` (`p90 = 15.03 mm`, `0% < 1 mm`) → `+ Photo consensus` (`opus_v7`) `5.29 mm` (`p90 = 9.47 mm`, `4%`) → `+ DVO restart & dock` (`neon_v5.5`) `2.01 mm` (`p90 = 6.76 mm`, `7%`) → **`neon_v6` `1.37 mm`** (`p90 = 5.01 mm`, **`33% < 1.0 mm`**; calibrated `n = 15`: `1.06 mm` vs. uncalibrated `n = 12`: `2.21 mm`).

![27-run local paired ablation empirical CDF](docs/assets/report/fig_s10_local_ablation.png)

</details>

---

## Failure Analysis

1. **Attempt #1 (`neon_v4`, `40.92 mm`) → stuck single-estimator DVO:**
   - *Cause:* With longitudinal tracker drift down a low-gradient corridor, tracked-seed `DVO-SE2` slid into a false local minimum after `tight_ticks = 16` relaxed the gate (`8.5 → 18 mm`).
   - *Evidence:* At tick `580`, tracked DVO read `1.47 cm` while independent `RootSIFT` read `4.16 cm` and RootSIFT-restarted DVO recovered `3.96 cm` against `4.09 cm` server truth (across 12 saved server check-ins, DVO median `0.8 mm` / max `60.2 mm` vs. RootSIFT `2.65 mm` / `4.0 mm`).
   - *Fix:* `#2 neon_v5` (subpixel edges / `direct_se2_vo_v5` / `pnp_se2_target`) cut error to `3.59 mm`; `#3 neon_v6*` added `_consensus` + `reseed_dvo` (`12 dvo@sift` restarts, max `4.50 cm`, online goal shift `end 4.78 cm`, `49 dvo-unverified (no SIFT match)` steer-only) + fine-dock macros → **`3.18 mm`** (`12.85×` reduction).
2. **Attempt #3 (`neon_v6*`, `3.18 mm`) → residual `2.55 mm` (`~2.6 mm`) uncalibrated offset:**
   - *Cause & evidence:* Fine docking entered at tick `641`, leaving `room = 0.90 × 944 − 641 = 208.6 < 220` (`fine_calib_need`), skipping the 105-tick 360° four-photo calibration spin by `11.4` ticks and checking in at `0.63 mm` uncalibrated photo error (`3.18 mm` server truth). Calibration halved scene offset locally (`1.63 → 0.76 mm` across `n = 23` closed-loop runs; `1.64 → 1.14 mm` in controlled renders).
   - *Fix:* Lower `fine_calib_need` to `180` (or trigger calibration during approach) when the reference budget is long.

![Estimator truth, live consensus restarts and approach convergence](docs/assets/report/fig_s12_failure_convergence.png)

---

## Archived Versions

All earlier iterations, dev ablations, archived drafts, and alternative prototypes live in **[`archived_versions/`](archived_versions/README.md)** (full matrix in [`docs/VERSIONS.md`](docs/VERSIONS.md)):

| Folder | Summary | Server Result |
|---|---|---|
| [`archived_versions/v1_neon`](archived_versions/v1_neon/README.md) | Wall-edge depth scan, `0.40 m` lattice SLAM, weighted A\*, RootSIFT servo | `4/5` at `10/10` (med `10.20 mm`) |
| [`archived_versions/v2_neon_v2`](archived_versions/v2_neon_v2/README.md) | Soft ESDF wall centering, cross-track steering, error-weighted servo | `6/6` at `10/10` (`0.36–1.42 cm`) |
| [`archived_versions/v3_neon_v3`](archived_versions/v3_neon_v3/README.md) | C99 exact ESDF A\* (`35×`) + cross-height `DVO-SE2` servo | `4/4` at `10/10` (`51×51: 0.51 cm`) |
| [`archived_versions/v4_neon_v4`](archived_versions/v4_neon_v4/README.md) | Vectorized `1.60 ms` stack, C99 `5 mm` `micro_dock_c`, Kalman servo, Vis-Geo lock | `9/9` practice (med `8.51 mm`); Final #1 `40.92 mm` |
| [`archived_versions/v5_neon_v5`](archived_versions/v5_neon_v5/README.md) | Subpixel edges, `direct_se2_vo_v5`, zero-seed `pnp_se2_target` ([`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip)) | `41×41` dev `4.41 mm`; Final #2 `3.59 mm` |
| [`archived_versions/v5_5_dev_ablation`](archived_versions/v5_5_dev_ablation/README.md) | `opus_v5`–`v7`, `neon_v5.5` (`opus_v8a`, uncalibrated fine dock) & dropped local ideas | `neon_v5.5`: `3/3` (`0.81 / 0.89 / 1.02 mm`) |

---

## Reproduce & Repo Layout

Requires `gcc` and the `rob-perc` conda environment (Python 3.12, `numpy`, `scipy`, `opencv`, course `vis_nav_sdk` / `vis_nav_sim`). Place exploration data under `data/<CHALLENGE_ID>/`:

```bash
make                                                                                       # compile source/gridnav/libastar_c.so
python source/gridnav/run_challenge.py --challenge 8869523a7415 --profile neon_v6 --prepare-only     # offline (no live session)
python source/gridnav/run_challenge.py --challenge 8869523a7415 --profile neon_v6 --online-approved  # scored attempt
```

```text
vis_neon/
├── README.md            # This neon_v6 final report
├── Makefile             # Builds source/gridnav/libastar_c.so (C99 exact A* & micro_dock)
├── source/              # Runtime gridnav package (PROFILES["neon_v6"]), baselines & prototypes
├── results/             # 39-run live ledger (live_runs_summary.json) & verify_ledger.py
├── docs/                # CODE_MAP.md, RESULTS.md, VERSIONS.md, FINAL_REPORT_neon_v6.pdf, figures/
└── archived_versions/   # v1–v5.5 version write-ups, README_v1_v4.md & legacy drafts
```

### References

| Paper, Tool, or Library | Used In |
|---|---|
| OpenCV (`cv2`: SIFT, ORB, pyramids, blur) · Lowe (2004), *IJCV* · Arandjelović & Zisserman (2012), RootSIFT, *CVPR* | Functions 3, 4, 6 |
| NumPy (`sliding_window_view`, linear algebra) · Kalman (1960), Linear Filtering & Prediction (EKF / KF) | NumPy: Fns 1–6 · Kalman: Fns 2, 6 |
| Engel, Sturm & Cremers (2013), Semi-Dense Monocular VO, *ICCV* (direct planar SE(2) alignment) | Functions 3 (`c > 1`), 6 |
| Hart, Nilsson & Raphael (1968), Minimum-Cost Paths (A\*), *IEEE TSSC* · SciPy (`ndimage` EDT, `csgraph.dijkstra`) | Function 5 |
| Fischler & Bolles (1981), RANSAC · Umeyama (1991), Rigid Alignment · Huber (1964), Robust Estimation | Functions 2, 6 |

### Disclosure

- **Human steps / attendance:** None — fully autonomous (`--prepare-only`, then unattended `--online-approved` WebSocket run to `Action.CHECKIN`).
- **Weights / external data:** None — zero neural weights. Multi-tick odometry tables `source/gridnav/odom_c3.json` and `odom_c5.json` (unused at `c = 1`) are inside the repository.
- **Excluded / unused files:** `data/`, `cache/`, `.env`, and compiled `libastar_c.so` (rebuilt via `make`) are excluded. Unused prototypes not called in `30f7986ee19c*`: `complete_map.py`, `pgo.py`, `source/rl/*`, `source/my_agent.py`.
- **Aliases & AI tools:** Final Attempt #3 (`neon_v6`) ran under development alias `opus_v8` (byte-identical to `PROFILES["neon_v6"]`); Attempt #2 (`neon_v5`, `de7781b5b449`) is preserved on branch [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip). Built with Antigravity and Claude (Claude Code); all server runs explicitly approved by the team.
