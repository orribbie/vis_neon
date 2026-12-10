[← Main Report (`neon_v6`)](../README.md) · [All Archived Versions](README.md)

# `neon_vis` v1–v4 (archived README, superseded by the top-level README for neon_v6)

[![Live Server](https://img.shields.io/badge/neon__v4%20server%20runs-8%2F8%20%2010.0%2F10-10b981)](#live-evaluation-server-results-neon_v4)
[![Paired CRN](https://img.shields.io/badge/Paired%20CRN%20(48%20ep)-100.0%25%20(48%2F48)-2563eb)](#offline-verification-suites)
[![SPL](https://img.shields.io/badge/SPL-1.000-0ea5e9)](#live-evaluation-server-results-neon_v4)
[![Think Time](https://img.shields.io/badge/51x51%20Think-5.06s%20(9.6ms%2Ftick)-f59e0b)](#version-progression-v1--v4)

Fully autonomous monocular visual navigation stack built for the **NYU ROB-GY 6203 Robot Perception Visual Navigation Challenge**. Starting solely from unposed offline exploration RGB recordings (`320×240`), four 90°-spaced target images (`target.jpg`), and discrete action kinematics—with **zero ground-truth state and zero neural network weights**—`neon_vis` reconstructs a metric occupancy map, localizes the goal from the four target photos (median arrival error `0.55 cm` in the 4-maze unseen-RGB known-occupancy gauntlet), plans optimal continuous-action curved trajectories in C99, and docks visually using cross-height Direct SE(2) Photometric Servoing (`DVO-SE2`).

![Four-Grid Reconstructed Maps and Live Trajectories](../docs/assets/vis_neon_four_grids.png)

---

## Quick Navigation

| Resource | Description |
|---|---|
| **[Function-by-Function Code Map](../docs/CODE_MAP.md)** | Direct clickable `#L...` links to every module, class, and function in `source/gridnav/` and `source/` |
| **[Version Evolution (`v1 → v4`)](../docs/VERSIONS.md)** | Architectural deltas, parameter profiles, and ablation evidence across all four versions |
| **[Complete Results Ledger](../docs/RESULTS.md)** | All 24 live server sessions (`neon_v4` 8/8 at `10.0/10`, `opus_v6` 1/1), 48-ep Paired CRN, 4-maze unseen RGB gauntlet, and 3-paradigm benchmark |
| **[Mock Final Report (`51×51`)](FINAL_REPORT_MOCK.md)** | Rubric-aligned ROB-GY 6203 final report with failure analyses and high-DPI figures |
| **[Interactive HTML Explorer](../docs/vis_neon_explorer.html)** | Self-contained 5-tab interactive explorer (16 live trajectories, 8-algorithm encyclopedia, 6 interactive labs) |
| **[Machine-Readable Results](../results/)** | Verified JSON logs: [`live_runs_summary.json`](../results/live_runs_summary.json) & [`approaches_benchmark.json`](../results/approaches_benchmark.json) |

---

## Version Progression (`v1 → v4`)

Every version is preserved cleanly as a named profile inside [`PROFILES` (`source/gridnav/agent.py#L44-L138`)](../source/gridnav/agent.py#L44-L138) with a dedicated per-version README documenting its exact algorithm changes, hyperparameters, run commands, and live 4-grid scores:

| Version | Profile & Code Link | Key Algorithmic Milestone | Live 4-Grid Score | `51×51` Steps | `51×51` Dist / Head | `51×51` Think (Peak) | Dedicated README |
|---|---|---|---:|---:|---:|---:|---|
| **v1 (`neon`)** | [`"neon"`](../source/gridnav/agent.py#L70-L75) | Monocular wall-edge LiDAR + `0.40 m` lattice SLAM + Python weighted A\* (`eps=1.08`) + RootSIFT servo + optimistic weak-wall planning | `4/4` `10.0/10` | `556` | `1.52 cm / 0.53°` | `19.16 s` (`1,331 ms`) | [`archived_versions/v1_neon/README.md`](v1_neon/README.md) |
| **v2 (`neon_v2`)** | [`"neon_v2"`](../source/gridnav/agent.py#L80-L89) | Soft ESDF wall centering (`clr_pref=0.135 m`) + cached geodesic + bbox tube + cross-track steering (`_ct_steer`) + error-weighted servo | `4/4` `10.0/10` | `581` / `559` | `0.77 cm / 0.26°` | `19.71 s` (`1,551 ms`) | [`archived_versions/v2_neon_v2/README.md`](v2_neon_v2/README.md) |
| **v3 (`neon_v3`)** | [`"neon_v3"`](../source/gridnav/agent.py#L93-L102) | **C99 exact A\*** (`eps=1.00`, `35×` faster) + **Cross-height `DVO-SE2`** (`dz=+0.048 m`) + early-fork `1.85 m` wall check | `4/4` `10.0/10` | `594` *(138 appr)* | **`0.51 cm / 0.08°`** | `17.94 s` (`209 ms`) | [`archived_versions/v3_neon_v3/README.md`](v3_neon_v3/README.md) |
| **v4 (`neon_v4`)** | [`"neon_v4"`](../source/gridnav/agent.py#L107-L119) | **Vectorized `1.6 ms` perception/EKF** (`8.2×` & `40.3×`) + **C99 5 mm `micro_dock_c`** + `TURN/2` yaw floor (`0` `CHECKIN-noplan`) + **3-DOF Kalman servo** + **Joint Vis-Geo target** + **Dormant 360° recovery** | **`4/4` `10.0/10`** | **`526`** *(58 appr)* | `0.93 cm / 0.64°` | **`5.06 s` (`174 ms`)** | [`archived_versions/v4_neon_v4/README.md`](v4_neon_v4/README.md) |

---

## Six-Function Architecture & Direct Code Pointers

Click any link to jump directly to the exact implementation line on GitHub (see [`docs/CODE_MAP.md`](../docs/CODE_MAP.md) for the complete module-by-module reference):

| # | Pipeline Function | Primary Entry Point | Supporting Functions | Key `neon_v4` Constants |
|---|---|---|---|---|
| **1** | **Perception** (Monocular RGB → 320-ray metric scan) | [`observe.py : extract()`](../source/gridnav/observe.py#L61-L103) | [`floor_mask()`](../source/gridnav/observe.py#L37-L49), [`sky_mask()`](../source/gridnav/observe.py#L52-L53), [`geometry.py`](../source/gridnav/geometry.py#L101-L114) | `WALL_ABOVE=0.0910 m`, `FX=92.0`, `float32` horizon slices `[:123]`/`[117:]` (`0.57 ms/frame`) |
| **2** | **Localization** (Scan-to-map EKF + global recovery) | [`track.py : Tracker.update()`](../source/gridnav/track.py#L361-L425) | [`_orient()`](../source/gridnav/track.py#L130-L170), [`field_residuals()`](../source/gridnav/track.py#L703-L735), [`MapField`](../source/gridnav/track.py#L651-L700), [`_localize()`](../source/gridnav/agent.py#L630-L667), [`_global_recover()`](../source/gridnav/agent.py#L669-L749) | Vectorized 2×2 PCA (`0.15 ms`), `gate=0.06 m`, Huber `z<2.0`, 360° recovery at `rej_streak≥3` |
| **3** | **Environment Representation** (Offline lattice SLAM + online verify) | [`build_map.py : build()`](../source/gridnav/build_map.py#L428-L537) | [`track_traj()`](../source/gridnav/build_map.py#L132-L249), [`build_auto()`](../source/gridnav/build_map.py#L702-L719), [`vo_v2.py : direct_se2_vo()`](../source/gridnav/vo_v2.py#L300-L443), [`mapping.py : WallEvidence`](../source/gridnav/mapping.py#L22-L150), [`_verify_walls()`](../source/gridnav/agent.py#L751-L812) | `CELL=0.20 m`, `LATTICE=0.40 m`, front-cone scrape `depth[100:220]<0.13 m`, `verify_range=1.85 m` |
| **4** | **Goal Localization** (360° raycast + offline RootSIFT) | [`target.py : localize_visual()`](../source/gridnav/target.py#L146-L338) | [`localize()`](../source/gridnav/target.py#L98-L139), [`range_profile()`](../source/gridnav/target.py#L47-L73), [`score_profile()`](../source/gridnav/target.py#L76-L83) | `TARGET_TOP_K=13.00`, `TARGET_BOT_K=14.89`, keyframe radius `0.65 m`, `inliers≥14` (refinement shift `0.37–1.00 cm`) |
| **5** | **Planning & Control** (C99 exact A\* + 5 mm micro-dock) | [`planner.py : plan_route()`](../source/gridnav/planner.py#L305-L482) & [`micro_dock()`](../source/gridnav/planner.py#L485-L529) | [`astar_c.c : plan_route_c()`](../source/gridnav/astar_c.c#L222), [`string_pull_c()`](../source/gridnav/astar_c.c#L393), [`micro_dock_c()`](../source/gridnav/astar_c.c#L436), [`_replan()`](../source/gridnav/agent.py#L1075-L1167), [`_local_repair()`](../source/gridnav/agent.py#L1047-L1073) | `clearance=0.10 m`, `clr_pref=0.135 m`, `plan_eps=1.00`, `micro_res=0.005 m`, `aim_yaw_tol=0.032 rad` (`≥ TURN/2`) |
| **6** | **Check-in Decision** (Cross-height `DVO-SE2` + Kalman servo) | [`agent.py : GridNavAgent.act()`](../source/gridnav/agent.py#L1194-L1309) | [`_servo_update()`](../source/gridnav/agent.py#L531-L609), [`_goal_relative_dvo()`](../source/gridnav/agent.py#L435-L486), [`_goal_relative()`](../source/gridnav/agent.py#L488-L529) | `dz=+0.048 m`, `servo_pos_tol=0.0085 m`, `servo_yaw_tol=0.034 rad`, `tight_ticks=16`, `relaxed_pos_tol=0.018 m` |

---

## Live Evaluation Server Results (`neon_v4`)

All 4 official challenge scales (`21×21` through `51×51`) cleared at **`10.0/10` (`SPL = 1.000`)** with **`0` `CHECKIN-noplan`**, **`0` rejected localizations**, and **`17.78 s` combined think time** (`3.3×` faster than `neon_v3`'s `58.28 s`):

| Maze | Challenge ID | Session ID | Score | SPL | Steps (`Plan`) | Approach (`Photo`) | Distance | Heading | Min Clr | Think Total (`Mean / Max`) | Final Action |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`21×21` Small** | `d86a8f47a756` | `9c99e8e0105f` | **`10.0/10`** | `1.000` | `324` (`323`) | `25` (`18`) | `1.16 cm` | `0.41°` | `8.6 cm` | **`2.32 s`** (`7.1 / 164 ms`) | `CHECKIN` |
| **`31×31` Midterm** | `7334034f4eb3` | `a3cf645d48af` | **`10.0/10`** | `1.000` | `653` (`533`) | `40` (`20`) | `0.67 cm` | `0.20°` | `7.0 cm` | **`5.41 s`** (`8.3 / 162 ms`) | `CHECKIN` |
| **`41×41` Large** | `fa948e96c322` | `e7f01c018c69` | **`10.0/10`** | `1.000` | `445` (`436`) | `46` (`26`) | `1.07 cm` | `1.13°` | `8.1 cm` | **`4.99 s`** (`11.2 / 190 ms`) | `CHECKIN` |
| **`51×51` Extra Large** | `70594c50463a` | `545f81b75788` | **`10.0/10`** | `1.000` | `526` (`512`) | `58` (`32`) | `0.93 cm` | `0.64°` | `8.9 cm` | **`5.06 s`** (`9.6 / 174 ms`) | `CHECKIN` |

Repeat runs on 2026-12-02, with source byte-identical to this release (`e1ffeb2`):

| Maze | Challenge ID | Session ID | Score | SPL | Steps (`Plan`) | Approach (`Photo`) | Distance | Heading | Min Clr | Think Total (`Mean / Max`) | Final Action |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`21×21` Small** | `d86a8f47a756` | `476a82f50386` | **`10.0/10`** | `1.000` | `325` (`323`) | `16` (`9`) | `0.66 cm` | `2.39°` | `9.0 cm` | `2.06 s` (`6.3 / 163 ms`) | `CHECKIN` |
| **`31×31` Midterm** | `7334034f4eb3` | `ebb9c4ac3c6e` | **`10.0/10`** | `1.000` | `701` (`533`) | `36` (`18`) | `0.65 cm` | `1.12°` | `6.0 cm` | `5.32 s` (`7.6 / 150 ms`) | `CHECKIN` |
| **`41×41` Large** | `fa948e96c322` | `2cb27080c505` | **`10.0/10`** | `1.000` | `424` (`436`) | `33` (`15`) | `0.78 cm` | `1.75°` | `8.9 cm` | `3.75 s` (`8.8 / 148 ms`) | `CHECKIN` |
| **`51×51` Extra Large** | `70594c50463a` | `7426735b0d2a` | **`10.0/10`** | `1.000` | `545` (`512`) | `71` (`51`) | `0.85 cm` | `1.08°` | `8.5 cm` | `4.42 s` (`8.1 / 149 ms`) | `CHECKIN` |

**`neon_v4` server record: 8/8 at `10.0/10`, SPL `1.000`** (24 server runs over all profiles, 23 at `10.0/10`; see [`docs/RESULTS.md`](../docs/RESULTS.md)).

---

## Distinct-Approach Benchmark & Offline Verification Suites

### 1. Three-Paradigm Head-to-Head Benchmark ([`benchmark_approaches.py`](../source/gridnav/benchmark_approaches.py))
Evaluated on an identical fresh `31×31` local maze (`seed=202`, 3 noisy exploration routes, `capture_every=3`, `student_files=True`, `DEFAULT_NOISE`, `ref = 886` ticks, zero ground truth):

| Approach (Distinct Paradigm) | Code Entry Point | Score | Steps | Final Dist / Heading | Map Build | Think Time (`Mean / Max`) | Outcome |
|---|---|---:|---:|---:|---:|---:|---|
| **1. Course Baseline: RootSIFT + VLAD Graph** | [`vlad.py`](../source/vlad.py#L54-L123) / [`baseline_agent.py`](../source/baseline_agent.py#L39-L160) | `0.0/10` | `1,500` | `606.44 cm / 61.6°` | `1.96 s` | `28.40 s` (`18.9 / 86 ms`) | `budget_exhausted` |
| **2. Topological Keyframe Graph + Local Servo** | [`visual_map.py`](../source/visual_map.py#L40-L600) / [`autonomous_agent.py`](../source/autonomous_agent.py#L116-L539) | `0.0/10` | `1,500` | `608.28 cm / 7.08°` | `126.20 s` | `42.33 s` (`141.1 / 281 ms`) | `budget_exhausted` (`disconnected-map`) |
| **3. Metric Lattice SLAM (`gridnav neon` v1)** | [`agent.py` `"neon"`](../source/gridnav/agent.py#L70-L75) | **`10.0/10`** | `605` | `1.67 cm / 0.87°` | `66.41 s` | `4.87 s` (`8.1 / 78 ms`) | `checkin` (`SPL 1.000`) |
| **4. Metric Lattice SLAM + DVO + C99 (`neon_v4`)** | [`agent.py` `"neon_v4"`](../source/gridnav/agent.py#L107-L119) | **`10.0/10`** | **`545`** | **`1.06 cm / 0.36°`** | **`9.42 s`** | **`1.83 s`** (`3.4 / 54 ms`) | **`checkin` (`SPL 1.000`)** |

### 2. Offline Verification Suites
- **48-Episode Paired CRN Stress Gauntlet** ([`benchmark_neon.py`](../source/gridnav/benchmark_neon.py), tiers `T0–T2` across all 4 grids): **`neon_v4` = `100.0%` (`48/48`)** vs. `neon_v3` `97.9%` (`47/48`), `-40.7` mean ticks (`536.2 → 495.5`), `0` collisions, `0` `<7 cm` wall-clearance breaches.
- **4-Maze Unseen-RGB Gauntlet (known occupancy)** ([`rgb_gauntlet.py`](../source/gridnav/rgb_gauntlet.py), unseen seeds `21:101, 31:202, 41:303, 51:404`): tests closed-loop RGB tracking, depth target localization, planning & docking on unseen mazes given ground-truth occupancy (`sim.occupancy`, `known=True`; not full SLAM) — **`4/4` `10.0/10`**, `0.55 cm` median arrival error (vs `v3` `0.74 cm`), `1.95 s` mean think time.
- **Kidnapped-Robot Recovery Test** (offline; never triggered in the 24 live runs): Dormant 360° recovery (`_global_recover`) adds `0 ms` on healthy runs and recovers a `+57 cm / +125°` teleport to `0.24 cm / 0.15°` in `177 ms` and a `180°` spin to `0.01 cm / 0.18°` in `154 ms`.

---

## Repository Structure

```text
neon_vis/
├── README.md                           # Project overview, version matrix & 6-function code map
├── Makefile                            # Compiles source/gridnav/astar_c.c -> libastar_c.so + benchmark targets
├── docs/
│   ├── CODE_MAP.md                     # Complete file & function reference with clickable GitHub #L links
│   ├── VERSIONS.md                     # Detailed v1 -> v2 -> v3 -> v4 evolution & ablation guide
│   ├── RESULTS.md                      # Complete live (24 runs) + offline benchmark results
│   ├── FINAL_REPORT_MOCK.md            # Mock ROB-GY 6203 Final Report (51x51 challenge)
│   ├── vis_neon_explorer.html          # Self-contained 5-tab interactive explorer
│   └── assets/                         # High-DPI maps, benchmark charts, and failure-analysis figures
├── versions/
│   ├── v1_neon/README.md               # v1 ("neon") architecture, hyperparameters & 4-grid live results
│   ├── v2_neon_v2/README.md            # v2 ("neon_v2") ESDF centering, cross-track steer & 4-grid results
│   ├── v3_neon_v3/README.md            # v3 ("neon_v3") C99 A*, DVO-SE2 & 4-grid results
│   └── v4_neon_v4/README.md            # v4 ("neon_v4") flagship: vectorized EKF, micro_dock_c, Kalman, Vis-Geo
├── results/
│   ├── live_runs_summary.json          # All 24 verified live server sessions (21x21 to 51x51)
│   ├── verify_ledger.py                # Cross-checks the ledger against cache/*/runs/*/result.json
│   └── approaches_benchmark.json       # Distinct-approach benchmark JSON (VLAD vs VisualMap vs gridnav)
└── source/
    ├── gridnav/                        # Core Metric Lattice SLAM & Navigation package
    │   ├── observe.py                  # Wall-edge segmentation & metric depth scan (float32 horizon-sliced)
    │   ├── geometry.py                 # Pinhole wall geometry, cell stubs & raycast primitives
    │   ├── track.py                    # Vectorized 2x2 PCA normals, 1 cm MapField & Huber EKF Tracker
    │   ├── vo_v2.py                    # Direct SE(2) Photometric Odometry (DVO-SE2) & hybrid VO
    │   ├── pgo.py                      # LEGACY, UNUSED: GNC-DCS SE(2) pose-graph prototype (imported by nothing)
    │   ├── mapping.py                  # Log-odds WallEvidence grid & maze cropping
    │   ├── build_map.py                # Offline multi-pass lattice SLAM & slip-trimmed map builder
    │   ├── complete_map.py             # MANUAL-ONLY VLAD-assisted segment completion (overwrites the cached map; not used by run_challenge)
    │   ├── target.py                   # 360° raycast + Joint Geometric-Visual RootSIFT goal localization
    │   ├── astar_c.c                   # C99 exact continuous-action A*, string_pull_c & 5 mm micro_dock_c
    │   ├── planner.py                  # Clearance EDT, geodesic, C99/Python A* wrapper & micro_dock()
    │   ├── agent.py                    # PROFILES (v1-v4), GridNavAgent, DVO/Kalman servo & 360° recovery
    │   ├── quality.py                  # Offline map audit (contradictions, blocking walls, goal margin)
    │   ├── run_challenge.py            # Live server runner (prepare + execute + trace & record logging)
    │   ├── run_local_grid.py           # Local simulator runner for gridnav profiles
    │   ├── benchmark_neon.py           # 48-episode Paired CRN T0-T2 stress benchmark
    │   ├── benchmark_approaches.py     # 3-paradigm head-to-head benchmark runner
    │   ├── rgb_gauntlet.py             # Unseen-RGB multi-maze gauntlet (known occupancy)
    │   ├── sim_dry.py                  # Fast dry-run planner/controller simulator
    │   ├── records.py                  # Run-record & trace-summary archival utilities
    │   ├── odom_c3.json / odom_c5.json # Calibrated 3-tick & 5-tick action-odometry priors
    │   └── vo.py                       # Legacy ORB visual odometry baseline
    ├── vlad.py / baseline_agent.py     # Approach 1: Course VLAD + visual-shortcut baseline
    ├── visual_map.py / autonomous_agent.py # Approach 2: Topological keyframe graph + RootSIFT servo
    ├── wall_localization.py            # Shared wall-masked RootSIFT relative-pose estimator
    ├── cli.py / run_local.py / run_autonomous.py / keyboard_agent.py
    └── rl/                             # Exploratory RL environment & training prototypes
```

---

## Quickstart

### 1. Prerequisites & Build C99 Accelerator
Requires Python 3.10+ (`numpy`, `scipy`, `opencv-python`, `networkx`, and the course `vis_nav_player` / `vis_nav_sdk` package) plus `gcc`. `libastar_c.so` is git-ignored and built with `-march=native`, so **every fresh clone or new machine must run `make`**:

Activate the native Conda environment (`conda activate rob-perc`, or override `PYTHON=/path/to/python`) before running `make check` or `make bench-*`; system `python3` lacks `cv2`:

```bash
make            # Compiles source/gridnav/astar_c.c -> source/gridnav/libastar_c.so
make check      # Imports, PROFILES, C99 library + micro_dock_c; exits 1 if the library is missing
```

`planner.py` falls back to pure-Python A\* if the library is absent, but micro-docking has no Python twin. `run_challenge.py` therefore prints the C-library status and **refuses to go online with `neon_v4`/`opus_v5` when it is not loaded**.

### 2. Run on a Challenge

Put the challenge's exploration data (`target.jpg` + `traj_*/data_info.json` + images) in `data/<CHALLENGE_ID>/`. Download it with the course SDK (`Client.download_exploration_data(<CHALLENGE_ID>, "data")`, as in [`source/cli.py : exploration_data`](../source/cli.py#L85-L99)). `run_challenge.py` has no download flag. It checks the data before building and stops if anything is missing. Keep the server token in a local, git-ignored `.env`.

Always pass `--profile` (the default is the legacy `v1`):

```bash
# Step A (offline, no credentials, no session): check data, build map (size inferred), find goal, plan, quality gate
python source/gridnav/run_challenge.py --challenge <CHALLENGE_ID> --profile opus_v5 --prepare-only

# Step B (ONE counted server attempt): only with the user's explicit approval for that attempt, from a local terminal
python source/gridnav/run_challenge.py --challenge <CHALLENGE_ID> --profile opus_v5 --online-approved
```

- **Profiles.** `opus_v5` = `neon_v4` (same map, goal and plan) + in-place L/R/R/L "wiggle" moves instead of a map-only `CHECKIN-noplan` inside the 30-tick photo-confirm window, a tick-bounded confirm window, `map_final_pos_tol = 1.5 cm`, and an SPL-aware exit. The SPL exit checks in at ≤ 5 cm / 0.07 rad with a photo-confirmed goal once the servo has run > 60 ticks or the run passes 0.9·ref/0.95 ticks. `neon_v4` behaviour is unchanged and produced all 8 scored `neon_v4` runs; `opus_v5` has no server runs yet. `opus_v6` = `neon_v4` (same map, goal and plan) + a lattice-hypothesis goal tour: where `neon_v4` would check in on the map alone without a single goal-photo match in the run, it visits goal + 0.4 m·(i, j), matches every frame against the goal photos, corrects strongly contradicted wall slots from live evidence, and re-targets on two agreeing matches (local 41×41 rehearsal: 9/9 vs `neon_v4` 8/9; one server run, `1934e0c44cfd` on 41×41: `10.0/10`, tour not triggered; see [`docs/REHEARSAL_20261209.md`](../docs/REHEARSAL_20261209.md)). Other profiles: `neon | neon_v2 | neon_v3` (history), `v1 | v1p | v1t | v2` (midterm).
- **`--size auto|N`.** The default `auto` builds at 51, tests candidate odd sizes `21..49` directly on the full canvas (`build_map.infer_size`), and picks the smallest size whose observed outer border is ≥ 95 % wall (≥ max(8, 20 %) observed) with ≤ 2 known cells outside (spawn is always maze cell (13, 1)). It logs `auto size: ... -> maze size SxS`. `--size N` is an explicit override. The same flag works on `build_map.py`, `sim_dry.py` and `run_local_grid.py`.
- **Offline is the default.** `--prepare-only` and `--online-approved` cannot be combined. The online run is refused, before any session opens, if a hard map-quality check fails (`--allow-bad-map` overrides). In `quality.py`, when RootSIFT visually refines the goal (`refined=True`, `vis_inliers ≥ 40`, `vis_shift_cm < 2.0`), `goal_cost ∈ (1.0, 2.5]` (if `margin ≥ 1.2`) or geometric `goal_margin < 1.2` (if `goal_cost ≤ 1.0`) is downgraded from hard FAIL to WARN; unverified goals remain hard FAIL.
- **Cache.** `cache/<CHALLENGE_ID>/` is keyed on the build parameters (size mode, passes, clean) and the sha256 of `target.jpg` and each `data_info.json`. A mismatch triggers a rebuild, and the old map is kept as `gridnav-map.stale.npz`. The map is published only after the goal is found.
- **Live robustness.** Exceptions in `agent.act()` are logged to `act-errors.txt` and retried. The trace is always saved. After an online run `records.py` writes `run-summary.json`, and `best-run.json` only if the score improved.
- **Approval.** `--online-approved` starts a **counted** attempt and checks in on arrival. Never script it or run it unattended: the team requires explicit approval before every scored run.

### 3. Reproduce Benchmarks Locally
```bash
make bench-approaches   # VLAD baseline vs VisualMap vs gridnav neon vs gridnav neon_v4
make bench-crn          # 48-ep/profile Paired CRN across T0-T2 (neon_v3, neon_v4, opus_v5; deterministic seeds)
make bench-rgb          # 4-maze unseen-RGB gauntlet with known occupancy (neon_v3, neon_v4, opus_v5)
```
