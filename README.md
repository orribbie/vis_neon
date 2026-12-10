# `vis_neon`: monocular visual navigation with millimetre photo docking

Repository: [`https://github.com/orribbie/vis_neon`](https://github.com/orribbie/vis_neon) *(earlier release tag `v4.0-neon-v4` / `neon_vis`)*.

Code for the NYU ROB-GY 6203 Robot Perception visual navigation challenge (Team `neer`). From unposed exploration video, four goal photos and discrete actions (no ground-truth pose, no learned weights), the agent builds a metric map of the maze, finds the goal, drives there and checks in.

The selected final pipeline is **`neon_v6`**. On the final challenge (`8869523a7415`, 41×41) it scored **10/10 with SPL 1.000, arriving 3.18 mm (`0.003185 m`) from the goal** (`698` steps, `1.34°`, `9.15 s` think, **Rank #6/20**), against `40.92 mm` for `neon_v4` (`12.85×` closer) and `3.59 mm` for `neon_v5`. On the four practice mazes it arrived `0.44–4.32 mm` from the goal, closest of all our versions on each (`21×21: 4.32 mm`, `31×31: 1.69 mm`, `41×41: 0.72 mm`, `51×51: 0.44 mm`); in 27 paired local runs with ground truth its median arrival was `1.37 mm` (`neon_v4`: `7.83 mm`).

### Final Challenge Nomenclature (`8869523a7415`, 41×41, 3/3 attempts)

| Attempt | Report Name | Session ID | Source / Notes | Server Result |
|---|---|---|---|---|
| **#1** | `neon_v4` | `ebd92e8dfadf` | `PROFILES["neon_v4"]` on `main` ([`versions/v4_neon_v4`](versions/v4_neon_v4/README.md)) | `10.0/10`, `SPL 1.000`, `580` steps, `40.92 mm`, `1.20°` |
| **#2** | `neon_v5` | `de7781b5b449` | Preserved on branch [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip) (`5d7e781`); summary in [`versions/v5_neon_v5`](versions/v5_neon_v5/README.md) | `10.0/10`, `SPL 1.000`, `807` steps, `3.59 mm`, `0.40°` |
| **#3 (selected\*)** | **`neon_v6`** | **`30f7986ee19c*`** | `PROFILES["neon_v6"]` on `main`, executed under dev alias `opus_v8` (byte-identical) ([`versions/v6_neon_v6`](versions/v6_neon_v6/README.md)) | **`10.0/10`, `SPL 1.000`, `698` steps, `3.18 mm`, `1.34°`, `9.15 s` think · Rank #6/20** |

![Final challenge: the three attempts](docs/assets/neon_v6/fig_final_attempts.png)

| | |
|---|---|
| [How `neon_v6` works](#the-best-method-neon_v6) | flow diagram and the four additions over `neon_v4` |
| [Results](#results) | final challenge, practice server runs (39-run ledger in [docs/RESULTS.md](docs/RESULTS.md)), local paired test |
| [Failure analysis](#failure-analysis) | what limited each final attempt, with evidence |
| [Version history](#version-history) | `v1` to `v6` ([`docs/VERSIONS.md`](docs/VERSIONS.md)); archived v1–v4 README in [docs/README_v1_v4.md](docs/README_v1_v4.md) |
| [Additional dev & practice methods](#additional-dev-and-practice-grid-methods) | VLAD baseline, topological `VisualMap`, intermediate `opus_v5`–`v7` / `neon_v5.5` ablations, and unused prototypes |
| [Reproduce](#reproduce) | build, prepare, run, local tests, figures |
| [Code map](#code-map) and [references](#references) | where each function lives ([docs/CODE_MAP.md](docs/CODE_MAP.md)), and what it builds on |

---

## The best method: `neon_v6`

![neon_v6 pipeline](docs/assets/neon_v6/fig_flow_neon_v6.png)

```mermaid
flowchart LR
  subgraph Offline["Offline, once per challenge (no session)"]
    A[Exploration data<br/>frames + actions] --> B[Lattice SLAM map<br/>wall-edge depth, EKF, slip-trimmed]
    B --> C[Goal localization<br/>depth raycast + RootSIFT refine]
    C --> D[C99 A* plan<br/>+ map quality gate]
  end
  subgraph Online["Online, every tick"]
    E[Perceive + localize<br/>320-ray depth scan, EKF] --> F[Follow / replan<br/>local repair, 5 mm micro-dock]
    F --> G[Photo approach &lt; 40 cm<br/>DVO + RootSIFT agreement,<br/>DVO restart on conflict]
    G --> H[Fine docking &lt; 12 mm<br/>4-photo calibration, nudges,<br/>re-rolls, corrective steps]
    H --> I[Check-in<br/>verified estimate &le; 1 mm]
  end
  D --> E
  style G fill:#e9f1fb,stroke:#257de0
  style H fill:#e9f1fb,stroke:#257de0
  style I fill:#e9f1fb,stroke:#257de0
```

`neon_v6` keeps `neon_v4`'s map, goal localization, planner and tracker unchanged (grey boxes) and replaces how the robot decides it has arrived (blue boxes). The changes are in [`source/gridnav/agent.py`](source/gridnav/agent.py), profile [`PROFILES["neon_v6"]`](source/gridnav/agent.py#L191).

### 1. Two photo estimators must agree before a check-in

Near the goal the agent compares the camera image with the four goal photos in two independent ways: whole-image alignment (DVO-SE2, [`_goal_relative_dvo`](source/gridnav/agent.py#L540)) and feature matching (RootSIFT with a two-point RANSAC rigid fit, [`_goal_relative_sift`](source/gridnav/agent.py#L641)). `neon_v4` trusted DVO alone. Re-scored against the server's own measurement on the 12 server runs that saved their check-in frame, DVO was the more precise of the two (median 0.8 mm) but occasionally far off (worst 60 mm), while RootSIFT never missed by more than 4 mm. `neon_v6` only checks in on an estimate both agree on (within 1 cm and 2°) ([`_consensus`](source/gridnav/agent.py#L610)).

![DVO vs RootSIFT against the server](docs/assets/neon_v6/fig_estimator_vs_server.png)

### 2. On a disagreement, DVO is restarted from RootSIFT's estimate

DVO starts its search from the tracked pose. When the tracker drifts along a corridor, DVO can settle on a nearby wrong answer. On disagreement `neon_v6` runs DVO again from RootSIFT's estimate and keeps the solution with the lower photometric RMSE. On final attempt #1's last frames the restart gives 3.96 cm where the server measured 4.09 cm; `neon_v4`'s DVO said 1.47 cm. In local runs where RootSIFT was the wrong one, the restart converges back to the original DVO answer.

![Attempt #1 estimates](docs/assets/neon_v6/fig_attempt1_estimates.png)

### 3. Fine docking with exact in-place turns

Measured in the simulator, an in-place turn moves the robot 0 mm and turns 3.44° ± 0.06°, while a step moves 30 mm ± 3 mm. Once a verified estimate is within 12 mm, [`_fine_dock`](source/gridnav/agent.py#L1634) stops re-planning and uses short sequences built from that: a sideways nudge (turn k steps, step, turn back, step back) shifts the robot 30·sin(0.06k) ≈ 1.8k mm sideways to within about 0.2 mm; a forward/back pair re-rolls the along-axis position; a single step corrects an along-axis error over 15 mm. It checks in at 1.0 mm, loosening to 1.5, 2.5 and 4 mm as fine-docking ticks pass.

### 4. A 360° four-photo calibration, when the tick budget allows

Most of the remaining estimate error is a fixed offset that depends on the goal scene. Turning in place costs no position, so on entering fine docking the robot turns a full circle (105 ticks), measures against all four goal photos, and subtracts the difference between the front photo and the median of the four. In 23 local runs with ground truth this halved the offset (median 1.63 to 0.76 mm). It only runs if at least 220 ticks remain before the tick-budget relax point, so SPL stays 1.0.

![Calibration accuracy](docs/assets/neon_v6/fig_calibration.png)

**Tick budget.** All tolerances relax only at 90% of the reference route (the server's reference on the final was 944 ticks, which matches ours), and fine docking stops by 95%, so a run finishes within the reference and keeps SPL at 1.0.

---

## Results

### Final challenge `8869523a7415` (41×41, 3 attempts per team)

| Attempt | Pipeline | Session | Score | SPL | Steps | Distance | Heading |
|---|---|---|---:|---:|---:|---:|---:|
| #1 | `neon_v4` | `ebd92e8dfadf` | 10/10 | 1.000 | 580 | 40.92 mm | 1.20° |
| #2 | `neon_v5` ([summary](versions/v5_neon_v5/README.md)) | `de7781b5b449` | 10/10 | 1.000 | 807 | 3.59 mm | 0.40° |
| **#3 (selected)** | **`neon_v6`** ([summary](versions/v6_neon_v6/README.md)) | **`30f7986ee19c*`** | **10/10** | **1.000** | **698** | **3.18 mm** | **1.34°** |

Attempt #2 used `neon_v5` (subpixel wall edges, `direct_se2_vo_v5`, and zero-seed `pnp_se2_target`); its full source is preserved on branch [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip) (`5d7e781`) and summarized in [versions/v5_neon_v5/README.md](versions/v5_neon_v5/README.md) (only its server record is in `results/live_runs_summary.json`). Attempt #3 (`30f7986ee19c*`, `job_id: eb4265e0-e193-4fce-9984-b8e44e235064`, raw `distance_m = 0.0031845 m`, rounded `0.003185 m` in the ledger, `9.15 s` think time) ran under dev alias `opus_v8`, which maps directly to `PROFILES["neon_v6"]`. Teams are ranked by points, then SPL, then arrival distance; #3 placed **Rank #6 of 20** on the final leaderboard (6th of 13 at submission time; positions 1–5 then: 0.12, 0.56, 0.58, 1.55 and 2.75 mm).

![Final map and the driven path of attempt #3](docs/assets/neon_v6/fig_final_map_path.png)

### Practice challenges (server runs)

![Practice server runs](docs/assets/neon_v6/fig_practice_server.png)

| Pipeline | Runs | 10/10 | Median distance | Range |
|---|---:|---:|---:|---|
| `neon_v1` | 5 | 4 | 10.2 mm | 3.4–15.2 mm, one 0/10 (goal 0.4 m off) |
| `neon_v4` | 9 | 9 | 8.5 mm | 6.5–11.6 mm |
| `neon_v5.5` | 3 | 3 | 0.89 mm | 0.81–1.02 mm |
| **`neon_v6`** | **5** | **5** | **0.87 mm** | **0.44–4.32 mm (one run per maze, two on 41×41)** |

On the 21×21 and 31×31 mazes the route left too few ticks for the calibration spin, so those two runs docked uncalibrated (4.32 and 1.69 mm). Every run is in [results/live_runs_summary.json](results/live_runs_summary.json) (39 rows) and checked against the raw server records by [results/verify_ledger.py](results/verify_ledger.py); per-run tables are in [docs/RESULTS.md](docs/RESULTS.md).

### Local paired test with ground truth

The same 9 unseen 41×41 mazes × 3 motion-noise seeds, rebuilt from scratch by [run_local_rehearsal.py](source/gridnav/run_local_rehearsal.py), with every profile driving the same maze under the same noise.

![Local paired test](docs/assets/neon_v6/fig_local_cdf.png)

| Profile | Runs | Median | 90th pct. | Under 1 mm | Under 2.8 mm | Mean ticks |
|---|---:|---:|---:|---:|---:|---:|
| `neon_v4` baseline (as `opus_v6`) | 27 | 7.83 mm | 15.03 mm | 0% | 4% | 693 |
| + photo agreement (`opus_v7`) | 27 | 5.29 mm | 9.47 mm | 4% | 15% | 740 |
| + DVO restart, fine docking (`neon_v5.5`) | 27 | 2.01 mm | 6.76 mm | 7% | 70% | 761 |
| **+ calibration, corrective steps (`neon_v6`)** | **27** | **1.37 mm** | **5.01 mm** | **33%** | **78%** | **814** |

`opus_v6` is `neon_v4` plus a goal-photo tour that only triggers on a wrong map (one of the nine mazes); on the other eight it drives identically to `neon_v4`.

---

## Failure analysis

**Attempt #1 (`neon_v4`, 40.9 mm): a stuck DVO estimate.** Facing the goal heading, the front goal photo looks down a long corridor, where moving along the corridor barely changes the image. With the tracker drifted, DVO settled on a nearby wrong answer: at tick 579 it put the robot 1.9 cm in front of the goal, so the robot stepped back 3 cm and checked in 4.09 cm away. RootSIFT on the same frame read 4.16 cm. Fix: parts 1 and 2 of `neon_v6`.

**Attempt #3 (`neon_v6`, 3.18 mm): calibration skipped by about 11 ticks.** RootSIFT matched poorly at this goal, so fine docking only started at tick 641. Calibration needs 220 ticks before the relax point (850), so the cut-off was tick 630 and the run docked on the uncalibrated estimate, which read 0.63 mm against the server's 3.18 mm. In the local tests, `neon_v6` runs that calibrated arrived 1.06 mm from the goal (median of 15) against 2.21 mm for the 12 that could not. Fix: start the calibration during the photo approach, or let it run with less than 220 ticks to spare when the reference route is long.

![Attempt #3 tick budget](docs/assets/neon_v6/fig_attempt3_timeline.png)

---

## Version history

| Version | Profile | What changed | Server result | Notes |
|---|---|---|---|---|
| `neon_v1` | `neon` | wall-edge depth scan, lattice SLAM, weighted A\*, RootSIFT servo | 4/5 at 10/10, median 10.2 mm | [`v1_neon`](versions/v1_neon/README.md) |
| `neon_v2` | `neon_v2` | wall-centring planner, cross-track steering, error-weighted servo | 6/6 | [`v2_neon_v2`](versions/v2_neon_v2/README.md) |
| `neon_v3` | `neon_v3` | C99 exact A\*, cross-height DVO-SE2 servo | 4/4 | [`v3_neon_v3`](versions/v3_neon_v3/README.md) |
| `neon_v4` | `neon_v4` | 5 mm C99 micro-dock, Kalman goal filter, 360° relocalisation, vectorised perception | 9/9 practice at 10/10 (median 8.5 mm); final #1 40.92 mm | [`v4_neon_v4`](versions/v4_neon_v4/README.md) |
| `neon_v5` | `neon_v5` (branch [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip)) | 50%-alpha subpixel edges, `direct_se2_vo_v5`, zero-seed `pnp_se2_target`, 3 mm micro-dock | 41×41 dev 4.41 mm; final #2 3.59 mm | [`v5_neon_v5`](versions/v5_neon_v5/README.md) |
| `neon_v5.5` | `neon_v5.5` (dev alias `opus_v8a`) | photo agreement, DVO restart, 3-stage fine docking (no calibration) | 3/3 practice, 0.81–1.02 mm | [`agent.py#L205`](source/gridnav/agent.py#L205-L207) |
| **`neon_v6`** | **`neon_v6`** (dev alias `opus_v8`) | **+ 4-photo calibration, corrective steps, budget-aware relax** | **5/5 practice 0.44–4.32 mm; final #3 3.18 mm** | [`v6_neon_v6`](versions/v6_neon_v6/README.md) |

The development names `opus_v8` (`neon_v6`) and `opus_v8a` (`neon_v5.5`) remain as aliases in [`source/gridnav/agent.py#L209-L210`](source/gridnav/agent.py#L209-L210) so the run records of 2026-12-09 still resolve. Details: [docs/VERSIONS.md](docs/VERSIONS.md), and the archived v1–v4 write-up in [docs/README_v1_v4.md](docs/README_v1_v4.md).

---

## Additional dev and practice-grid methods

Beyond the selected `neon_v6` final pipeline, this repository preserves all alternative paradigms, intermediate ablations, and unused prototypes explored during development:

| Category | Paths / Symbols | Role & Status |
|---|---|---|
| **Versioned metric controllers (`v1`–`v6`)** | [`versions/v1_neon`](versions/v1_neon/README.md), [`v2_neon_v2`](versions/v2_neon_v2/README.md), [`v3_neon_v3`](versions/v3_neon_v3/README.md), [`v4_neon_v4`](versions/v4_neon_v4/README.md), [`v5_neon_v5`](versions/v5_neon_v5/README.md) (branch [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip), `5d7e781`), [`v6_neon_v6`](versions/v6_neon_v6/README.md) | Full server-tested lineage across `21×21`–`51×51` mazes and Final `8869523a7415`. |
| **Intermediate profiles & aliases** | [`source/gridnav/agent.py#L44-L210`](source/gridnav/agent.py#L44-L210) (`v1`, `v1p`, `v1t`, `v2`, `opus_v5`, `opus_v6`, `opus_v7`, `neon_v5.5` / `opus_v8a`, `opus_v8` → `neon_v6`) | Early midterm presets (`v1`–`v2`), in-place confirm moves (`opus_v5`), lattice goal-photo tour on wrong maps (`opus_v6`), photo agreement + stepped tolerances (`opus_v7`), and uncalibrated fine docking (`neon_v5.5`). |
| **Approach 1 — Course VLAD baseline** | [`source/vlad.py`](source/vlad.py), [`source/baseline_agent.py`](source/baseline_agent.py) | RootSIFT + VLAD global image retrieval baseline benchmarked against `gridnav` (`0/10` on the `31×31` head-to-head; see [docs/RESULTS.md](docs/RESULTS.md#2-three-paradigm-distinct-approach-benchmark-sourcegridnavbenchmark_approachespy)). |
| **Approach 2 — Topological keyframe graph** | [`source/visual_map.py`](source/visual_map.py), [`source/visual_map_refine.py`](source/visual_map_refine.py), [`source/visual_shortcuts.py`](source/visual_shortcuts.py), [`source/autonomous_agent.py`](source/autonomous_agent.py) | Sparse pose-free visual keyframe graph + RootSIFT servo (`0/10` on the `31×31` head-to-head; shares [`source/wall_localization.py`](source/wall_localization.py)). |
| **Legacy / benchmarked VO prototypes** | [`source/gridnav/vo.py`](source/gridnav/vo.py), [`vo_v2.py : features / relative_motion / hybrid_dvo_vo`](source/gridnav/vo_v2.py#L96) | Offline 5-tick VO ablation methods (`ORB`, bucketed ORB/KLT + MSAC, hybrid `ORB+DVO`); not called at runtime by `neon_v6`. |
| **Unused / manual-only map & control prototypes** | [`source/gridnav/pgo.py`](source/gridnav/pgo.py), [`source/gridnav/complete_map.py`](source/gridnav/complete_map.py), [`agent.py : _micro_dock_plan / _mpc_follow`](source/gridnav/agent.py#L982), [`source/my_agent.py`](source/my_agent.py) | **Not called** during scored `neon_v6` runs: unused GNC/DCS SE(2) pose-graph optimizer (`pgo.py`), manual-only VLAD segment map repair (`complete_map.py`), unused MPC/micro-dock helpers, and standalone image-agent draft (`my_agent.py`). |
| **Experimental RL prototype** | [`source/rl/env.py`](source/rl/env.py), [`models.py`](source/rl/models.py), [`train.py`](source/rl/train.py), [`play.py`](source/rl/play.py) | **Not used** in any submission: experimental Gymnasium + `skrl` PPO wrapper on the local simulator. |
| **Benchmark & audit scripts** | [`benchmark_approaches.py`](source/gridnav/benchmark_approaches.py), [`benchmark_neon.py`](source/gridnav/benchmark_neon.py), [`rgb_gauntlet.py`](source/gridnav/rgb_gauntlet.py), [`run_local_grid.py`](source/gridnav/run_local_grid.py), [`run_local_rehearsal.py`](source/gridnav/run_local_rehearsal.py), [`sim_dry.py`](source/gridnav/sim_dry.py) | 3-paradigm comparison, 48-episode CRN stress gauntlet, 4-maze unseen-RGB known-occupancy gauntlet, and local ground-truth rehearsal. |

---

## Reproduce

Requires the `rob-perc` conda environment (Python 3.12, numpy, scipy, opencv, the course `vis_nav_sdk` and `vis_nav_sim`) and `gcc`.

```bash
make            # builds source/gridnav/libastar_c.so (the C99 planner and micro-dock)
```

Put the challenge data in `data/<CHALLENGE_ID>/` (`Client.download_exploration_data`). Offline preparation opens no session and uses no attempt:

```bash
python source/gridnav/run_challenge.py --challenge <CHALLENGE_ID> --profile neon_v6 --prepare-only
```

A scored attempt (one per explicit approval; frames and `run-video.mp4` are saved in the run folder):

```bash
make && python source/gridnav/run_challenge.py --challenge 8869523a7415 --profile neon_v6 --online-approved
```

Replace `8869523a7415` with any `<CHALLENGE_ID>` to run on another challenge.

Local test on a generated maze with ground truth (no network):

```bash
python source/gridnav/run_local_rehearsal.py --seed 505 --motion-seed 2 --profile neon_v4,neon_v6 --frames-every 0 --no-video
```

Figures: `python docs/figures/collect_neon_v6_data.py` (needs the run caches) writes `docs/figures/figure_data/*.json`; `python3 docs/figures/make_neon_v6_figures.py` renders `docs/assets/neon_v6/*.png`. A run video can be re-rendered with `python source/gridnav/make_run_video.py cache/<id>/runs/<run> --stills`.

---

## Code map

| Function | File : function |
|---|---|
| 1 Perception | [`observe.py : extract`](source/gridnav/observe.py#L61) (wall-edge depth scan) |
| 2 Localization | [`track.py : Tracker.update`](source/gridnav/track.py#L361), [`agent.py : _localize`](source/gridnav/agent.py#L788), [`_global_recover`](source/gridnav/agent.py#L827) |
| 3 Environment representation | [`build_map.py : build`](source/gridnav/build_map.py#L428), [`infer_size`](source/gridnav/build_map.py#L717), [`quality.py : assess`](source/gridnav/quality.py#L172) |
| 4 Goal localization | [`target.py : localize_visual`](source/gridnav/target.py#L146), [`localize`](source/gridnav/target.py#L98) |
| 5 Planning and control | [`planner.py : plan_route`](source/gridnav/planner.py#L305), [`micro_dock`](source/gridnav/planner.py#L485), [`agent.py : _replan`](source/gridnav/agent.py#L1233), [`_fine_dock`](source/gridnav/agent.py#L1634) |
| 6 Check-in decision | [`agent.py : act`](source/gridnav/agent.py#L1790), [`_consensus`](source/gridnav/agent.py#L610), [`_goal_relative_dvo`](source/gridnav/agent.py#L540), [`_goal_relative_sift`](source/gridnav/agent.py#L641), [`_servo_update`](source/gridnav/agent.py#L677) |
| Runner, records, video | [`run_challenge.py : main`](source/gridnav/run_challenge.py#L133), [`make_run_video.py : FrameSaver`](source/gridnav/make_run_video.py#L61), [`render`](source/gridnav/make_run_video.py#L450) |
| Local tests | [`run_local_rehearsal.py`](source/gridnav/run_local_rehearsal.py#L35), [`sim_dry.py`](source/gridnav/sim_dry.py) |

The full function-by-function map is [docs/CODE_MAP.md](docs/CODE_MAP.md).

---

## References

1. D. G. Lowe, "Distinctive image features from scale-invariant keypoints," *IJCV* 60(2), 2004. SIFT features and the ratio test (functions 4, 6).
2. R. Arandjelović and A. Zisserman, "Three things everyone should know to improve object retrieval," *CVPR* 2012. RootSIFT (functions 4, 6).
3. M. A. Fischler and R. C. Bolles, "Random sample consensus," *Comm. ACM* 24(6), 1981. RANSAC for the RootSIFT rigid fit (function 6).
4. S. Umeyama, "Least-squares estimation of transformation parameters between two point patterns," *IEEE TPAMI* 13(4), 1991. Weighted rigid refit (function 6).
5. B. D. Lucas and T. Kanade, "An iterative image registration technique with an application to stereo vision," *IJCAI* 1981; J. Engel, V. Koltun and D. Cremers, "Direct sparse odometry," *IEEE TPAMI* 40(3), 2018. Direct photometric alignment behind DVO-SE2 (functions 3, 6).
6. P. J. Huber, "Robust estimation of a location parameter," *Ann. Math. Stat.* 35(1), 1964. Huber weights in scan matching and DVO (functions 2, 6).
7. S. Thrun, W. Burgard and D. Fox, *Probabilistic Robotics*, MIT Press, 2005. EKF localization and log-odds occupancy mapping (functions 2, 3).
8. P. E. Hart, N. J. Nilsson and B. Raphael, "A formal basis for the heuristic determination of minimum cost paths," *IEEE TSSC* 4(2), 1968. A* planning (function 5).
9. G. Bradski, "The OpenCV library," *Dr. Dobb's Journal*, 2000. Image processing and SIFT (functions 1, 4, 6).
10. Course `vis_nav_sdk` and `vis_nav_sim` (NYU ROB-GY 6203, 2026). Server client and the local simulator used for ground-truth tests.

---

## Credits and AI tools

`neon_v1`–`neon_v4` and `neon_v5` (preserved on branch [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip)) were developed with the Antigravity AI assistant, as declared in the team's earlier report. `neon_v5.5`, `neon_v6`, the map-build and quality-gate fixes on `main`, the run-video recorder, the local ground-truth test harness, the figures and the `neon_v6` documentation were developed with Claude (Claude Code), and repository packaging/version-doc unification for `vis_neon` with Antigravity. All server runs were made by the team with explicit approval for each attempt.
