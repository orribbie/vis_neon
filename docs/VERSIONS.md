[← Back to Main Report (`neon_v6`)](../README.md) · [Archived Versions](../archived_versions/README.md)

# Version Evolution (`v1 → v6`)

Repository: [`https://github.com/orribbie/vis_neon`](https://github.com/orribbie/vis_neon).  
Versions **`v1`–`v4`**, **`neon_v5.5`** (`opus_v8a`), and **`neon_v6`** (`opus_v8`), along with intermediate ablation profiles (`v1`, `v1p`, `v1t`, `v2`, `opus_v5`, `opus_v6`, `opus_v7`), share the modular package [`source/gridnav/`](../source/gridnav/) on `main` and are selectable via `--profile <neon|neon_v2|neon_v3|neon_v4|neon_v5.5|neon_v6>` in [`PROFILES` (`source/gridnav/agent.py#L44-L210`)](../source/gridnav/agent.py#L44-L210). The separate subpixel **`neon_v5`** controller used for Final Attempt #2 is preserved on branch [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip) (`5d7e781`) and documented in [`archived_versions/v5_neon_v5/README.md`](../archived_versions/v5_neon_v5/README.md).

## Final Challenge `8869523a7415` — Three-Attempt Nomenclature (`41×41`)

| Attempt | Report Name | Session ID | Code Location | Score | SPL | Steps | Distance | Heading | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| **#1** | `neon_v4` | `ebd92e8dfadf` | `main` ([`v4_neon_v4`](../archived_versions/v4_neon_v4/README.md)) | `10.0/10` | `1.000` | `580` | `40.92 mm` | `1.20°` | DVO corridor local minimum |
| **#2** | `neon_v5` | `de7781b5b449` | Branch [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip) ([`v5_neon_v5`](../archived_versions/v5_neon_v5/README.md)) | `10.0/10` | `1.000` | `807` | `3.59 mm` | `0.40°` | Subpixel edges + `direct_se2_vo_v5` + `pnp_se2_target` |
| **#3\*** | **`neon_v6`** | **`30f7986ee19c*`** | `main` ([`README.md`](../README.md)) | **`10.0/10`** | **`1.000`** | **`698`** | **`3.18 mm`** | `1.34°` | Selected best · dev alias `opus_v8` · `9.15 s` think · Rank `#6/20` |

![Distinct Approaches, 5-Tick VO Paradigms, and Live 51x51 Evolution](assets/report_fig2_approaches_and_evolution.png)

---

## Side-by-Side Architecture & Capability Matrix (`v1–v4` Baseline Evolution)

| Capability | **v1 (`neon`)** | **v2 (`neon_v2`)** | **v3 (`neon_v3`)** | **v4 (`neon_v4`)** |
|---|---|---|---|---|
| **Profile Link** | [`agent.py#L70-L75`](../source/gridnav/agent.py#L70-L75) | [`agent.py#L80-L89`](../source/gridnav/agent.py#L80-L89) | [`agent.py#L93-L102`](../source/gridnav/agent.py#L93-L102) | [`agent.py#L107-L119`](../source/gridnav/agent.py#L107-L119) |
| **Per-Version README** | [`v1_neon`](../archived_versions/v1_neon/README.md) | [`v2_neon_v2`](../archived_versions/v2_neon_v2/README.md) | [`v3_neon_v3`](../archived_versions/v3_neon_v3/README.md) | [`v4_neon_v4`](../archived_versions/v4_neon_v4/README.md) |
| **Perception (`observe.py`)** | `float64` full-frame (`4.65 ms`) | `float64` full-frame (`4.65 ms`) | `float64` full-frame (`4.65 ms`) | **`float32` horizon-sliced (`0.57 ms`, `8.2×`)** |
| **Wall Normals (`_orient`)** | Python loop (`5.87 ms`) | Python loop (`5.87 ms`) | Python loop (`5.87 ms`) | **Closed-form vectorized 2×2 PCA (`0.15 ms`, `40.3×`)** |
| **5-Tick Offline VO** | Legacy ORB (`8.5%` outliers) | Legacy ORB (`8.5%` outliers) | **`DVO-SE2` (`100%` cov, `0%` out, `0.56 cm`)** | **`DVO-SE2` (`100%` cov, `0%` out, `0.56 cm`)** |
| **Offline drift handling** | Pairwise prefix trim | Pairwise prefix trim | Pairwise prefix trim | Pairwise prefix trim |
| **Target Localization** | 360° raycast depth only | 360° raycast depth only | 360° raycast depth only | **Raycast + RootSIFT refinement** (moved goal `0.37–1.00 cm` on the 4 grids; never re-ranked) |
| **Global Planner** | Python weighted A\* (`eps=1.08`) | Python ESDF A\* (`eps=1.08/1.25`) | **C99 exact ESDF A\* (`eps=1.00`, `35×`)** | **C99 exact ESDF A\* (`eps=1.00`, `35×`)** |
| **Corridor Centering** | Hard `10 cm` clearance only | Soft ESDF (`clr_pref=0.135`, `w=35`) + `_ct_steer` | Soft ESDF (`clr_pref=0.135`, `w=35`), no `_ct_steer` | Soft ESDF (`clr_pref=0.135`, `w=35`), no `_ct_steer` |
| **Online Wall Verify** | On (`default` range) | On (`default` range) | **Early-fork `verify_range=1.85 m`** | **Early-fork `verify_range=1.85 m`** |
| **Final-Approach Docking** | Python A\* (`aim_yaw=0.030`) | Python A\* (`aim_yaw=0.030`) | C99 A\* (`aim_yaw=0.024` — `< TURN/2` bug) | **C99 5 mm `micro_dock_c` + `TURN/2` yaw floor (`0.032`)** |
| **Visual Goal Servo** | RootSIFT + 7-frame median | Error-weighted RootSIFT + median | **Cross-height `DVO-SE2` (`dz=+0.048 m`) + median** | **`DVO-SE2` + 3-DOF Kalman filter + hysteresis** |
| **Kidnapped Recovery** | None | None | None | **Dormant 360° `_global_recover()` (`0 ms` healthy)** |

---

## Live 4-Grid Aggregate Comparison (`21×21`, `31×31`, `41×41`, `51×51`)

| Metric (Across All 4 Live Challenges) | **v1 (`neon`, fixed)** | **v2 (`neon_v2`, latest)** | **v3 (`neon_v3`)** | **v4 (`neon_v4`)** |
|---|---:|---:|---:|---:|
| **Live Score** | `4/4` (`40/40`) | `4/4` (`40/40`) | `4/4` (`40/40`) | **`4/4` (`40/40`)** |
| **SPL** | `1.000` | `1.000` | `1.000` | **`1.000`** |
| **Combined Steps (4 grids)** | `2,008` | `2,077` | `1,975` | **`1,948`** |
| **Combined Think Time (4 grids)** | `54.68 s` | `65.95 s` | `58.28 s` | **`17.78 s`** (`3.3×` faster) |
| **Worst Peak Tick Latency** | `1,642 ms` | `2,287 ms` | `303 ms` | **`190 ms`** |
| **`51×51` Approach Ticks** | `53` | `55` | `138` | **`58`** |
| **`51×51` Arrival Dist / Heading** | `1.52 cm / 0.53°` | `0.77–1.38 cm` | **`0.51 cm / 0.08°`** | `0.93 cm / 0.64°` |
| **`CHECKIN-noplan` Events (4 grids)** | `0` *(1 pre-fix)* | `1` (`51×51` Run 2) | `1` (`41×41`) | **`0`** |
| **Rejected Localizations** | `0` *(65 pre-fix)* | `0` | `0` | **`0`** |

`neon_v4` was re-run on all 4 grids on 2026-12-02 with source byte-identical to release `e1ffeb2` (`476a82f50386` 325 steps, `ebb9c4ac3c6e` 701, `2cb27080c505` 424, `7426735b0d2a` 545; all `10.0/10`, SPL `1.000`) — **8/8** on the pre-final practice sweep, plus `cd55debb929c` (`41×41` practice, `11.20 mm`) and `ebd92e8dfadf` (Final #1, `40.92 mm`) on 2026-12-09 (**10/10** total `neon_v4` server runs at `10.0/10`); see [`RESULTS.md`](RESULTS.md).

> [!NOTE]
> `source/gridnav/pgo.py` (an SE(2) pose-graph optimizer with GNC/DCS weights) is an **unused legacy prototype**. No profile or module imports it, so it plays no part in `v1–v6`. For the full index of alternative and unused dev methods (`source/vlad.py`, `source/visual_map.py`, `source/gridnav/complete_map.py`, `source/rl/*`), see [`README.md`](../archived_versions/README.md#alternative-paradigms--unused-prototypes) and [`CODE_MAP.md`](CODE_MAP.md).

---

## Why Each Iteration Happened

1. **`v1 → v2`:** Added ESDF soft wall centering (`clr_pref=0.135 m`) and error-weighted servoing to increase safety clearance and docking precision. Learned that `_ct_steer` caused corridor chatter and pure-Python weighted A\* remained latency-bound (`0.5–2.3 s` spikes).
2. **`v2 → v3`:** Compiled exact continuous-action A\* to C99 (`astar_c.c`), dropped `_ct_steer`, added `1.85 m` early-fork wall verification, and replaced sparse ORB/RootSIFT with **Cross-Height `DVO-SE2`** (`dz = +0.048 m`). Peak latency plummeted `7.5×` and `51×51` docking hit `0.51 cm / 0.08°`.
3. **`v3 → v4`:** Discovered two subtle root causes—(a) setting `aim_yaw_tol = 0.024 < TURN/2 = 0.030 rad` made 20% of headings unreachable (`CHECKIN-noplan`), and (b) sliding-median replan churn caused `138` approach ticks on `51×51`—plus noticed `11.4 ms/tick` spent in unvectorized Python perception/EKF. `v4` resolved all three while adding offline Joint Vis-Geo target localization and dormant 360° kidnapped-robot recovery.


---

## `neon_v5` — Final Attempt #2 (2026-12-09, branch `neon_v5-wip`)

Full write-up: [`archived_versions/v5_neon_v5/README.md`](../archived_versions/v5_neon_v5/README.md) · Source branch: [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip) (commit `5d7e781`, branched from `e1ffeb2`).

Developed independently of `neon_v5.5`/`neon_v6` after Final Attempt #1 (`40.92 mm`), `neon_v5` replaces integer wall-edge extraction and unbucketed `direct_se2_vo` with:
- 50%-alpha subpixel wall edges (`observe.py : extract_subpixel()`, exact `dz = 0.050 m`),
- wall half-thickness (`G.WALL_HALF`) and vertical wall-end edge tracking (`track.py : scan_edges`, `edge_map_residuals`),
- 3-level center-aligned, 8-bucket `direct_se2_vo_v5` gated by `zncc ≥ 0.72` and `inl15 ≥ 0.65` (`vo_v2.py`),
- zero-seed planar SE(2) RootSIFT PnP (`vo_v2.py : pnp_se2_target`) for recovery and pre-`CHECKIN` cross-check,
- view-switch Kalman reset, cone-gated tiered relaxation (`5.5 → 10 → 18 mm`, `spl_guard_ticks = 40`), and `3 mm` C99 micro-docking.

Server: `41×41` practice dev check `39892da3affe` **`4.41 mm`** (`456` steps, `0.75°`, `3.89 s` think); Final Attempt #2 `de7781b5b449` **`3.59 mm`** (`807` steps, `0.40°`, server record only). Kept on branch `neon_v5-wip` so `main` stays strictly on the selected `neon_v6` engine.

---

## `neon_v5.5` and `neon_v6` (2026-12-09, on `main`)

Full `neon_v6` write-up: [Main Report (`README.md`)](../README.md) · Dev ablations & dropped ideas: [`archived_versions/v5_5_dev_ablation/README.md`](../archived_versions/v5_5_dev_ablation/README.md).  
Both are **distinct from `neon_v5` above**: they keep `neon_v4`'s integer-edge map, goal localization, planner, tracker, and `direct_se2_vo`, and change only how the robot decides it has arrived. Definitions: [`PROFILES["neon_v6"]`](../source/gridnav/agent.py#L191-L197) and [`PROFILES["neon_v5.5"]`](../source/gridnav/agent.py#L205-L207). Development names `opus_v8` / `opus_v8a` remain as aliases at [`L209-L210`](../source/gridnav/agent.py#L209-L210) (intermediate dev presets `opus_v5` at [`L136`](../source/gridnav/agent.py#L136), `opus_v6` at [`L153`](../source/gridnav/agent.py#L153), and `opus_v7` at [`L172`](../source/gridnav/agent.py#L172)).

| Step | Profile | Change | Local median arrival (27 paired runs) |
|---|---|---|---:|
| baseline | `neon_v4` (as `opus_v6`) | DVO-SE2 servo; checks in at 8.5 mm, 18 mm after 16 photo ticks | 7.83 mm |
| 1 | `opus_v7` | check in only when DVO and RootSIFT agree (1 cm / 2°); stepped 5 → 7 → 10 mm tolerance; relax at 85% of the reference | 5.29 mm |
| 2 | `neon_v5.5` | on disagreement restart DVO from RootSIFT and keep the lower RMSE; fine docking under 12 mm with exact in-place turns (nudges, re-rolls), 1.0 → 1.5 → 2.5 mm | 2.01 mm |
| 3 | `neon_v6` | 360° four-photo calibration when ≥ 220 ticks remain; single corrective step for along-axis errors ≥ 15 mm; retry after a no-room exit; relax at 90%, fine docking until 95% of the reference | 1.37 mm |

Tried and dropped (local medians): fixed 5 mm target without stages (one bad tail), choosing moves by predicted outcome (2.15 mm), stricter fine-docking entry/exit 8/12 mm (2.64 mm), calibration without a tick budget (2.35 mm), a last-resort check-in at 97% of the reference (checked in 2–4 cm off where the map's reference was too short).

Server: `neon_v5.5` (`opus_v8a`, no calibration) 0.81 / 1.02 mm (41×41), 0.89 mm (51×51); `neon_v6` (`opus_v8`, selected final pipeline) 4.32 mm (21×21), 1.69 mm (31×31), 0.87 / 0.72 mm (41×41), 0.44 mm (51×51), and Final Attempt #3 `30f7986ee19c*` **3.18 mm** (`0.003185 m`, `698` steps, `1.34°`, `9.15 s` think, Rank `#6/20`). On 21×21, 31×31, and Final Attempt #3 the route left fewer than `220` ticks before the relax point, so the calibration spin was skipped.
