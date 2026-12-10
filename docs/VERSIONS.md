# Version Evolution (`v1 → v6`)

All four versions of **`neon_vis`** share the same clean, modular package ([`source/gridnav/`](../source/gridnav/)) and are selectable at runtime via `--profile <neon|neon_v2|neon_v3|neon_v4>` defined in [`PROFILES` (`source/gridnav/agent.py#L44-L138`)](../source/gridnav/agent.py#L44-L138).

![Distinct Approaches, 5-Tick VO Paradigms, and Live 51x51 Evolution](assets/report_fig2_approaches_and_evolution.png)

---

## Side-by-Side Architecture & Capability Matrix

| Capability | **v1 (`neon`)** | **v2 (`neon_v2`)** | **v3 (`neon_v3`)** | **v4 (`neon_v4`)** |
|---|---|---|---|---|
| **Profile Link** | [`agent.py#L70-L75`](../source/gridnav/agent.py#L70-L75) | [`agent.py#L80-L89`](../source/gridnav/agent.py#L80-L89) | [`agent.py#L93-L102`](../source/gridnav/agent.py#L93-L102) | [`agent.py#L107-L119`](../source/gridnav/agent.py#L107-L119) |
| **Per-Version README** | [`v1_neon`](../versions/v1_neon/README.md) | [`v2_neon_v2`](../versions/v2_neon_v2/README.md) | [`v3_neon_v3`](../versions/v3_neon_v3/README.md) | [`v4_neon_v4`](../versions/v4_neon_v4/README.md) |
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

`neon_v4` was re-run on all 4 grids on 2026-12-02 with source byte-identical to release `e1ffeb2` (`476a82f50386` 325 steps, `ebb9c4ac3c6e` 701, `2cb27080c505` 424, `7426735b0d2a` 545; all `10.0/10`, SPL `1.000`). That makes **8/8** `neon_v4` server runs at `10.0/10`; see [`RESULTS.md`](RESULTS.md).

> [!NOTE]
> `source/gridnav/pgo.py` (an SE(2) pose-graph optimizer with GNC/DCS weights) is an **unused legacy prototype**. No profile or module imports it, so it plays no part in v1–v4.

---

## Why Each Iteration Happened

1. **`v1 → v2`:** Added ESDF soft wall centering (`clr_pref=0.135 m`) and error-weighted servoing to increase safety clearance and docking precision. Learned that `_ct_steer` caused corridor chatter and pure-Python weighted A\* remained latency-bound (`0.5–2.3 s` spikes).
2. **`v2 → v3`:** Compiled exact continuous-action A\* to C99 (`astar_c.c`), dropped `_ct_steer`, added `1.85 m` early-fork wall verification, and replaced sparse ORB/RootSIFT with **Cross-Height `DVO-SE2`** (`dz = +0.048 m`). Peak latency plummeted `7.5×` and `51×51` docking hit `0.51 cm / 0.08°`.
3. **`v3 → v4`:** Discovered two subtle root causes—(a) setting `aim_yaw_tol = 0.024 < TURN/2 = 0.030 rad` made 20% of headings unreachable (`CHECKIN-noplan`), and (b) sliding-median replan churn caused `138` approach ticks on `51×51`—plus noticed `11.4 ms/tick` spent in unvectorized Python perception/EKF. `v4` resolved all three while adding offline Joint Vis-Geo target localization and dormant 360° kidnapped-robot recovery.


---

## `neon_v5.5` and `neon_v6` (2026-12-09)

Both keep `neon_v4`'s map, goal localization, planner and tracker, and change only how the robot decides it has arrived. Definitions: [`PROFILES["neon_v6"]`](../source/gridnav/agent.py#L191) and [`PROFILES["neon_v5.5"]`](../source/gridnav/agent.py#L205). Development names `opus_v8` / `opus_v8a` remain as aliases.

| Step | Profile | Change | Local median arrival (27 paired runs) |
|---|---|---|---:|
| baseline | `neon_v4` (as `opus_v6`) | DVO-SE2 servo; checks in at 8.5 mm, 18 mm after 16 photo ticks | 7.83 mm |
| 1 | `opus_v7` | check in only when DVO and RootSIFT agree (1 cm / 2°); stepped 5 → 7 → 10 mm tolerance; relax at 85% of the reference | 5.29 mm |
| 2 | `neon_v5.5` | on disagreement restart DVO from RootSIFT and keep the lower RMSE; fine docking under 12 mm with exact in-place turns (nudges, re-rolls), 1.0 → 1.5 → 2.5 mm | 2.01 mm |
| 3 | `neon_v6` | 360° four-photo calibration when ≥ 220 ticks remain; single corrective step for along-axis errors ≥ 15 mm; retry after a no-room exit; relax at 90%, fine docking until 95% of the reference | 1.37 mm |

Tried and dropped (local medians): fixed 5 mm target without stages (one bad tail), choosing moves by predicted outcome (2.15 mm), stricter fine-docking entry/exit 8/12 mm (2.64 mm), calibration without a tick budget (2.35 mm), a last-resort check-in at 97% of the reference (checked in 2–4 cm off where the map's reference was too short).

Server: `neon_v5.5` 0.81 / 1.02 mm (41×41), 0.89 mm (51×51); `neon_v6` 4.32 mm (21×21), 1.69 mm (31×31), 0.87 / 0.72 mm (41×41), 0.44 mm (51×51), and final attempt #3 3.18 mm. On 21×21 and 31×31 the route left too few ticks for the calibration spin.
