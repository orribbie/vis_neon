[← Main Report (`neon_v6`)](../../README.md) · [All Archived Versions](../README.md)

# Intermediate Dev Ablations (`opus_v5`–`opus_v7` & `neon_v5.5` / `opus_v8a`)

**Profile definitions on `main`:** [`source/gridnav/agent.py#L136-L210`](../../source/gridnav/agent.py#L136-L210)

These intermediate profiles trace the step-by-step ablation bridge from **`neon_v4`** (Final Attempt #1, `40.92 mm`) to **`neon_v6`** (Final Attempt #3, `3.18 mm`). All of them preserve `neon_v4`'s integer-edge perception (`observe.py`), offline lattice SLAM map, goal localization, C99 ESDF planner, and EKF tracker unchanged — modifying only arrival verification and fine docking.

> [!NOTE]
> **`neon_v5.5` is separate from `neon_v5`:** Final Attempt #2 (`de7781b5b449`, `3.59 mm`) ran **`neon_v5`** on a separate subpixel code line (tag [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip), summary in [`../v5_neon_v5/README.md`](../v5_neon_v5/README.md)). `neon_v5.5` (developed as `opus_v8a`) shares zero subpixel code with `neon_v5`.

## Ablation Ladder (27 Paired Local Unseen `41×41` Runs)

Evaluated across 9 unseen `41×41` generated mazes × 3 motion-noise seeds rebuilt from scratch ([`run_local_rehearsal.py`](../../source/gridnav/run_local_rehearsal.py); data in [`docs/figures/figure_data/local_ab.json`](../../docs/figures/figure_data/local_ab.json)):

| Profile | Alias | Code | Addition Over Previous Step | Local Median | p90 (linear) | `< 1.0 mm` | `< 2.8 mm` | Mean Ticks |
|---|---|---|---|---:|---:|---:|---:|---:|
| `opus_v5` | — | [`agent.py#L136-L138`](../../source/gridnav/agent.py#L136-L138) | In-place `(L, R, R, L)` confirm wiggle, tick-bounded confirm window, `map_final_pos_tol = 1.5 cm`, `spl_exit` | — *(not in 27-run suite)* | — | — | — | — |
| `opus_v6` | — | [`agent.py#L153`](../../source/gridnav/agent.py#L153) | `neon_v4` + dormant `0.4 m` lattice goal-photo tour on maps with zero photo matches (1/9 local mazes) | `7.83 mm` | `15.03 mm` | `0%` | `4%` | `693` |
| `opus_v7` | — | [`agent.py#L172-L176`](../../source/gridnav/agent.py#L172-L176) | Dual-estimator `DVO-SE2` vs. RootSIFT consensus (`cons_range = 0.10 m`, `10 mm / 0.035 rad`), stepped `5 → 7 → 10 mm` tol, relax at `0.85 × ref` | `5.29 mm` | `9.47 mm` | `4%` | `15%` | `740` |
| `neon_v5.5` | `opus_v8a` | [`agent.py#L205-L210`](../../source/gridnav/agent.py#L205-L210) | `reseed_dvo = True` (restart DVO from RootSIFT on conflict, keep lower RMSE) + 3-stage in-place-turn `fine_dock` (`1.0 / 1.5 / 2.5 mm`), **no** 4-photo calibration | `2.01 mm` | `6.76 mm` | `7%` | `70%` | `761` |
| **`neon_v6`** | `opus_v8` | [`agent.py#L191-L197`](../../source/gridnav/agent.py#L191-L197) | + Budget-guarded 360° 4-photo calibration (`fine_calib_need = 220`), corrective step (`≥ 15 mm`), no-room retry, mid-macro check-in, relax `0.90 × ref` | **`1.37 mm`** | **`5.01 mm`** | **`33%`** | **`78%`** | `814` |

## Live Practice Server Runs (`2026-12-09`)

| Time | Grid | Challenge ID | Profile (`profile_as_run`) | Session ID | Score | SPL | Steps (`Plan`) | Distance | Heading | Think Total |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 13:05:20 | `41×41` Large | `fa948e96c322` | `opus_v6` | `1934e0c44cfd` | `10.0/10` | `1.000` | `440` (`436`) | `12.45 mm` | `1.89°` | `3.59 s` |
| 15:51:31 | `41×41` Large | `fa948e96c322` | `opus_v6` | `4723b4de487c` | `10.0/10` | `1.000` | `449` (`436`) | `7.50 mm` | `0.64°` | `4.13 s` |
| 21:23:10 | `41×41` Large | `fa948e96c322` | `opus_v7` | `80e335e022c4` | `10.0/10` | `1.000` | `462` (`436`) | `4.91 mm` | `1.35°` | `5.15 s` |
| 22:05:37 | `41×41` Large | `fa948e96c322` | `neon_v5.5` (`opus_v8`) | `b977e95be858` | `10.0/10` | `1.000` | `494` (`436`) | **`0.81 mm`** | `0.81°` | `4.86 s` |
| 22:37:36 | `51×51` XL | `70594c50463a` | `neon_v5.5` (`opus_v8a`) | `10dd5b727647` | `10.0/10` | `1.000` | `581` (`507`) | **`0.89 mm`** | **`0.22°`** | `6.52 s` |
| 22:40:15 | `41×41` Large | `fa948e96c322` | `neon_v5.5` (`opus_v8a`) | `1decf4f24414` | `10.0/10` | `1.000` | `593` (`436`) | `1.02 mm` | `1.44°` | `9.45 s` |

## Ideas Tested and Dropped Locally

- **Fixed `5 mm` tolerance without stages:** produced poor convergence tails when discrete `30 mm` steps + noise missed `5 mm`.
- **Greedy predicted-outcome move selection (`fine_greedy = True`):** worse local median (`2.15 mm` vs. `2.01 mm`).
- **Tighter fine-dock hysteresis (`fine_enter = 8 mm`, `fine_exit = 12 mm`):** increased re-approach churn (`2.64 mm` vs. `2.01 mm` median).
- **Unbudgeted 360° four-photo calibration:** spending 105 ticks unconditionally pushed tight runs into tick-budget relaxation (`2.35 mm` vs. `2.01 mm` median; resolved in `neon_v6` via `fine_calib_need = 220` → `1.37 mm`).
- **Hard `spl_exit` at `97%` of the map's reference route:** checked in `2–4 cm` early on local maps where the estimated reference was shorter than the true oracle (`seed 808`: `1,235` vs. `1,419`).

See also: [`docs/VERSIONS.md`](../../docs/VERSIONS.md) · [`docs/RESULTS.md`](../../docs/RESULTS.md) · [Main Report (`neon_v6`)](../../README.md)
