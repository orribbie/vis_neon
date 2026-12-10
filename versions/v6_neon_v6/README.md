# Version 6 — `neon_v6` (Selected Final Submission, Attempt #3)

**Profile definition:** [`source/gridnav/agent.py#L191-L197`](../../source/gridnav/agent.py#L191-L197) (development alias `PROFILES["opus_v8"] = PROFILES["neon_v6"]` at [`L209`](../../source/gridnav/agent.py#L209))

`neon_v6` is our **selected final challenge controller** on `8869523a7415` (`41×41`, Attempt #3, session **`30f7986ee19c*`**, `job_id: eb4265e0-e193-4fce-9984-b8e44e235064`, executed under dev alias `opus_v8`, byte-identical to `PROFILES["neon_v6"]`): **`10.0/10` (`SPL = 1.000`), `698` steps (`567` plan, `944` ref), `3.18 mm` (raw `0.0031845 m`, rounded `0.003185 m` in ledger), `1.34°` heading, `9.15 s` think time (`13.10 ms` mean / `52.35 ms` p95 / `165.91 ms` max), Rank `#6/20`** (`12.85×` closer than Attempt #1 `neon_v4`'s `40.92 mm`).

Across all 4 live practice mazes it achieved our closest arrival on every grid (**`21×21`: `4.32 mm`**, **`31×31`: `1.69 mm`**, **`41×41`: `0.72 mm`** [earlier run `0.87 mm`], **`51×51`: `0.44 mm`** — `6/6` server runs including the final at `10.0/10`, `SPL = 1.000`, `0` rejected localizations, `0` `CHECKIN-noplan`).

---

## Four Core Additions Over `v4` (`neon_v4`)

`neon_v6` leaves `neon_v4`'s offline lattice SLAM map, goal localization, C99 ESDF planner, and wall-edge EKF tracker unchanged (inheriting the dormant lattice goal-photo tour `photo_search=True` from `opus_v6`), and upgrades only terminal photo verification and fine docking inside [`source/gridnav/agent.py`](../../source/gridnav/agent.py):

| # | Upgrade | Technical Mechanism & Verified Impact | Code Pointer |
|---|---|---|---|
| **1** | **Dual-Estimator Photo Consensus** | Cross-checks `DVO-SE2` against independent wall-masked `RootSIFT` + 2-point RANSAC rigid fit (`cons_range = 0.10 m`, `cons_xy = 0.010 m`, `cons_yaw = 0.035 rad`). Prevents single-estimator DVO corridor cycle-slips (on 12 prior server check-in frames, DVO had `0.08 cm` median error but up to `6.0 cm` worst-case, while RootSIFT had `0.27 cm` median and `0.40 cm` max). Replaces `v4`'s 16-tick relaxation cap with stepped tolerances (`5 → 7 → 10 mm`). | [`agent.py : _consensus()`](../../source/gridnav/agent.py#L610), [`_goal_relative_sift()`](../../source/gridnav/agent.py#L641) |
| **2** | **RootSIFT-Seeded DVO Restart Arbitration** | On a DVO vs. RootSIFT disagreement (`reseed_dvo = True`), re-runs `DVO-SE2` starting from RootSIFT's pose estimate (`seed_rel`) and keeps the solution with the lower photometric RMSE (`dvo@sift` vs. `dvo-kept`). On Attempt #1's final frame (`ebd92e8dfadf`), restarted DVO recovered `3.96 cm` vs. `4.09 cm` server truth (tracked-seed DVO read `1.47 cm`). | [`agent.py : _goal_relative_dvo()`](../../source/gridnav/agent.py#L540), [`_consensus()`](../../source/gridnav/agent.py#L610) |
| **3** | **Exact-Turn Discrete Fine Docking (`< 12 mm`)** | Once a verified estimate (`dvo+sift`, `dvo@sift`, or `dvo-kept`) enters `fine_enter = 0.012 m` (exit `0.025 m`), pauses A\* replanning and executes discrete kinematics macros using zero-translation in-place turns (`0.06 rad ± 0.001`) and `30 mm ± 3 mm` steps: lateral nudge `(turn k, F, turn -k, B)` shifts sideways by `30·sin(0.06k) ≈ 1.8k mm` (`fine_lat_tol = 0.9 mm`), `F/B` pairs re-roll along-axis offset, and single corrective steps trigger at `fine_step_at = 0.015 m` (with no-room retry `fine_retry = True` and mid-macro check-in `fine_mid_checkin = True`). Check-in threshold steps `1.0 → 1.5 → 2.5 → 4.0 mm` at `60 / 120 / 180 / 300` fine-dock ticks. | [`agent.py : _fine_dock()`](../../source/gridnav/agent.py#L1634), [`_fine_macro_ok()`](../../source/gridnav/agent.py#L1625), [`_fine_leave()`](../../source/gridnav/agent.py#L1783) |
| **4** | **Budget-Guarded 360° Four-Photo Calibration** | On first entry to fine docking, if at least `fine_calib_need = 220` ticks remain before the relax point (`relax_ref_frac = 0.90 × ref`), rotates in place 360° (~105 ticks) to measure against all four goal photos and subtracts the per-scene front-photo offset relative to the four-view median. Halved median bias in 23 local ground-truth runs (`1.63 → 0.76 mm`). Hard fine-dock exit at `fine_hard_frac = 0.95 × ref` preserves `SPL = 1.000`. | [`agent.py : _fine_dock()`](../../source/gridnav/agent.py#L1634), [`_relaxed()`](../../source/gridnav/agent.py#L766), [`_servo_pos_tol()`](../../source/gridnav/agent.py#L775) |

---

## Profile Parameters ([`agent.py#L191-L197`](../../source/gridnav/agent.py#L191-L197))

Inherits `PROFILES["opus_v7"]` ([`L172-L176`](../../source/gridnav/agent.py#L172-L176), adding `consensus_checkin=True`, `cons_range=0.10`, `cons_xy=0.010`, `cons_yaw=0.035`, `tol_schedule=((60, 0.005), (120, 0.007))`, `servo_pos_tol=0.010`, `tight_ticks=10**6`, `relaxed_pos_tol=0.012`, `relaxed_aim_pos_tol=0.008`), which inherits `PROFILES["opus_v6"]` (`photo_search=True`) and `PROFILES["neon_v4"]`:

```python
PROFILES["neon_v6"] = dict(
    PROFILES["opus_v7"], reseed_dvo=True, fine_dock=True,
    fine_enter=0.012, fine_exit=0.025, fine_lat_tol=0.0009,
    fine_tol_schedule=((60, 0.0010), (120, 0.0015), (180, 0.0025), (300, 0.0040)),
    fine_clr=0.075, fine_calib=True, fine_calib_need=220,
    fine_greedy=False, fine_mid_checkin=True,
    relax_ref_frac=0.90, fine_hard_frac=0.95, fine_late_tol=0.003,
    fine_step_at=0.015, fine_retry=True,
)
PROFILES["opus_v8"] = PROFILES["neon_v6"]  # preserved dev alias
```

---

## Live Evaluation Server Results (All 6 `neon_v6` Runs, 2026-12-09)

**Summary:** **`6/6` at `10.0/10` (`SPL = 1.000`)**, **`0` `CHECKIN-noplan`**, **`0` rejected localizations**. On the 4 practice grids (5 runs): median `0.87 mm`, range `0.44–4.32 mm` (best per grid: `21×21: 4.32 mm`, `31×31: 1.69 mm`, `41×41: 0.72 mm`, `51×51: 0.44 mm`).

| Time | Grid | Challenge ID | Session ID | Profile As Run | Score | SPL | Steps (`Plan`) | Approach (`Photo`) | Distance | Heading | Min Clr | Think Total (`Mean / Max`) | Final Action |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 23:49:54 | **`21×21` Small** | `d86a8f47a756` | `3628a7743434` | `neon_v6` | `10.0/10` | `1.000` | `359` (`331`) | `47` (`39`) | `4.32 mm` | `0.88°` | `9.0 cm` | `2.50 s` (`6.94 / 121.69 ms`) | `CHECKIN` |
| 23:50:11 | **`31×31` Midterm** | `7334034f4eb3` | `a5a1f52bde6f` | `neon_v6` | `10.0/10` | `1.000` | `690` (`581`) | `96` (`92`) | `1.69 mm` | `0.64°` | `7.0 cm` | `4.83 s` (`6.99 / 108.63 ms`) | `CHECKIN` |
| 22:32:10 | **`41×41` Large** | `fa948e96c322` | `abea072158a3` | `opus_v8` | `10.0/10` | `1.000` | `631` (`436`) | `211` (`174`) | `0.87 mm` | `0.96°` | `7.0 cm` | `11.17 s` (`17.68 / 178.19 ms`) | `CHECKIN` |
| 22:40:45 | **`41×41` Large** | `fa948e96c322` | `05463103e6a2` | `opus_v8` | `10.0/10` | `1.000` | `730` (`436`) | `324` (`285`) | **`0.72 mm`** | **`0.14°`** | `7.0 cm` | `16.22 s` (`22.18 / 146.52 ms`) | `CHECKIN` |
| 22:38:03 | **`51×51` Extra Large** | `70594c50463a` | `ef0277cd93b1` | `opus_v8` | `10.0/10` | `1.000` | `723` (`507`) | `259` (`229`) | **`0.44 mm`** | `1.33°` | `7.1 cm` | `12.93 s` (`17.86 / 154.38 ms`) | `CHECKIN` |
| 22:43:24 | **`41×41` Final (#3\*)** | **`8869523a7415`** | **`30f7986ee19c*`** | `opus_v8` | **`10.0/10`** | **`1.000`** | **`698`** (`567`) | `147` (`127`) | **`3.18 mm`** | `1.34°` | `7.0 cm` | **`9.15 s`** (`13.10 / 165.91 ms`) | **`CHECKIN`** |

\* Selected best final submission (`job_id: eb4265e0-e193-4fce-9984-b8e44e235064`, raw server `distance_m = 0.0031845187 m`, stored rounded to `0.003185 m` in [`results/live_runs_summary.json`](../../results/live_runs_summary.json); Rank `#6/20`).

**Calibration note:** On `21×21` (`3628a7743434`), `31×31` (`a5a1f52bde6f`), and Final Attempt #3 (`30f7986ee19c*`), the remaining tick margin before `0.90 × ref` was under `fine_calib_need = 220` ticks, so fine docking ran without the 360° four-photo calibration tour. On `30f7986ee19c*`, fine docking started at tick `641` with `0.90 × 944 − 641 = 208.6 < 220` (~11.4 ticks short), so the robot checked in at an uncalibrated photo estimate of `0.63 mm` (`3.18 mm` server truth).

---

## Local Paired Ground-Truth Ablation (27 Runs)

Evaluated across 9 unseen `41×41` generated mazes × 3 motion-noise seeds ([`run_local_rehearsal.py`](../../source/gridnav/run_local_rehearsal.py), rebuilt from scratch with zero ground truth):

- **`neon_v6`:** median **`1.37 mm`**, 90th pct. **`5.01 mm`**, **`33% < 1.0 mm`**, **`78% < 2.8 mm`**, mean `814` ticks (vs. `neon_v4` baseline `7.83 mm` median, `15.03 mm` p90, `0% < 1.0 mm`; `neon_v5.5` ablation without calibration `2.01 mm` median, `7% < 1.0 mm`).
- Calibrated subset (`n = 15`): **`1.06 mm`** median vs. uncalibrated subset (`n = 12`): **`2.21 mm`** median.

---

## How to Reproduce

Exact final-challenge command (builds `source/gridnav/libastar_c.so` and runs one scored attempt — only pass `--online-approved` when consuming an attempt):

```bash
make && python source/gridnav/run_challenge.py --challenge 8869523a7415 --profile neon_v6 --online-approved
```

Offline map preparation (zero online session) and local ground-truth rehearsal:

```bash
python source/gridnav/run_challenge.py --challenge 8869523a7415 --profile neon_v6 --prepare-only
python source/gridnav/run_local_rehearsal.py --seed 505 --motion-seed 2 --profile neon_v4,neon_v6 --frames-every 0 --no-video
```

See also: [`versions/v4_neon_v4/README.md`](../v4_neon_v4/README.md) · [`versions/v5_neon_v5/README.md`](../v5_neon_v5/README.md) · [`docs/VERSIONS.md`](../../docs/VERSIONS.md) · [`docs/RESULTS.md`](../../docs/RESULTS.md) · [main README](../../README.md#reproduce)
