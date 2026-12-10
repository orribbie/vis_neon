[← Main Report (`neon_v6`)](../../README.md) · [All Archived Versions](../README.md)

# Version 5 — `neon_v5` (Final Challenge Attempt #2)

**Full source branch:** [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip) (commit [`5d7e781`](https://github.com/orribbie/vis_neon/commit/5d7e781988dc66481ac367afb60b8f5133e35c5b), branched from [`v4.0-neon-v4`](https://github.com/orribbie/vis_neon/tree/e1ffeb2) / `e1ffeb2`)  
**Profile definition on branch:** [`source/gridnav/agent.py#L124-L144`](https://github.com/orribbie/vis_neon/blob/5d7e781/source/gridnav/agent.py#L124-L144)

`neon_v5` is the subpixel-edge and calibrated-DVO precision controller used for **Final Challenge Attempt #2** on `8869523a7415` (session `de7781b5b449`, 2026-12-09 21:35:34): **`10.0/10` (`SPL = 1.000`), `807` steps, `3.59 mm` (`0.00359 m`) arrival distance, `0.40°` heading** — an `11.4×` reduction in arrival error relative to Attempt #1 (`neon_v4`, `40.92 mm`).

> [!IMPORTANT]
> **Why `neon_v5` lives on branch `neon_v5-wip` rather than `main`:**  
> To keep `main` strictly clean and runnable around the selected best controller (**`neon_v6`**, Attempt #3, `3.18 mm`) without mixing in the separate subpixel perception stack, the complete unmodified `neon_v5` implementation is preserved with full history on branch [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip) (`5d7e781`).

> [!NOTE]
> **Distinction from `neon_v5.5` (`opus_v8a`) on `main`:**  
> `neon_v5` and `neon_v5.5` are **two separate code lineages** developed on 2026-12-09:
> - **`neon_v5`** (branch `neon_v5-wip`, `5d7e781`) extends `neon_v4` with 50%-alpha subpixel wall edges (`extract_subpixel`), wall half-thickness / vertical edge tracking, `direct_se2_vo_v5`, zero-seed `pnp_se2_target`, and `3 mm` C99 micro-docking. It ran **Final Attempt #2** (`de7781b5b449`, `3.59 mm`) and one `41×41` live practice check (`39892da3affe`, `4.41 mm`).
> - **`neon_v5.5`** (on `main`, [`PROFILES["neon_v5.5"]`](../../source/gridnav/agent.py#L205-L207), dev alias [`opus_v8a`](../../source/gridnav/agent.py#L210)) is the dev ablation immediately preceding `neon_v6`. It keeps `neon_v4`'s integer-edge `extract()` and `direct_se2_vo()`, and adds RootSIFT-reseeded DVO (`reseed_dvo=True`) plus 3-stage in-place-turn `fine_dock` (`1.0 / 1.5 / 2.5 mm`) **without** 4-photo calibration, corrective steps, or `neon_v5`'s subpixel code (`0.81 / 1.02 mm` on `41×41` and `0.89 mm` on `51×51` practice runs; `2.01 mm` median in the 27-run local paired test).

---

## Key Changes Over `v4` (`neon_v4`) on Branch `neon_v5-wip` (`5d7e781`)

`git show 5d7e781 --stat` relative to `e1ffeb2`: **`12 files changed, 2040 insertions(+), 82 deletions(-)`** — 6 source files under `source/gridnav/` (`agent.py` +406/-, `vo_v2.py` +545, `observe.py` +137, `track.py` +90/-, `run_challenge.py` +98/-, `make_run_video.py` +846) plus the earlier `FINAL_REPORT_8869523a7415.pdf` draft, three `docs/assets/final_8869523a7415_fig*.png` figures, and the course template/grading reference files.

| # | Component | Summary of Changes in `5d7e781` | Branch Code Pointer |
|---|---|---|---|
| **1** | **50%-Alpha Subpixel Wall Edges** | Adds `extract_subpixel()` locating the 0.5 linear midpoint crossing between pure-white sky and interior wall color (top) and between wall color and the clamped checkerboard floor segment (bottom), removing outer-halo depth bias with exact pinhole constants (`SUBPIX_TOP_K = 8.28`, `SUBPIX_BOT_K = 19.32`, `SUBPIX_TARGET_TOP_K = 12.88`, `SUBPIX_TARGET_BOT_K = 14.72`, `SUBPIX_DZ = 0.050 m` vs. `v4`'s `0.048 m`). | [`observe.py#L108-L240`](https://github.com/orribbie/vis_neon/blob/5d7e781/source/gridnav/observe.py#L108-L240) |
| **2** | **Wall Half-Thickness & Vertical Edges** | Adds `wall_half` offsetting (`G.WALL_HALF`) inside `Tracker` / `MapField` / `field_residuals()`, plus vertical wall-end detection (`scan_edges(..., max_gap=3)`) and `edge_map_residuals()` to constrain longitudinal corridor drift. | [`track.py#L69`](https://github.com/orribbie/vis_neon/blob/5d7e781/source/gridnav/track.py#L69), [`L361`](https://github.com/orribbie/vis_neon/blob/5d7e781/source/gridnav/track.py#L361), [`L658`](https://github.com/orribbie/vis_neon/blob/5d7e781/source/gridnav/track.py#L658) |
| **3** | **Calibrated 3-Level Bucketed `direct_se2_vo_v5`** | Replaces single-scale unbucketed servo alignment with a 3-level center-aligned pyramid (`0.25 / 0.5 / 1.0`), 8 horizontal column buckets (`max_pts = 750`), valid-mask Z-normalization on both images, `-0.5 px` OpenCV pixel-center remap alignment, exact default `dz = 0.050 m`, and photometric quality gates (`dvo_min_zncc = 0.72`, `dvo_min_inl15 = 0.65`). | [`vo_v2.py#L531`](https://github.com/orribbie/vis_neon/blob/5d7e781/source/gridnav/vo_v2.py#L531) |
| **4** | **Zero-Seed Planar SE(2) PnP (`pnp_se2_target`)** | Precomputes target-view 3D wall features (`prepare_target_pnp()`) and estimates seed-free 3-DOF SE(2) RootSIFT PnP poses (`pnp_se2_target()`, refined by Gauss-Newton) for recovery and pre-`CHECKIN` cross-checking (`pnp_min_inliers = 12`, `pnp_max_pos_diff = 0.010 m`, `pnp_max_yaw_diff = 0.014 rad`), wired through `_run_dvo_v5()`, `_run_pnp_cached()`, and `_goal_relative_v5()`. | [`vo_v2.py#L737`](https://github.com/orribbie/vis_neon/blob/5d7e781/source/gridnav/vo_v2.py#L737), [`L882`](https://github.com/orribbie/vis_neon/blob/5d7e781/source/gridnav/vo_v2.py#L882), [`agent.py#L391-L448`](https://github.com/orribbie/vis_neon/blob/5d7e781/source/gridnav/agent.py#L391-L448) |
| **5** | **Terminal KF, Tiered Relax & 3 mm Micro-Dock** | Adds view-switch Kalman reset (`kf_reset_on_view_switch = True`), terminal process-noise inflation (`kf_term_q_xy = 0.006` within `0.12 m`), docking-cone-gated tiered tolerances (`5.5 mm` tight → `10 mm` mid → `18 mm` relaxed, `spl_guard_ticks = 40`), and `3 mm` C99 micro-docking (`micro_res = 0.003`, `micro_max_nodes = 160_000`, with `5 mm` fallback). | [`agent.py#L124-L144`](https://github.com/orribbie/vis_neon/blob/5d7e781/source/gridnav/agent.py#L124-L144) |

---

## Profile Parameters ([`5d7e781:source/gridnav/agent.py#L124-L144`](https://github.com/orribbie/vis_neon/blob/5d7e781/source/gridnav/agent.py#L124-L144))

```python
PROFILES["neon_v5"] = dict(
    PROFILES["neon_v4"],
    servo_pos_tol=0.0055, servo_yaw_tol=0.034,
    aim_pos_tol=0.004, aim_yaw_tol=0.032,
    dock_cone_pos=0.08, dock_cone_yaw=0.65,
    tight_ticks=45, mid_ticks=75,
    mid_pos_tol=0.010, mid_aim_pos_tol=0.006,
    relaxed_pos_tol=0.018, relaxed_aim_pos_tol=0.010,
    spl_guard_ticks=40,
    micro_res=0.003, micro_max_nodes=160_000,
    use_subpixel_obs=True, track_wall_half=G.WALL_HALF,
    edge_max_gap=3, use_track_edges=True,
    use_dvo_v5=True, dvo_dz=0.050,
    dvo_min_zncc=0.72, dvo_min_inl15=0.65,
    use_pnp_crosscheck=True, pnp_min_inliers=12,
    pnp_max_pos_diff=0.010, pnp_max_yaw_diff=0.014,
    kf_reset_on_view_switch=True, kf_term_q_xy=0.006, kf_term_range=0.12,
    term_replan_hyst_min=0.004, term_replan_hyst_mult=0.8,
)
```

---

## Live Evaluation Server Results (2026-12-09)

| Time | Grid | Challenge ID | Session ID | Score | SPL | Steps (`Plan`) | Approach (`Photo`) | Distance | Heading | Min Clr | Think Total (`Mean / Max`) | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 21:02:33 | **`41×41` Large** | `fa948e96c322` | `39892da3affe` | `10.0/10` | `1.000` | `456` (`436`) | `39` (`31`) | `4.41 mm` | `0.75°` | `8.6 cm` | `3.89 s` (`8.52 / 216.40 ms`) | Live pre-final dev check |
| 21:35:34 | **`41×41` Final (#2)** | `8869523a7415` | `de7781b5b449` | `10.0/10` | `1.000` | `807` (`—`) | `—` (`—`) | **`3.59 mm`** | **`0.40°`** | `—` | `—` | Final Attempt #2; server record only (`external: true` in ledger, no local trace archived) |

---

## How to Inspect the Preserved Branch

```bash
git fetch origin neon_v5-wip
git show 5d7e781 --stat
git diff e1ffeb2..5d7e781 -- source/gridnav/
# Or inspect in a clean checkout / worktree without replacing main:
git checkout neon_v5-wip
```

See also: [`v4_neon_v4/README.md`](../v4_neon_v4/README.md) · [`v5_5_dev_ablation/README.md`](../v5_5_dev_ablation/README.md) · [All Archived Versions](../README.md) · [`docs/VERSIONS.md`](../../docs/VERSIONS.md) · [`docs/RESULTS.md`](../../docs/RESULTS.md) · [Main Report (`neon_v6`)](../../README.md)
