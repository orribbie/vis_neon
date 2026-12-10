[← Back to Main Report (`neon_v6`)](../README.md)

# Archived Versions (`v1`–`v5.5`) & Earlier Docs

The main repository page ([`README.md`](../README.md)) documents the selected final submission (**`neon_v6`**, Challenge `8869523a7415`, Attempt #3 `30f7986ee19c*`, `10.0/10`, `SPL 1.000`, `3.18 mm`, `1.34°`, `698` steps, Rank `#6/20`). Every earlier iteration and archived draft lives here for easy side-by-side navigation.

## Version Index

| Version | Runtime Profile / Branch | Key Milestone | Best / Final Server Result | Write-Up |
|---|---|---|---|---|
| **v1 (`neon`)** | `--profile neon` ([`agent.py#L70-L75`](../source/gridnav/agent.py#L70-L75)) | Monocular wall-edge LiDAR, `0.40 m` lattice SLAM, weighted A\*, RootSIFT servo | `4/5` at `10/10` (med `10.20 mm`; `51×51: 1.52 cm`) | [`v1_neon/README.md`](v1_neon/README.md) |
| **v2 (`neon_v2`)** | `--profile neon_v2` ([`agent.py#L80-L89`](../source/gridnav/agent.py#L80-L89)) | Soft ESDF wall centering, cached geodesic, `_ct_steer`, error-weighted servo | `6/6` at `10/10` (`41×41: 0.36 cm`; `51×51: 0.77 cm`) | [`v2_neon_v2/README.md`](v2_neon_v2/README.md) |
| **v3 (`neon_v3`)** | `--profile neon_v3` ([`agent.py#L93-L102`](../source/gridnav/agent.py#L93-L102)) | C99 exact ESDF A\* (`35×`), cross-height `DVO-SE2` (`dz = +0.048 m`), `1.85 m` verify | `4/4` at `10/10` (`51×51: 0.51 cm / 0.08°`) | [`v3_neon_v3/README.md`](v3_neon_v3/README.md) |
| **v4 (`neon_v4`)** | `--profile neon_v4` ([`agent.py#L107-L119`](../source/gridnav/agent.py#L107-L119)) | Vectorized `1.60 ms` perception+EKF, C99 `5 mm` `micro_dock_c`, Kalman servo, Vis-Geo target, dormant 360° recovery | `9/9` practice (med `8.51 mm`); **Final #1** `ebd92e8dfadf`: `40.92 mm` (`580t`) | [`v4_neon_v4/README.md`](v4_neon_v4/README.md) |
| **v5 (`neon_v5`)** | Branch [`neon_v5-wip`](https://github.com/orribbie/vis_neon/tree/neon_v5-wip) (`5d7e781`) | 50%-alpha subpixel edges, `direct_se2_vo_v5`, zero-seed `pnp_se2_target`, `3 mm` micro-dock | `41×41` dev `4.41 mm`; **Final #2** `de7781b5b449`: `3.59 mm` (`807t`) | [`v5_neon_v5/README.md`](v5_neon_v5/README.md) |
| **v5.5 & dev ablations** | `opus_v5`–`v7`, `neon_v5.5` (`opus_v8a`) ([`agent.py#L136-L210`](../source/gridnav/agent.py#L136-L210)) | Confirm wiggle, lattice photo tour, DVO/RootSIFT consensus, `reseed_dvo` + uncalibrated 3-stage fine dock, dropped ideas | `neon_v5.5`: `3/3` practice (`0.81 / 0.89 / 1.02 mm`); `2.01 mm` local med | [`v5_5_dev_ablation/README.md`](v5_5_dev_ablation/README.md) |
| **v6 (`neon_v6`) — Current** | `--profile neon_v6` (alias `opus_v8`, [`agent.py#L191-L197`](../source/gridnav/agent.py#L191-L197)) | + Budget-guarded 360° 4-photo calibration, corrective steps, budget-aware relax | `5/5` practice (`0.44–4.32 mm`); **Final #3\*** `30f7986ee19c*`: **`3.18 mm`** (`698t`, `#6/20`) | [Main Report (`../README.md`)](../README.md) |

See [`docs/VERSIONS.md`](../docs/VERSIONS.md) for the consolidated architecture matrix and [`docs/RESULTS.md`](../docs/RESULTS.md) for all 39 server runs.

## Archived Early Documents

- [`README_v1_v4.md`](README_v1_v4.md) — archived top-level README from the `v1`–`v4` release (superseded by [`../README.md`](../README.md))
- [`FINAL_REPORT_MOCK.md`](FINAL_REPORT_MOCK.md) — early mock report written on the `51×51` practice maze prior to final release
- [`SLIDES_PASTE.md`](SLIDES_PASTE.md) — legacy slide-text staging notes from the `v4` report draft

## Alternative Paradigms & Unused Prototypes

Kept in `source/` for reproducibility and disclosure — **none of the unused prototypes are called during scored `neon_v6` runs**:

- **Alternative paradigms benchmarked on practice grids:** Course VLAD retrieval baseline ([`source/vlad.py`](../source/vlad.py), [`source/baseline_agent.py`](../source/baseline_agent.py)) and sparse topological keyframe graph ([`source/visual_map.py`](../source/visual_map.py), [`source/visual_map_refine.py`](../source/visual_map_refine.py), [`source/visual_shortcuts.py`](../source/visual_shortcuts.py), [`source/autonomous_agent.py`](../source/autonomous_agent.py)); both share [`source/wall_localization.py`](../source/wall_localization.py).
- **Early midterm presets:** `v1`, `v1p`, `v1t`, and `v2` in [`source/gridnav/agent.py#L45-L66`](../source/gridnav/agent.py#L45-L66).
- **Unused / manual-only prototypes:** SE(2) pose-graph optimizer ([`source/gridnav/pgo.py`](../source/gridnav/pgo.py), 0 callers), manual-only VLAD segment map repair ([`source/gridnav/complete_map.py`](../source/gridnav/complete_map.py)), offline-ablation VO helpers ([`source/gridnav/vo.py`](../source/gridnav/vo.py), [`vo_v2.py : features / relative_motion / hybrid_dvo_vo`](../source/gridnav/vo_v2.py#L96)), unused agent control prototypes (`_micro_dock_plan` / `_mpc_follow` in [`agent.py#L982`](../source/gridnav/agent.py#L982)), standalone image-agent draft ([`source/my_agent.py`](../source/my_agent.py)), and experimental Gymnasium + `skrl` PPO RL stack ([`source/rl/`](../source/rl/)).
