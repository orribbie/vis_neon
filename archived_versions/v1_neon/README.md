[← Main Report (`neon_v6`)](../../README.md) · [All Archived Versions](../README.md)

# Version 1 — `neon` (Metric Lattice SLAM Baseline)

**Profile definition:** [`source/gridnav/agent.py#L70-L75`](../../source/gridnav/agent.py#L70-L75)

`neon` (v1) established the core **`gridnav`** paradigm that replaced the course VLAD and sparse topological keyframe baselines with full metric geometry: monocular wall-edge-to-LiDAR perception, `0.40 m` lattice SLAM, raycast goal localization, weighted continuous-action A\*, and RootSIFT visual check-in servoing.

---

## Architecture & Key Functions

| Stage | Technique | Code Pointer |
|---|---|---|
| **Perception** | Sky (`thresh=244`) & checkerboard floor (`tol=9.0`) wall-edge extraction → 320 metric rays | [`observe.py : extract()`](../../source/gridnav/observe.py#L61-L103) |
| **Offline SLAM** | Multi-pass `0.40 m` lattice tracking + prefix-sum slip trimming + log-odds `WallEvidence` (`CELL=0.20 m`) | [`build_map.py : build()`](../../source/gridnav/build_map.py#L428-L537), [`mapping.py : WallEvidence`](../../source/gridnav/mapping.py#L22-L150) |
| **Localization** | Scan-to-`MapField` (`1 cm` EDT/normals) Huber point-to-line Gauss-Newton EKF | [`track.py : Tracker.update()`](../../source/gridnav/track.py#L361-L425) |
| **Goal Localization** | Coarse-to-fine 360° raycast depth matching against the 4 target photos (`nb=720→2880`) | [`target.py : localize()`](../../source/gridnav/target.py#L98-L139) |
| **Planning & Control** | Weighted continuous-action A\* (`plan_eps=1.08`, `replan_eps=1.18`, `clearance=0.10 m`), bounded `+30`-tick `_local_repair()`, optimistic planning through weak walls (`LLR < 150`) with `_verify_walls()` | [`planner.py : plan_route()`](../../source/gridnav/planner.py#L305-L482), [`agent.py : _replan()`](../../source/gridnav/agent.py#L1075-L1167) |
| **Check-in Servo** | Wall-masked RootSIFT relative-pose matching (`wall_localization.py`) fused via 7-frame sliding median (`single_view_inliers=20`, `confirm_ticks=30`) | [`agent.py : _goal_relative()`](../../source/gridnav/agent.py#L488-L529), [`wall_localization.py : estimate_pose()`](../../source/wall_localization.py#L147-L224) |

---

## Profile Parameters ([`agent.py#L70-L75`](../../source/gridnav/agent.py#L70-L75))

```python
"neon": dict(
    clearance=0.10, plan_pos_tol=GOAL_POS_TOL - 0.01, plan_yaw_tol=GOAL_YAW_TOL - 0.02,
    servo_pos_tol=SERVO_POS_TOL, servo_yaw_tol=SERVO_YAW_TOL,
    aim_pos_tol=0.012, aim_yaw_tol=0.03, local_repair=True,
    single_view_inliers=20, confirm_ticks=30,
    plan_eps=1.08, replan_eps=1.18, max_replan_nodes=300_000,
    optimistic_llr=150.0, verify_online=True,
)
```

---

## Live Evaluation Server Results

**4-grid post-fix summary:** **`4/4` `10.0/10` (`SPL = 1.000`)**, `2,008` total steps, `54.68 s` combined think time, `0` rejected localizations.

| Grid | Challenge ID | Session ID | Score | SPL | Steps (`Plan`) | Approach (`Photo`) | Distance | Heading | Min Clr | Think Total (`Mean / Max`) | Final Action |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`21×21`** | `d86a8f47a756` | `e3a02bf34de4` | `10.0/10` | `1.000` | `356` (`347`) | `29` (`17`) | `0.98 cm` | `0.25°` | `9.0 cm` | `7.39 s` (`20.7 / 140 ms`) | `CHECKIN` |
| **`31×31`** | `7334034f4eb3` | `c02d1accbd6f` | `10.0/10` | `1.000` | `606` (`557`) | `21` (`6`) | `1.06 cm` | `1.40°` | `8.0 cm` | `11.70 s` (`19.3 / 1,642 ms`) | `CHECKIN` |
| **`41×41`** | `fa948e96c322` | `89ed4e0a4563` | `10.0/10` | `1.000` | `490` (`459`) | `45` (`11`) | `0.34 cm` | `1.80°` | `8.0 cm` | `16.43 s` (`33.5 / 1,586 ms`) | `CHECKIN` |
| **`51×51` (pre-fix)** | `70594c50463a` | `4014f8c1b137` | `0.0/10` | `0.000` | `582` (`450`) | `124` (`0`) | `N/A` | `N/A` | `8.0 cm` | `20.54 s` (`35.2 / 1,826 ms`) | `CHECKIN-noplan` (`65` rej) |
| **`51×51` (fixed)** | `70594c50463a` | `fedcd5faa711` | `10.0/10` | `1.000` | `556` (`523`) | `53` (`23`) | `1.52 cm` | `0.53°` | `7.3 cm` | `19.16 s` (`34.4 / 1,331 ms`) | `CHECKIN` |

### Key Failure Fixed in v1 (`4014f8c1b137` → `fedcd5faa711`)
- **Bug:** Full-FOV scrape detection (`np.nanmin(sc.depth) < 0.11`) falsely fired when driving parallel to a side wall in `51×51` 5-tick recordings, clamping prior steps from `0.15 m → 0.055 m` and shortening corridor `c = 1` by `-0.40 m` (goal localized at `[31, 20]` instead of `[33, 20]`, `65` EKF rejections, `photo_frames = 0`).
- **Fix:** Restricted scrape gating in [`build_map.py : track_traj()`](../../source/gridnav/build_map.py#L132-L249) to the front cone (`sc.depth[100:220] < 0.13`, `mid < 0.16`), lifting `51×51` map coverage to `98.9%` and immediately achieving `10.0/10` (`0` rejections).

### Limitations Motivating v2
1. Pure-Python A\* replans produced **`1.33–1.64 s` latency spikes** on `31×31`–`51×51`.
2. Plans hugged the `10 cm` hard clearance wall tightly (dropping to `7.3 cm` under motion noise on `51×51`).
3. Sparse RootSIFT servoing struggled in low-texture docking views (`6` photo frames on `31×31`).

---

## How to Run

```bash
python source/gridnav/run_challenge.py --challenge <CHALLENGE_ID> --profile neon --prepare-only   # offline (default); --size auto
python source/gridnav/run_challenge.py --challenge <CHALLENGE_ID> --profile neon --online-approved  # ONE counted attempt; explicit approval only
```

Run `make` first. See the [main README](../../README.md#reproduce--repo-layout) for data placement, `--size`, caching and the approval rule.
