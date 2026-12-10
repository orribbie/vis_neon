[← Main Report (`neon_v6`)](../../README.md) · [All Archived Versions](../README.md)

# Version 2 — `neon_v2` (ESDF Wall Centering & Cross-Track Steering)

**Profile definition:** [`source/gridnav/agent.py#L80-L89`](../../source/gridnav/agent.py#L80-L89)

`neon_v2` focused on **corridor safety margin, tighter docking accuracy, and bounding worst-case Python replan costs** via ESDF soft wall-centering, cached geodesic heuristics, bounding-box corridor tubes, adaptive cross-track steering (`_ct_steer`), and error-weighted visual servoing.

---

## What Changed from `v1` (`neon`)

| Upgrade | Mechanism | Code Pointer |
|---|---|---|
| **ESDF Soft Wall Centering** | Adds a continuous quadratic penalty (`clr_pref=0.135 m`, `clr_weight=35.0`) when clearance drops below `13.5 cm`, naturally steering curved trajectories down corridor midlines | [`planner.py : plan_route()`](../../source/gridnav/planner.py#L305-L482) |
| **Cached Geodesic + BBox Tube** | Caches Dijkstra geodesic maps per goal cell (`_get_cached_geo()`) and caps A\* node budgets (`max_replan_nodes=120k`, `tight_replan_nodes=45k`, `rejoin_nodes=25k`) | [`agent.py : _get_cached_geo()`](../../source/gridnav/agent.py#L816-L822) |
| **Adaptive Cross-Track Steering** | Lightweight open-corridor steering (`_ct_steer()`) attempting to correct small lateral drift without triggering full A\* replans | [`agent.py : _ct_steer()`](../../source/gridnav/agent.py#L979-L1045) |
| **Tighter Error-Weighted Photo Servo** | Tightened docking thresholds (`servo_pos_tol=1.4 cm`, `aim_pos_tol=1.1 cm`) with relaxation after `tight_ticks=15` (`relaxed_pos_tol=2.4 cm`) and inverse-error weighting | [`agent.py : _servo_update()`](../../source/gridnav/agent.py#L531-L609) |

---

## Profile Parameters ([`agent.py#L80-L89`](../../source/gridnav/agent.py#L80-L89))

```python
"neon_v2": dict(
    clearance=0.10, plan_pos_tol=GOAL_POS_TOL - 0.01, plan_yaw_tol=GOAL_YAW_TOL - 0.02,
    servo_pos_tol=0.014, servo_yaw_tol=0.032,
    aim_pos_tol=0.011, aim_yaw_tol=0.030, local_repair=True,
    single_view_inliers=20, confirm_ticks=30,
    tight_ticks=15, relaxed_pos_tol=0.024, relaxed_aim_pos_tol=0.014,
    plan_eps=1.08, replan_eps=1.25, max_replan_nodes=120_000,
    tight_replan_nodes=45_000, rejoin_nodes=25_000,
    optimistic_llr=150.0, verify_online=True,
    clr_pref=0.135, clr_weight=35.0,
    use_ct_steer=True, error_weighted_servo=True,
)
```

---

## Live Evaluation Server Results

**4-grid summary:** **`4/4` `10.0/10` (`SPL = 1.000`)** across all 6 live sessions (`2` extra validation passes on `41×41` and `51×51`), `0` rejected localizations.

| Grid | Challenge ID | Session ID | Score | SPL | Steps (`Plan`) | Approach (`Photo`) | Distance | Heading | Min Clr | Think Total (`Mean / Max`) | Final Action |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`21×21`** | `d86a8f47a756` | `a197a556c54f` | `10.0/10` | `1.000` | `367` (`340`) | `27` (`16`) | `1.42 cm` | `0.89°` | `8.1 cm` | `11.60 s` (`31.5 / 455 ms`) | `CHECKIN` |
| **`31×31`** | `7334034f4eb3` | `15697bf2dbfd` | `10.0/10` | `1.000` | `664` (`550`) | `14` (`3`) | `0.62 cm` | `0.34°` | `7.8 cm` | `20.39 s` (`30.7 / 643 ms`) | `CHECKIN` |
| **`41×41` (Run 1)** | `fa948e96c322` | `d65d7df415eb` | `10.0/10` | `1.000` | `471` (`445`) | `39` (`5`) | `0.86 cm` | `0.01°` | `7.0 cm` | `14.26 s` (`30.2 / 730 ms`) | `CHECKIN` |
| **`41×41` (Run 2)** | `fa948e96c322` | `92d2a707e4d4` | `10.0/10` | `1.000` | `487` (`445`) | `41` (`6`) | `0.36 cm` | `2.11°` | `8.5 cm` | `16.29 s` (`33.4 / 2,287 ms`) | `CHECKIN` |
| **`51×51` (Run 1)** | `70594c50463a` | `f0aa86f08a87` | `10.0/10` | `1.000` | `581` (`527`) | `55` (`24`) | `0.77 cm` | `0.26°` | `8.0 cm` | `19.71 s` (`33.9 / 1,551 ms`) | `CHECKIN` |
| **`51×51` (Run 2)** | `70594c50463a` | `2997400be86b` | `10.0/10` | `1.000` | `559` (`527`) | `55` (`18`) | `1.38 cm` | `1.61°` | `8.0 cm` | `17.66 s` (`31.5 / 535 ms`) | `CHECKIN-noplan` |

### Key Takeaways & Limitations Motivating v3
- **Wins:** Improved `51×51` minimum wall clearance (`7.3 → 8.0 cm`) and sub-centimeter docking accuracy (`1.52 → 0.77 cm` on Run 1; `0.36 cm` on `41×41`).
- **Tradeoffs discovered:**
  1. `_ct_steer` occasionally introduced steering chatter that *increased* total steps (`606 → 664` on `31×31`, `556 → 581` on `51×51`).
  2. Pure-Python weighted A\* still suffered **`0.54–2.29 s` peak spikes** and hit `CHECKIN-noplan` on `51×51` Run 2 (`2997400be86b`) when the 45k tight-replan budget exhausted.
  3. RootSIFT remained sparse on low-texture walls (`3–6` photo frames on `31×31`/`41×41`).

---

## How to Run

```bash
python source/gridnav/run_challenge.py --challenge <CHALLENGE_ID> --profile neon_v2 --prepare-only   # offline (default); --size auto
python source/gridnav/run_challenge.py --challenge <CHALLENGE_ID> --profile neon_v2 --online-approved  # ONE counted attempt; explicit approval only
```

Run `make` first. See the [main README](../../README.md#reproduce--repo-layout) for data placement, `--size`, caching and the approval rule.
