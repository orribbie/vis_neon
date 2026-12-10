[← Main Report (`neon_v6`)](../../README.md) · [All Archived Versions](../README.md)

# Version 3 — `neon_v3` (C99 Exact A\* & Cross-Height `DVO-SE2`)

**Profile definition:** [`source/gridnav/agent.py#L93-L102`](../../source/gridnav/agent.py#L93-L102)

`neon_v3` delivered two major algorithmic leaps: compiling the continuous-action A\* planner and string-puller into **C99 (`35×` speedup)** so the planner runs **exact `eps=1.00` optimal search in ~35 ms**, and introducing **Cross-Height Direct SE(2) Photometric Odometry & Goal Servoing (`DVO-SE2`, `dz = +0.048 m`)** for offline mapping VO and goal servoing.

---

## What Changed from `v2` (`neon_v2`)

| Upgrade | Mechanism | Code Pointer |
|---|---|---|
| **C99 Exact Optimal A\* (`35×` faster)** | Native C99 `plan_route_c()` + `string_pull_c()` loaded via `ctypes`; allows `plan_eps=1.00` (provably optimal) and `replan_eps=1.08`, cutting `51×51` peak latency `1,551 ms → 209 ms` | [`astar_c.c : plan_route_c()`](../../source/gridnav/astar_c.c#L222), [`string_pull_c()`](../../source/gridnav/astar_c.c#L393), [`planner.py : plan_route()`](../../source/gridnav/planner.py#L305-L482) |
| **Cross-Height `DVO-SE2` Servo & VO** | Direct Gauss-Newton photometric alignment over planar SE(2) wall depths. Solves 5-tick offline VO at **`100%` coverage / `0%` outliers / `0.56 cm` / `5.8 ms`** (vs ORB `8.5%` outliers) and warps live→target frames across the `dz = +0.048 m` camera height delta in `~4 ms` (`6×` faster than RootSIFT) | [`vo_v2.py : direct_se2_vo()`](../../source/gridnav/vo_v2.py#L300-L443), [`agent.py : _goal_relative_dvo()`](../../source/gridnav/agent.py#L435-L486) |
| ~~GNC-DCS SE(2) Pose-Graph Optimizer~~ | *Legacy, unused:* `pgo.py : optimize_se2()` was prototyped but is never imported or called by any profile | — |
| **Disabled `_ct_steer` + Early-Fork Wall Verify** | Removed cross-track chatter (`use_ct_steer=False`) in favor of sub-10 ms C99 local repairs; extended online wall verification range to `verify_range=1.85 m` so detours happen before entering dead ends | [`agent.py : _verify_walls()`](../../source/gridnav/agent.py#L751-L812) |

---

## Profile Parameters ([`agent.py#L93-L102`](../../source/gridnav/agent.py#L93-L102))

```python
"neon_v3": dict(
    clearance=0.10, plan_pos_tol=GOAL_POS_TOL - 0.01, plan_yaw_tol=GOAL_YAW_TOL - 0.02,
    servo_pos_tol=0.009, servo_yaw_tol=0.024,
    aim_pos_tol=0.008, aim_yaw_tol=0.024, local_repair=True,
    single_view_inliers=20, confirm_ticks=30,
    tight_ticks=22, relaxed_pos_tol=0.020, relaxed_aim_pos_tol=0.012,
    plan_eps=1.00, replan_eps=1.08, max_replan_nodes=250_000,
    tight_replan_nodes=120_000, rejoin_nodes=60_000,
    optimistic_llr=150.0, verify_online=True, verify_range=1.85,
    clr_pref=0.135, clr_weight=35.0,
    use_ct_steer=False, error_weighted_servo=True, use_dvo_servo=True,
)
```

---

## Live Evaluation Server Results

**4-grid summary:** **`4/4` `10.0/10` (`SPL = 1.000`)**, **`0.51 cm / 0.08°`** record docking accuracy on `51×51` (`7146171f24c8`), peak latency slashed from `1.5–2.3 s` down to `178–303 ms`, `58.28 s` combined think time, `0` rejected localizations.

| Grid | Challenge ID | Session ID | Score | SPL | Steps (`Plan`) | Approach (`Photo`) | Distance | Heading | Min Clr | Think Total (`Mean / Max`) | Final Action |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`21×21`** | `d86a8f47a756` | `37693b4dac54` | `10.0/10` | `1.000` | `356` (`333`) | `44` (`22`) | `0.61 cm` | `1.20°` | `7.0 cm` | `11.30 s` (`31.7 / 203 ms`) | `CHECKIN` |
| **`31×31`** | `7334034f4eb3` | `4da99a7c55b8` | `10.0/10` | `1.000` | `580` (`534`) | `32` (`17`) | `0.80 cm` | `1.05°` | `8.5 cm` | `16.54 s` (`28.5 / 178 ms`) | `CHECKIN` |
| **`41×41`** | `fa948e96c322` | `517fb66faa10` | `10.0/10` | `1.000` | `445` (`433`) | `45` (`25`) | **`0.44 cm`** | `1.26°` | `8.9 cm` | `12.51 s` (`28.1 / 303 ms`) | `CHECKIN-noplan` |
| **`51×51`** | `70594c50463a` | **`7146171f24c8`** | **`10.0/10`** | `1.000` | `594` (`513`) | `138` (`96`) | **`0.51 cm`** | **`0.08°`** | `8.0 cm` | `17.94 s` (`30.2 / 209 ms`) | `CHECKIN` |

### Limitations Identified & Fixed in v4
1. **Discrete Yaw Reachability Bug (`CHECKIN-noplan` on `41×41` & `97.9%` CRN):** Because robot turns are quantized to `TURN = 0.06 rad`, setting `aim_yaw_tol = 0.024 < TURN/2 = 0.030 rad` left **20% of goal headings mathematically unreachable**, causing 80k-node docking timeouts (`CHECKIN-noplan` on `517fb66faa10`, 1 timeout in 48-ep CRN).
2. **Approach Replan Churn (`138` ticks on `51×51`):** The 7-frame sliding median cleared `plan_actions` on tiny visual shifts, burning `138` approach ticks (`96` photo frames) on `7146171f24c8`.
3. **Unvectorized Perception/EKF:** Pure-Python per-frame loops still consumed `~11.4 ms/tick` (`~28–31 ms` mean think per tick), keeping 4-grid think time at `58.28 s`.

---

## How to Run

```bash
make   # Build source/gridnav/libastar_c.so
python source/gridnav/run_challenge.py --challenge <CHALLENGE_ID> --profile neon_v3 --prepare-only   # offline (default); --size auto
python source/gridnav/run_challenge.py --challenge <CHALLENGE_ID> --profile neon_v3 --online-approved  # ONE counted attempt; explicit approval only
```

Run `make` first. See the [main README](../../README.md#reproduce--repo-layout) for data placement, `--size`, caching and the approval rule.
