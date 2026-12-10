# Final-challenge rehearsal — 2026-12-09

Goal: check whether the current pipeline (vis_opus code, `neon_v4`) survives a from-scratch
build on a dataset shaped like the final (~27,800 images). Everything here ran offline; no
server session was opened. vis_neon was not modified.

## 1. What the final will look like

| Challenge | Images | Routes | Ticks / frame |
|---|---:|---:|---:|
| 21×21 `d86a8f47a756` | 7,203 | 3 | 1 |
| 31×31 `7334034f4eb3` | 16,062 | 3 | 1 |
| **41×41 `fa948e96c322`** | **27,094** | 3 | **1** |
| 51×51 `70594c50463a` | 9,156 | 5 | 5 |

The local simulator's default 41×41 recording (`record(routes=3, capture_every=1)`) produces
26–30K frames (27,959 for seed 303), so the final is very likely a 41×41, 3-route,
1-tick-per-frame dataset. The multi-tick builder branch (DVO-SE2 VO, front-cone scrape
gating) does **not** run on such data; the 1-tick branch (lattice EKF + on-demand ORB VO +
prefix slip trimming + cross-trajectory merge) does.

## 2. From-scratch rebuild of the real 41×41 challenge

`cache/rebuild_20261209/fa948e96c322-{s41,auto}/` (logs: `build.log`).

| | Cached Nov-24 map (6 live 10/10 runs) | Rebuild `--size 41` | Rebuild `--size auto` |
|---|---|---|---|
| Build time | — | 321 s (341 s wall) | 321 s (342 s wall) |
| Maze size | 41 | 41 | 41 (inferred) |
| Known wall slots | 88.8 % | 88.8 % | 88.8 % |
| Wall-slot disagreements vs cached | — | 1 / 1138 (cell (2,30), off-route) | 1 / 1138 |
| Goal (x, y, yaw) | (6.5962, 4.8049, 1.9042) | identical | identical (float rounding) |
| Goal cell / cost / plan | [24,33] / 0.767 / 436 | identical | identical |
| Quality gate | pass | pass | pass |
| Frames kept traj_0 / traj_1 / traj_2 | 33 % / 100 % / 42 % | 33 % / 100 % / 42 % | 33 % / 100 % / 42 % |

The current code reproduces the live-validated mission from scratch. An online run with this
mission would only re-sample motion noise, so none was made.

## 3. Unseen 41×41 mazes with ground truth (`run_local_rehearsal.py`)

`python source/gridnav/run_local_rehearsal.py --seed S --profile neon_v4` (auto size,
3 routes, 1 tick/frame, check-in intercepted). Logs: `cache/rebuild_20261209/rehearsal-41-sS.log`.

| Seed | Frames | Size inferred | Known | Wrong slots (known) | Goal err (truth) | Arrival | Ticks / plan | Result |
|---|---:|---|---:|---:|---:|---:|---|---|
| 101 | 26,035 | 41 | 100 % | 0 (0) | 0.2 cm | 1.2 cm | 489 / 488 | ✅ SPL 1.0 |
| 202 | 30,047 | 41 | 100 % | 0 (0) | 0.8 cm | 0.3 cm | 628 / 630 | ✅ SPL 1.0 |
| 303 | 27,959 | 41 | 97.9 % | 26 (15) | **81.7 cm** | **80.6 cm** | 785 / 772 | ❌ 0/10 |
| 404 | 26,781 | **43** | — | — | (no plan) | — | — | ❌ no plan → gate refuses |
| 404, `--size 41` | 26,781 | 41 (forced) | 97.8 % | crop off by 2 rows | — | — | — | ❌ no plan |
| 505 | 27,358 | 41 | 99.9 % | 1 (0) | 1.4 cm | 0.6 cm | 482 / 466 | ✅ SPL 1.0 |
| 606 | 28,378 | 41 | 100 % | 0 (0) | 0.2 cm | 0.7 cm | 608 / 603 | ✅ SPL 1.0 |
| 707 | 29,394 | 41 | 100 % | 0 (0) | 0.5 cm | 0.5 cm | 570 / 548 | ✅ SPL 1.0 |
| 808 | 28,844 | **45** | — | — | (frame offset) | 1.2 cm | 1232 / 787 | ✅ (many replans) |
| 909 | 28,217 | 41 | 100 % | 0 (0) | 0.5 cm | 1.0 cm | 492 / 416 | ✅ SPL 1.0 |

**7 / 9 succeed, 2 / 9 score 0.** Auto-size is wrong on 2 / 9 (harmless on 808, fatal on 404).

## 4. Root causes (diagnosed against simulator ground truth)

Both failures are **lattice-period aliasing slips**: the tracker's pose jumps by exactly one
or two 0.4 m wall periods, so its walls land on other plausible wall lines.

* **Seed 303 — slipped tail re-admitted in pass 1, single coverage at the goal.**
  Pass 1 extended traj_2 from [0, 5660) to [0, 9460). Frames 9040–9460 disagree with the
  true walls and lie at map cells rows 33–35, cols 9–13: the goal's neighbourhood. Only
  traj_2 ever visits the goal (all 221 keyframes within 0.65 m of either goal are traj_2
  frames 9239–9459), so nothing can contradict it. The goal matched the shifted walls
  (cell [33,11] instead of [33,7], cost 1.76), and the RootSIFT "verification" (146 inliers)
  matched those same mis-posed keyframes, so it is not independent evidence. Online, the
  robot drove the 772-tick plan, received **zero goal-photo measurements**, and checked in on
  the map alone (`CHECKIN-noplan`) 80.6 cm from the true goal.
* **Seed 404 — undetected slip merged as consensus.** Registered on the true spawn, traj_1
  and traj_2 agree with the true walls (median 0.99) but traj_0 drifts from about frame
  2160 (median 0.51), yet the merge kept traj_0 [0, 6580). It painted 12 open cells one row
  outside the maze and 123 wrong slots inside, so the size inference chose 43 and a forced
  41 crop slid by 2 rows; no plan exists on either map.
  Mechanism: `clean_prefix_len(..., base_ev=ev)` scores frames against a map that already
  contains the candidate trajectory's own evidence (`build_map.py` lines 364–365, 480), so a
  shifted trajectory largely agrees with itself.

## 5. Quality gate regression

`quality.py` commit `7595f15` (2026-12-02) downgrades `goal_cost > 1.0` to a warning when
RootSIFT "verified" the goal. On seed 303 (cost 1.76):

* vis_neon gate: **FAIL** → the online run is refused (no attempt spent);
* vis_opus gate: **PASS** with warnings → the run goes online and scores 0.

The visual verification uses keyframes posed by the same (possibly slipped) map, so it should
not override the geometric cost unless it is independent (e.g. keyframes from ≥ 2
trajectories, or from pass-0 self-consistent prefixes).

## 6. Proposed fixes (as first written; see §7 for what was implemented)

1. **Leave-one-out merge validation** (`build_map.py`): score a candidate trajectory's frames
   only against the other trajectories' map where that map is observed, and cut at the first
   sustained disagreement. Targets seed 404.
2. **Independent goal verification** (`quality.py`, `target.py`): only let visual
   verification relax `goal_cost` when the matching keyframes come from ≥ 2 trajectories or
   from pass-0 self-consistent prefixes. Targets the seed-303 gate pass.
3. **No-photo arrival fallback** (`agent.py`): when the robot is map-arrived with zero
   goal-photo measurements, do not check in blind; search visually (rotate in place, RootSIFT
   against the 4 target views at extended range, re-target, re-plan), and check in on the map
   only as the last resort. Targets seed 303 and the earlier 51×51 failure
   (`4014f8c1b137`, also `photo_frames = 0`).
4. **Auto-size robustness**: after fix 1, re-check the 404/808 size inference; if the final's
   page states the maze size, pass it with `--size`.

Validation for any fix: these 9 seeds (target ≥ 9/9) plus a from-scratch rebuild of all 4
real challenges with unchanged missions.

## 7. Fixes implemented (2026-12-09) and results

All three are uncommitted changes in vis_opus. vis_neon is untouched.

| Fix | Where | What it does |
|---|---|---|
| 1. Leave-one-out slip cut | `build_map.py : loo_agreement`, `persistent_slip`, `loo_slip_cut`; used in `build()` pass-0 merge and pass ≥ 1 extension | Raycasts a trajectory's frames against the map of the **other** trajectories, twice (unknown cells as free and as walls); only columns where both agree (the ray stays in cells the others observed) count. Cuts at the first bad sample whose next 40 informative samples are ≥ 60 % bad. A transient burst does not cut; a lattice-period slip does. `GRIDNAV_NO_LOO=1` disables it. Build-key version 1 → 2 so older cached maps rebuild. |
| 2. Independent goal verification | `target.py : localize_visual` (records `vis_trajs`, `near_trajs`), `quality.py` (`VIS_VERIFY_TRAJS = 2`) | `goal_cost > 1.0` may only be downgraded to a warning when the confirming keyframes come from ≥ 2 trajectories. The small-margin downgrade (look-alike rooms, good fit) keeps the 2026-12-02 single-trajectory rule. Requiring independence there too refused perfect seed 101. |
| 3. Lattice-hypothesis goal tour | `agent.py`: profile `opus_v6`, `_search_begin`, `_tour_next`, `_tour_choose`, `_hypothesis_costs`, `_tour_tick`, `_apply_wall_votes`, `_search_retarget`; `goal_anchor` replaces `self.m["goal"]` in the servo guards | Triggers only where `neon_v4` would check in on the map alone with **zero** goal-photo measurements in the run. Visits goal + 0.4 m·(i, j), passing through each (≤ 0.10 m, any heading), ranked by the goal-photo depth-match cost on the live-corrected map. Matches every frame against the goal photos (≤ 0.8 m); 2 agreeing matches, ≥ 50 inliers → re-target. Wall slots with ≥ 20 live misses (or hits) at a 3 : 1 ratio are flipped, and the tour re-ranks. Budget 700 ticks, then back to the mapped goal. |

Why the tour visits hypotheses instead of searching in place: rendered at the seed-303 goal,
the RootSIFT goal match gives 41–72 inliers on the goal, mostly 10–25 at 0.2 m (50 at one
heading), ≤ 12 at 0.4 m and **0 at 0.8 m** even with a clear line of sight. A full in-place
turn at the mapped goal found no match.

### 9 unseen 41×41 seeds, rebuilt with fix 1 (`cache/rebuild_20261209_v2/rehearsal-s*.log`)

| Seed | Map vs truth | Gate (final) | `neon_v4` | `opus_v6` |
|---|---|---|---|---|
| 101 | 0 wrong, goal 0.2 cm | pass (margin warn) | ✅ 1.24 cm, 489 t | ✅ identical |
| 202 | 0 wrong, goal 0.8 cm | pass | ✅ 0.29 cm, 628 t | ✅ identical |
| 303 | 26 wrong (15 known), goal 81.7 cm | **fail** (goal cost 1.76) | ❌ 80.6 cm, `CHECKIN-noplan` | ✅ **1.26 cm / 1.37°, 863 t** (oracle 785); tour found the goal in 49 ticks after opening 8 phantom walls |
| 404 | 64 wrong (45 known), goal 0.9 cm, size 41 (was 43) | pass | ✅ **1.06 cm**, 815 t (was: no plan) | ✅ identical |
| 505 | 1 wrong, goal 1.4 cm | pass | ✅ 0.64 cm | ✅ identical |
| 606 | 0 wrong, goal 0.2 cm | pass (margin warn) | ✅ 0.73 cm | ✅ identical |
| 707 | 0 wrong, goal 0.5 cm | pass | ✅ 0.53 cm | ✅ identical |
| 808 | auto size 45 (frame offset), goal ok | pass | ✅ 1.19 cm, 1232 t | ✅ identical |
| 909 | 0 wrong, goal 0.5 cm | pass | ✅ 1.01 cm | ✅ identical |

**`neon_v4` + fix 1: 8/9. `opus_v6`: 9/9.** The tour never triggered on the 8 good maps
(`opus_v6` is tick-for-tick identical there). With `neon_v4`, the seed-303 run was
reproduced exactly (785 ticks, 80.59 cm) after the agent refactor, so the shared code paths
are unchanged. SPL here is the local `oracle / ticks`, not the server's tiered score.

On seed 303 the corrected gate refuses to go online (no attempt spent). `opus_v6` would
recover it, but only if the run is started with `--allow-bad-map`. That is a deliberate
human decision at final time.

### Regression: from-scratch rebuilds of the 4 real challenges (`cache/rebuild_20261209_v2/<id>`)

| Challenge | Goal cell (validated → rebuilt) | Goal shift | Plan ticks | Gate | Map vs validated Nov-24 map |
|---|---|---|---|---|---|
| 21×21 `d86a8f47a756` | [1,18] → [1,18] | 0.01 cm | 323 → 331 | pass | identical (0 / 341 slots differ) |
| 31×31 `7334034f4eb3` | [5,23] → [5,23] | 0.07 cm | 533 → 581 | pass | 4 / 716 differ; traj_0 now kept 100 % (was 71 %) |
| 41×41 `fa948e96c322` | [24,33] → [24,33] | 0.00 cm | 436 → 436 | pass | 1 / 1138 differ (off-route) |
| 51×51 `70594c50463a` | [33,20] → [33,20] | 0.00 cm | 512 → 507 | pass | 53 / 1905 differ (rows 7–19, cols 35–49); trajectory cuts differ |

Fix 1 made **no cut on any real challenge** (no `leave-one-out` line in any log), so the
31×31 and 51×51 differences come from builder changes made after those maps were built on
Nov 24 (the 51×51 map predates the current 5-tick DVO branch). They are a pre-existing
reproducibility gap, mostly on the 5-tick path. The 1-tick 41×41, the closest match to the
final, reproduces exactly.

### Still open

* One `opus_v6` server smoke run (approved, 2026-12-09): `1934e0c44cfd` on 41×41 `fa948e96c322` with the map
  rebuilt from scratch in `cache/rebuild_20261209_v2/`. Result: **`10.0/10`, perfect**, 440 steps (plan 436),
  1.24 cm / 1.89°, SPL 1.000, 15 photo frames, 3.59 s total think (max 152 ms), no `act()` errors. The
  tour did not trigger (good map), so this validates `opus_v6` on the server, not the tour itself; the
  tour has only been exercised in the local simulator.
* 9 seeds is a small sample. Single-coverage slips like seed 303 cannot be detected offline;
  they rely on the tour (and on `--allow-bad-map` when the gate refuses).
* Seed 808's size inference (45 for a 41 maze) is still wrong but harmless there. If the final
  page states the maze size, pass it with `--size`.
