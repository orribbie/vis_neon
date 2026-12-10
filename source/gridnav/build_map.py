"""Exploration SLAM: track each recorded trajectory against the wall lattice (then the
estimated map), accumulate wall evidence, and infer the maze grid (size inferred by default).

    python source/gridnav/build_map.py DATA_DIR OUT.npz [--passes 2] [--size auto|21..51]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gridnav import geometry as G, mapping as M, observe as O, track as T, vo as V, vo_v2 as V2  # noqa: E402
import wall_localization as WL  # noqa: E402

K_CAM = np.array([[92.0, 0.0, 160.0], [0.0, 92.0, 120.0], [0.0, 0.0, 1.0]])

# Default 31x31 canvas constants (kept for backward compatibility).
CANVAS = 63
SPAWN = (0.2 + 0.4 * 15, 0.2 + 0.4 * 15, 0.0)
SPAWN_CELL = (31, 31)                      # canvas grid cell of SPAWN (row, col)


def canvas_spec(size: int = 31):
    """Canvas grid size, spawn world pose, and spawn canvas cell for a size x size maze."""
    canvas = 2 * int(size) + 1
    spawn_cell = (int(size), int(size))
    spawn = (G.CELL * int(size), G.CELL * int(size), 0.0)
    return canvas, spawn, spawn_cell


def load_traj(tdir: Path):
    info = json.loads((tdir / "data_info.json").read_text())
    return info


def scans_for(tdir: Path, info, cache: dict, with_vo: bool = False):
    key = str(tdir)
    if key not in cache:
        out = []
        for e in info:
            img = cv2.imread(str(tdir / e["image"]))
            sc = O.extract(img)
            out.append([sc.depth.astype(np.float32), sc.weight.astype(np.float32),
                        sc.top.astype(np.float32), None])
        cache[key] = out
    if with_vo and cache[key] and cache[key][0][3] is None:
        for i, e in enumerate(info):
            img = cv2.imread(str(tdir / e["image"]))
            d, w, top, _ = cache[key][i]
            sc = O.Scan(top=top.astype(float), bottom=None, depth=d.astype(float), weight=w.astype(float))
            cache[key][i][3] = V.features(img, sc)
    return cache[key]


def capture_interval(info, scans, n=300):
    """Detect ticks per recorded frame (1, 3, 5, ...) from LEFT/RIGHT heading changes."""
    yaw, d = 0.0, []
    for i in range(min(n, len(info))):
        sc = O.Scan(scans[i][2].astype(float), None, scans[i][0].astype(float), scans[i][1].astype(float))
        q, sg, _ = T.scan_points(sc)
        p, s = T.lattice_search(q, sg, np.array([0, 0, yaw]), half_range=0.6, step=0.003)
        if s > 0.5:
            if info[i]["action"][0] in ("LEFT", "RIGHT") and i > 0:
                d.append(abs(T.wrap(p[2] - yaw)))
            yaw = p[2]
    if not d:
        return 1
    q80 = float(np.quantile(d, 0.80))
    if q80 <= 0.10:
        return 1
    return max(2, int(round(q80 / 0.06)))


def _clean_prior_multi(odo, interval: int, prev_a: str, cur_a: str, nxt_a: str):
    """Conservative, unbiased action prior for multi-tick capture intervals (3, 5, ...)."""
    key = prev_a[0] + cur_a[0] + nxt_a[0]
    e = odo.table.get(key)
    if e is not None and e["n"] >= 80 and cur_a[0] != "I":
        cov = (odo.scale**2) * np.array(e["cov"]) + np.diag([0.020**2, 0.008**2, 0.03**2])
        return odo.scale * np.array(e["mean"]), cov
    step_full = 0.03 * interval
    turn_full = 0.045 * interval
    if cur_a == "FORWARD":
        fwd = step_full * (0.98 if prev_a == "FORWARD" else 0.60)
        return np.array([fwd, 0.0, 0.0]), np.diag([0.045**2, 0.015**2, 0.08**2])
    if cur_a == "LEFT":
        return np.array([0.01, 0.0, turn_full]), np.diag([0.05**2, 0.015**2, 0.12**2])
    if cur_a == "RIGHT":
        return np.array([0.01, 0.0, -turn_full]), np.diag([0.05**2, 0.015**2, 0.12**2])
    return np.array([0.0, 0.0, 0.0]), np.diag([0.06**2, 0.02**2, 0.20**2])


def _coarse_dyaw_1d(img_prev, img_cur, max_rad=1.05):
    """Estimate coarse yaw change (rad, +CCW) from 1D azimuthal wall-band correlation."""
    step = 0.02
    ang = np.arange(-1.02, 1.021, step)
    u = np.clip(np.round(G.CX - G.FX * np.tan(ang)).astype(int), 0, G.WIDTH - 1)
    g1 = cv2.cvtColor(img_prev[80:160], cv2.COLOR_BGR2GRAY).mean(0)[u].astype(float)
    g2 = cv2.cvtColor(img_cur[80:160], cv2.COLOR_BGR2GRAY).mean(0)[u].astype(float)
    max_k = int(round(max_rad / step))
    best_score, best_k = -1e9, 0
    for k in range(-max_k, max_k + 1):
        a, b = (g1[k:], g2[:len(ang) - k]) if k >= 0 else (g1[:len(ang) + k], g2[-k:])
        if len(a) < 25:
            continue
        a0, b0 = a - a.mean(), b - b.mean()
        den = np.linalg.norm(a0) * np.linalg.norm(b0)
        if den > 1e-6:
            sc = float((a0 @ b0) / den)
            if sc > best_score:
                best_score, best_k = sc, k
    return best_k * step, best_score


def _valid_vo(m, interval: int, scrape: bool = False) -> bool:
    if m is None:
        return False
    max_rot = (0.20 * interval + 0.10) if scrape else (0.065 * interval + 0.06)
    return (-0.05 <= m[0] <= 0.035 * interval + 0.035
            and abs(m[1]) <= (0.08 if scrape else 0.06)
            and abs(m[2]) <= max_rot)


def track_traj(info, scans, segs=None, start=SPAWN, log_every=0, interval=1, tdir: Path | None = None):
    tr = T.Tracker(start)
    odo = T.FrameOdometry(interval=interval) if interval > 1 else None
    search_rad = 0.45 if interval >= 5 else 0.3
    poses = np.zeros((len(info), 3))
    quality = np.zeros(len(info))
    prev_sift = None
    for i, e in enumerate(info):
        depth, weight, top = scans[i][:3]
        sc = O.Scan(top=top.astype(float), bottom=None, depth=depth.astype(float), weight=weight.astype(float))
        q, sg, _ = T.scan_points(sc)
        edges, _ = T.scan_edges(sc)
        if odo is None:
            pose_start, cov_start = tr.pose.copy(), tr.cov.copy()
            tr.predict(T.action_bits(e["action"]))
            inf = T.robust_update(tr, q, sg, segs) if len(q) > 10 else {"n": 0, "lost": True}
            # On-demand VO when a 1-tick/frame action collides/scrapes a wall (spins -0.16 rad on FORWARD)
            min_d = float(np.nanmin(sc.depth)) if np.isfinite(sc.depth).any() else 9.0
            need_vo = (i > 0 and tdir is not None and len(q) > 10 and (
                inf.get("recovered") or inf.get("lost") or inf.get("rms", 0) > 1.3
                or inf.get("frac", 1) < 0.75 or (e["action"][0] == "FORWARD" and min_d < 0.11)
            ))
            if need_vo:
                p_img = cv2.imread(str(tdir / info[i - 1]["image"]))
                c_img = cv2.imread(str(tdir / e["image"]))
                pd, pw, pt = scans[i - 1][:3]
                p_sc = O.Scan(top=pt.astype(float), bottom=None, depth=pd.astype(float), weight=pw.astype(float))
                mo, no = V.relative_motion(V.features(p_img, p_sc), V.features(c_img, sc))
                if mo is not None and no >= 15 and abs(mo[0]) < 0.08 and abs(mo[1]) < 0.05 and abs(mo[2]) < 0.35:
                    sv = 0.003 + 0.03 / np.sqrt(no)
                    cvo = np.diag([sv**2, sv**2, (0.004 + 0.08 / np.sqrt(no)) ** 2])
                    tr.pose, tr.cov = pose_start.copy(), cov_start.copy()
                    tr.predict_delta(mo, cvo)
                    inf = T.robust_update(tr, q, sg, segs)
            quality[i] = 0 if inf.get("lost") else inf["n"]
        else:
            if i > 0:
                prev_a = info[i - 1]["action"][0]
                cur_a = e["action"][0]
                nxt_a = info[i + 1]["action"][0] if i + 1 < len(info) else "IDLE"
                front = sc.depth[100:220]
                front_d = float(np.nanmin(front)) if np.isfinite(front).any() else 9.0
                mid = sc.depth[140:180]
                mid_d = float(np.nanmedian(mid)) if np.isfinite(mid).any() else 9.0
                # Only treat as a wall scrape/collision when an obstacle is actually in the front
                # cone (within ~33 deg of straight ahead), NOT merely hugging a parallel side wall.
                scrape = (front_d < 0.13) or (mid_d < 0.16) or (len(q) < 20)
                mean, cov = _clean_prior_multi(odo, interval, prev_a, cur_a, nxt_a)
                if scrape and cur_a == "FORWARD":
                    # Scraping/hitting a wall ahead slows forward progress substantially
                    mean = np.array([0.055, 0.0, 0.0])
                    cov = np.diag([0.055**2, 0.025**2, 0.25**2])
                clear_ahead = mid_d > 0.35
                is_straight_fwd = (prev_a == "FORWARD" and cur_a == "FORWARD" and clear_ahead and not scrape)
                exp_fwd = 0.03 * interval
                mo, no = (V.relative_motion(scans[i - 1][3], scans[i][3])
                          if scans[i - 1][3] is not None and scans[i][3] is not None else (None, 0))
                orb_min = 12 if scrape else 18
                orb_good = _valid_vo(mo, interval, scrape=scrape) and (
                    no >= 28 or (no >= orb_min and (not is_straight_fwd or abs(mo[0] - exp_fwd) < 0.045))
                )
                if orb_good:
                    sv = 0.004 + 0.045 / np.sqrt(no)
                    mean = mo
                    cov = np.diag([sv**2, sv**2, (0.004 + 0.10 / np.sqrt(no)) ** 2])
                    prev_sift = None
                elif tdir is not None:
                    p_img = cv2.imread(str(tdir / info[i - 1]["image"]))
                    c_img = cv2.imread(str(tdir / e["image"]))
                    pd, pw, pt = scans[i - 1][:3]
                    p_sc = O.Scan(top=pt.astype(float), bottom=None, depth=pd.astype(float), weight=pw.astype(float))
                    # Fast Direct SE(2) Photometric Odometry (DVO-SE2, ~6 ms vs ~28 ms RootSIFT,
                    # 100% coverage & 0% outliers in foreshortened straight corridors!)
                    dvo_init = mo if (mo is not None and no >= 12 and _valid_vo(mo, interval, scrape=scrape)) else mean
                    if scrape and (mo is None or no < 12):
                        dy_s, corr_s = _coarse_dyaw_1d(p_img, c_img)
                        if corr_s > 0.35:
                            dvo_init = np.array([0.05 if cur_a == "FORWARD" else 0.01, 0.0, dy_s])
                    md, n_px, phot_rmse = V2.direct_se2_vo(p_img, p_sc, c_img, init_motion=dvo_init)
                    dvo_good = (
                        md is not None and n_px >= 60 and phot_rmse < 0.52
                        and _valid_vo(md, interval, scrape=scrape)
                        and (not is_straight_fwd or (abs(md[0] - exp_fwd) < 0.045 and abs(md[2]) < 0.08))
                    )
                    if dvo_good:
                        sv = 0.004 + 0.025 * phot_rmse
                        mean = md
                        cov = np.diag([sv**2, sv**2, (0.004 + 0.045 * phot_rmse) ** 2])
                        prev_sift = None
                    else:
                        if prev_sift is None:
                            prev_sift = WL.extract_features(p_img, K_CAM, 0.092)
                        cur_sift = WL.extract_features(c_img, K_CAM, 0.092)
                        rs = WL.estimate_pose(prev_sift, cur_sift)
                        ms = np.array([rs["pose"][1], -rs["pose"][0], rs["pose"][2]]) if rs else None
                        sift_min = 7 if scrape else (9 if is_straight_fwd else 12)
                        sift_good = (rs is not None and _valid_vo(ms, interval, scrape=scrape) and (
                            rs["inliers"] >= 18 or (rs["inliers"] >= sift_min and (not is_straight_fwd or (abs(ms[0] - exp_fwd) < 0.045 and abs(ms[2]) < 0.08)))
                        ))
                        if sift_good:
                            ni = rs["inliers"]
                            sv = 0.005 + 0.055 / np.sqrt(ni)
                            mean = ms
                            cov = np.diag([sv**2, sv**2, (0.005 + 0.12 / np.sqrt(ni)) ** 2])
                        elif scrape:
                            dy, corr = _coarse_dyaw_1d(p_img, c_img)
                            if corr > 0.35:
                                mean = np.array([0.05 if cur_a == "FORWARD" else 0.01, 0.0, dy])
                                cov = np.diag([0.06**2, 0.03**2, 0.18**2])
                        prev_sift = cur_sift
                tr.predict_delta(mean, cov)
            if len(q) > 10:
                inf = T.multi_update(tr, q, sg, segs, search=search_rad, edges=edges, allow_recovery=True)
                quality[i] = 0 if inf.get("lost") else inf["n"]
        poses[i] = tr.pose
        if log_every and i % log_every == 0:
            print(f"  frame {i}/{len(info)} pose {np.round(tr.pose, 3)} {tr.last}", flush=True)
    return poses, quality


def _track_one_worker(args):
    tdir, info, segs_occ, start = args
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    t0 = time.time()
    cache = {}
    scans = scans_for(tdir, info, cache, with_vo=False)
    interval = capture_interval(info, scans)
    if interval > 1:
        scans = scans_for(tdir, info, cache, with_vo=True)
    field = T.MapField(segs_occ, lattice_fallback=True) if segs_occ is not None else None
    poses, qual = track_traj(info, scans, field, start=start, interval=interval, tdir=tdir)
    # Return compact scan arrays (drop ORB features to keep IPC light)
    compact = [(s[0], s[1], s[2]) for s in scans]
    return tdir.name, interval, poses, qual, compact, time.time() - t0


def evidence_pass(trajs, infos, cache, segs, verbose=True, tag="pass 0", size: int = 31):
    """Track every trajectory (against segs, or the bare lattice if None), accumulate wall
    evidence and infer the grid. Returns the result dict used by build()."""
    canvas, spawn, spawn_cell = canvas_spec(size)
    ev = M.WallEvidence(canvas)
    all_poses, all_qual = {}, {}
    # Run trajectories in parallel when we have multiple trajectories and no pre-populated cache
    if len(trajs) > 1 and (segs is None or isinstance(segs, np.ndarray)):
        segs_occ = segs if isinstance(segs, np.ndarray) else None
        tasks = [(t, infos[t], segs_occ, spawn) for t in trajs]
        with ProcessPoolExecutor(max_workers=min(len(trajs), 5)) as ex:
            results = list(ex.map(_track_one_worker, tasks))
        for t, (name, interval, poses, qual, compact, dt) in zip(trajs, results):
            all_poses[name], all_qual[name] = poses, qual
            cache[str(t)] = [[c[0], c[1], c[2], None] for c in compact]
            for i in range(len(poses)):
                if qual[i] > 0:
                    ev.add_scan(poses[i], compact[i][0].astype(float), compact[i][1].astype(float),
                                w_scale=1.0 if qual[i] >= 60 else 0.3)
            if verbose:
                print(f"{tag} {name}: {len(poses)} frames (every {interval} ticks), {dt:.1f}s, "
                      f"lost {int((qual == 0).sum())}", flush=True)
    else:
        for t in trajs:
            t0 = time.time()
            scans = scans_for(t, infos[t], cache, with_vo=False)
            interval = capture_interval(infos[t], scans)
            if interval > 1:
                scans = scans_for(t, infos[t], cache, with_vo=True)
            poses, qual = track_traj(infos[t], scans, segs, start=spawn, interval=interval, tdir=t)
            all_poses[t.name], all_qual[t.name] = poses, qual
            for i in range(len(poses)):
                if qual[i] > 0:
                    ev.add_scan(poses[i], scans[i][0].astype(float), scans[i][1].astype(float),
                                w_scale=1.0 if qual[i] >= 60 else 0.3)
            if verbose:
                print(f"{tag} {t.name}: {len(poses)} frames (every {interval} ticks), {time.time()-t0:.1f}s, "
                      f"lost {int((qual == 0).sum())}", flush=True)
    occ, known = ev.to_grid()
    occ_sz, known_sz, (r0, c0) = M.crop_maze(occ, known, size=size, spawn_canvas=spawn_cell)
    if verbose:
        print(f"{tag}: maze ({size}x{size}) window offset (r0, c0) = {(r0, c0)}; spawn grid cell "
              f"({spawn_cell[0] - r0}, {spawn_cell[1] - c0})", flush=True)
    return {"occ": occ_sz, "known": known_sz, "hit": ev.hit, "miss": ev.miss,
            "poses": all_poses, "quality": all_qual, "offset": (r0, c0),
            "occ_canvas": occ, "known_canvas": known, "maze_size": size,
            "spawn_canvas": spawn_cell}


def _trajectories(data_dir: Path):
    trajs = sorted(p for p in Path(data_dir).glob("traj_*") if (p / "data_info.json").exists())
    return trajs, {t: load_traj(t) for t in trajs}


def _copy_ev(ev: M.WallEvidence) -> M.WallEvidence:
    out = M.WallEvidence(ev.n)
    out.hit[:] = ev.hit
    out.miss[:] = ev.miss
    return out


def _add_traj_ev(ev: M.WallEvidence, scans, poses, qual, end: int):
    for i in range(min(end, len(poses))):
        if qual[i] > 0:
            ev.add_scan(poses[i], scans[i][0].astype(float), scans[i][1].astype(float),
                        w_scale=1.0 if qual[i] >= 60 else 0.3)


def clean_prefix_len(scans, poses, qual, canvas: int, base_ev: M.WallEvidence | None = None,
                     stride: int = 10, max_contra: float = 0.055, chunk: int = 40) -> int:
    """Find the longest clean prefix [0, L) via binary search using precomputed chunked
    WallEvidence prefix sums (50x faster than re-adding scans per binary search step)."""
    n = len(poses)
    if n == 0:
        return 0
    # Precompute cumulative hit/miss every `chunk` frames ONCE
    bounds = list(range(0, n, chunk))
    if bounds[-1] != n:
        bounds.append(n)
    cum_h = [np.zeros((2, canvas, 2 * (canvas - 1)), dtype=np.float32)]
    cum_m = [np.zeros((2, canvas, 2 * (canvas - 1)), dtype=np.float32)]
    ev_acc = M.WallEvidence(canvas)
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        for i in range(b0, b1):
            if qual[i] > 0:
                ev_acc.add_scan(poses[i], scans[i][0].astype(float), scans[i][1].astype(float),
                                w_scale=1.0 if qual[i] >= 60 else 0.3)
        cum_h.append(ev_acc.hit.astype(np.float32).copy())
        cum_m.append(ev_acc.miss.astype(np.float32).copy())

    def is_clean(k_idx: int) -> bool:
        L = bounds[k_idx]
        if L <= 0:
            return True
        ev = M.WallEvidence(canvas)
        if base_ev is not None:
            ev.hit[:] = base_ev.hit + cum_h[k_idx]
            ev.miss[:] = base_ev.miss + cum_m[k_idx]
        else:
            ev.hit[:] = cum_h[k_idx]
            ev.miss[:] = cum_m[k_idx]
        hit, miss = ev.hit, ev.miss
        nobs = int(((hit + miss) > 1.5).sum())
        if nobs >= 100:
            contra = int(((hit > 2) & (miss > 2) & (np.minimum(hit, miss) > 0.3 * np.maximum(hit, miss))).sum())
            if contra / nobs > max_contra:
                return False
        occ, known = ev.to_grid()
        st = max(stride, L // 200)
        agr = frame_agreement(occ, known, poses[:L], scans[:L], stride=st)
        if first_slip(agr) is not None:
            return False
        vals = [v for _, v in agr if np.isfinite(v)]
        if vals and (float(np.median(vals)) < 0.94 or float(np.mean(np.array(vals) < 0.7)) > 0.04):
            return False
        t0 = max(0, L - 250)
        if st > stride and L - t0 >= 30:
            agr_tail = frame_agreement(occ, known, poses[t0:L], scans[t0:L], stride=stride)
            if first_slip(agr_tail) is not None:
                return False
        return True

    nk = len(bounds) - 1
    if is_clean(nk):
        return n
    lo, hi = 0, nk
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if is_clean(mid):
            lo = mid
        else:
            hi = mid
    return max(0, bounds[lo] - 20)


def _pairwise_disagree(a: M.WallEvidence, b: M.WallEvidence) -> tuple[int, int]:
    dis = (((a.hit > 10) & (a.miss < 2) & (b.miss > 10) & (b.hit < 2)) |
           ((b.hit > 10) & (b.miss < 2) & (a.miss > 10) & (a.hit < 2)))
    both = ((a.hit + a.miss) > 10) & ((b.hit + b.miss) > 10)
    return int(dis.sum()), int(both.sum())


def _track_trajs(trajs, infos, segs_occ, spawn, verbose=True, tag="pass 0"):
    """Track a subset of trajectories in parallel, returning {t: (scans, poses, qual)}."""
    tasks = [(t, infos[t], segs_occ, spawn) for t in trajs]
    out = {}
    if len(trajs) > 1:
        with ProcessPoolExecutor(max_workers=min(len(trajs), 5)) as ex:
            results = list(ex.map(_track_one_worker, tasks))
    else:
        results = [_track_one_worker(tasks[0])] if tasks else []
    for t, (name, interval, poses, qual, compact, dt) in zip(trajs, results):
        scans = [[c[0], c[1], c[2], None] for c in compact]
        out[t] = (scans, poses, qual)
        if verbose:
            print(f"{tag} {name}: {len(poses)} frames (every {interval} ticks), {dt:.1f}s, "
                  f"lost {int((qual == 0).sum())}", flush=True)
    return out


def build(data_dir: Path, passes: int = 2, verbose=True, size: int = 31, clean: bool = True):
    trajs, infos = _trajectories(data_dir)
    canvas, spawn, spawn_cell = canvas_spec(size)
    if not clean:
        cache = {}
        segs = None
        result = {}
        for ps in range(max(1, passes)):
            result = evidence_pass(trajs, infos, cache, segs, verbose, tag=f"pass {ps}", size=size)
            segs = np.where(result["known_canvas"], result["occ_canvas"], 0.0)
        return result

    # Pass 0: track all trajectories independently on bare lattice, find each trajectory's
    # TRUE uncorrupted self-consistent prefix via binary search, then greedily merge longest-first.
    best = _track_trajs(trajs, infos, None, spawn, verbose=verbose, tag="pass 0")
    self_cuts = {}
    for t in trajs:
        scans, poses, qual = best[t]
        L = clean_prefix_len(scans, poses, qual, canvas, base_ev=None)
        self_cuts[t] = L
        if verbose:
            print(f"pass 0 {t.name}: self-consistent prefix [0, {L}) / {len(poses)}", flush=True)

    # Pairwise consensus ordering: avoid putting a shifted non-revisiting trajectory first!
    traj_evs = {}
    for t in trajs:
        ev_t = M.WallEvidence(canvas)
        scans, poses, qual = best[t]
        _add_traj_ev(ev_t, scans, poses, qual, self_cuts[t])
        traj_evs[t] = ev_t
    disagree_score = {}
    for t in trajs:
        d_tot = b_tot = 0
        for u in trajs:
            if u != t:
                d, b = _pairwise_disagree(traj_evs[t], traj_evs[u])
                d_tot += d
                b_tot += b
        disagree_score[t] = d_tot / max(b_tot, 1)
        if verbose:
            print(f"pass 0 consensus {t.name}: pairwise_disagree={d_tot}/{b_tot} ({100*disagree_score[t]:.1f}%)", flush=True)

    # Greedy cross-trajectory merge: consensus trajectories (<1.5% disagree) first, longest first
    ev = M.WallEvidence(canvas)
    cuts = {}
    merge_order = sorted(trajs, key=lambda x: (disagree_score[x] >= 0.015, -self_cuts[x]))
    for t in merge_order:
        scans, poses, qual = best[t]
        L0 = self_cuts[t]
        if L0 == 0:
            cuts[t] = 0
            continue
        L = clean_prefix_len(scans[:L0], poses[:L0], qual[:L0], canvas, base_ev=ev)
        L_loo = loo_slip_cut(ev, poses, scans, qual, L)
        if L_loo is not None and L_loo < L:
            if verbose:
                print(f"pass 0 merge {t.name}: leave-one-out slip vs merged map -> cut {L} -> {L_loo}",
                      flush=True)
            L = L_loo
        cuts[t] = L
        _add_traj_ev(ev, scans, poses, qual, L)
        if verbose:
            print(f"pass 0 merge {t.name}: kept [0, {L}) / {len(poses)}", flush=True)

    # Subsequent passes: re-track only incomplete trajectories against the growing trusted map
    for ps in range(1, max(1, passes)):
        incomplete = [t for t in trajs if cuts[t] < len(infos[t])]
        if not incomplete:
            break
        occ_c, known_c = ev.to_grid()
        segs_occ = np.where(known_c, occ_c, 0.0)
        retracked = _track_trajs(incomplete, infos, segs_occ, spawn, verbose=verbose, tag=f"pass {ps}")
        grew = False
        # Rebuild ev cleanly from already-complete trajs, then test/merge retracked trajs
        ev_new = M.WallEvidence(canvas)
        for t in trajs:
            if t not in incomplete:
                scans, poses, qual = best[t]
                _add_traj_ev(ev_new, scans, poses, qual, cuts[t])
        # Score each retracked traj against ev_new (plus its own self consistency)
        cand_cuts = {}
        for t in incomplete:
            scans, poses, qual = retracked[t]
            cand_cuts[t] = clean_prefix_len(scans, poses, qual, canvas, base_ev=ev_new)
        for t in sorted(incomplete, key=lambda x: -max(cand_cuts[x], cuts[x])):
            scans_r, poses_r, qual_r = retracked[t]
            Lr = clean_prefix_len(scans_r, poses_r, qual_r, canvas, base_ev=ev_new)
            scans_b, poses_b, qual_b = best[t]
            Lb = clean_prefix_len(scans_b[:cuts[t]], poses_b[:cuts[t]], qual_b[:cuts[t]], canvas, base_ev=ev_new)
            # ev_new does not contain t yet: cut either candidate at a leave-one-out slip
            for tag_, L_, sc_, po_, qu_ in (("retrack", Lr, scans_r, poses_r, qual_r),
                                            ("kept", Lb, scans_b, poses_b, qual_b)):
                L_loo = loo_slip_cut(ev_new, po_, sc_, qu_, L_)
                if L_loo is not None and L_loo < L_:
                    if verbose:
                        print(f"pass {ps} {t.name}: leave-one-out slip ({tag_}) -> cut {L_} -> {L_loo}",
                              flush=True)
                    if tag_ == "retrack":
                        Lr = L_loo
                    else:
                        Lb = L_loo
            if Lr > Lb:
                best[t] = retracked[t]
                cuts[t] = Lr
                _add_traj_ev(ev_new, scans_r, poses_r, qual_r, Lr)
                grew = True
                if verbose:
                    print(f"pass {ps} {t.name}: improved [0, {Lb}) -> [0, {Lr}) / {len(poses_r)}", flush=True)
            else:
                cuts[t] = Lb
                _add_traj_ev(ev_new, scans_b, poses_b, qual_b, Lb)
                if verbose:
                    print(f"pass {ps} {t.name}: kept [0, {Lb}) / {len(poses_b)} (retrack got {Lr})", flush=True)
        ev = ev_new
        if not grew:
            break

    occ, known = ev.to_grid()
    occ_sz, known_sz, (r0, c0) = M.crop_maze(occ, known, size=size, spawn_canvas=spawn_cell)
    if verbose:
        print(f"final: maze ({size}x{size}) window offset (r0, c0) = {(r0, c0)}; spawn grid cell "
              f"({spawn_cell[0] - r0}, {spawn_cell[1] - c0})", flush=True)
    poses_out = {t.name: best[t][1][:cuts[t]] for t in trajs}
    qual_out = {t.name: best[t][2][:cuts[t]] for t in trajs}
    return {"occ": occ_sz, "known": known_sz, "hit": ev.hit, "miss": ev.miss,
            "poses": poses_out, "quality": qual_out, "offset": (r0, c0),
            "occ_canvas": occ, "known_canvas": known, "maze_size": size,
            "spawn_canvas": spawn_cell, "cuts": {t.name: cuts[t] for t in trajs}}


def frame_agreement(occ_canvas, known_canvas, poses, scans, stride=10):
    """[(frame, fraction of valid columns whose depth matches the map raycast)] every stride."""
    from gridnav import geometry as G
    boxes = G.wall_boxes(np.where(known_canvas, occ_canvas, 0))
    out = []
    for i in range(0, len(poses), stride):
        depth, weight = scans[i][0].astype(float), scans[i][1].astype(float)
        d, _ = G.raycast_boxes(boxes, poses[i])
        m = (weight > 0) & np.isfinite(depth) & (depth < 2.0)
        out.append((i, float(np.mean(np.abs(depth[m] - d[m]) < 0.05 + 0.05 * d[m])) if m.sum() >= 20 else np.nan))
    return out


def loo_agreement(base_ev: M.WallEvidence, poses, scans, qual, end: int, stride: int = 20,
                  min_cols: int = 25, max_depth: float = 2.0, cull: float = 2.3):
    """Leave-one-out frame agreement: [(frame, fraction)] of a trajectory's frames against a
    map built WITHOUT that trajectory (base_ev = the other trajectories' evidence).

    clean_prefix_len() scores frames against a map that already contains the candidate's own
    evidence, so a trajectory that slipped by a whole 0.4 m lattice period largely agrees
    with the walls it painted itself. Here only columns whose ray stays inside cells the
    other trajectories observed count: the column is raycast twice, unknown cells as free and
    as walls, and is informative only when both hit the same surface. A frame with fewer
    than min_cols informative columns is NaN (no independent evidence there)."""
    from gridnav import geometry as G
    occ, known = base_ev.to_grid()
    out = []
    if int((known & (occ > 0.5)).sum()) < 50:
        return out
    occ_f = np.where(known, occ, 0.0)
    occ_w = np.where(known, occ, 1.0)
    boxes_f_all = G.wall_boxes(occ_f)
    boxes_w_all = G.wall_boxes(occ_w)

    def near(boxes, x, y):
        if len(boxes) == 0:
            return boxes
        dx = np.maximum(np.maximum(boxes[:, 0] - x, 0.0), x - boxes[:, 2])
        dy = np.maximum(np.maximum(boxes[:, 1] - y, 0.0), y - boxes[:, 3])
        return boxes[(dx * dx + dy * dy) <= cull * cull]

    for i in range(0, min(end, len(poses)), stride):
        if qual[i] <= 0:
            continue
        x, y = float(poses[i][0]), float(poses[i][1])
        depth, weight = scans[i][0].astype(float), scans[i][1].astype(float)
        d_f, _ = G.raycast_boxes(near(boxes_f_all, x, y), poses[i])
        d_w, _ = G.raycast_boxes(near(boxes_w_all, x, y), poses[i])
        m = ((weight > 0) & np.isfinite(depth) & (depth < max_depth)
             & (np.abs(d_f - d_w) < 0.01) & (d_f < max_depth + 0.3))
        if m.sum() < min_cols:
            out.append((i, np.nan))
            continue
        out.append((i, float(np.mean(np.abs(depth[m] - d_f[m]) < 0.05 + 0.05 * d_f[m]))))
    return out


def persistent_slip(agreement, bad: float = 0.7, window: int = 40, min_window: int = 12,
                    frac: float = 0.6, margin: int = 60) -> int | None:
    """Frame index of the first bad sample from which the disagreement persists: of the next
    `window` informative samples (>= min_window of them), at least `frac` are below `bad`.
    A lattice-period slip keeps disagreeing until the trajectory ends; a transient burst
    (door frames, an error in the other map) recovers within a few hundred frames."""
    vals = [(i, v) for i, v in agreement if np.isfinite(v)]
    for k, (i, v) in enumerate(vals):
        if v >= bad:
            continue
        win = vals[k:k + window]
        if len(win) < min_window:
            break
        if sum(w < bad for _, w in win) >= frac * len(win):
            return max(0, i - margin)
    return None


def loo_slip_cut(base_ev: M.WallEvidence | None, poses, scans, qual, end: int,
                 stride: int = 20) -> int | None:
    """First frame of a sustained disagreement with the other trajectories' map (see
    loo_agreement and persistent_slip), or None if the trajectory never persistently
    disagrees where the others observed. None also when base_ev is empty.
    GRIDNAV_NO_LOO=1 disables the check (A/B comparisons against the pre-2026-12-09 builder)."""
    if base_ev is None or end <= 0 or os.environ.get("GRIDNAV_NO_LOO") == "1":
        return None
    agr = loo_agreement(base_ev, poses, scans, qual, end, stride=stride)
    if not agr:
        return None
    cut = persistent_slip(agr, margin=3 * stride)
    return None if cut is None else int(cut)


def first_slip(agreement, bad=0.7, window=5, need=3, margin=20):
    """Frame index at which tracking is considered slipped: the start of the first window of
    `window` sampled frames with >= `need` below `bad`, minus a margin. None if no slip."""
    vals = [(i, v) for i, v in agreement if np.isfinite(v)]
    for k in range(len(vals) - window + 1):
        win = vals[k:k + window]
        if sum(v < bad for _, v in win) >= need:
            first_bad = next(i for i, v in win if v < bad)
            return max(0, first_bad - margin)
    return None


def _accumulate_cuts(trajs, tracked, cuts, canvas: int):
    ev = M.WallEvidence(canvas)
    for t in trajs:
        scans, poses, qual = tracked[t]
        _add_traj_ev(ev, scans, poses, qual, cuts.get(t, len(poses)))
    return ev


def retrack(data_dir: Path, base_map: Path, verbose=True, size: int | None = None):
    """Re-track ALL frames against a clean base map instead of discarding slipped tails, then
    keep each trajectory's evidence up to the point where its frames stop agreeing with the
    re-tracked map (an automatic, per-trajectory cut instead of a hand-picked one).
    base_map: a gridnav-map.npz whose canvas is trusted (e.g. built from trimmed data)."""
    z = np.load(base_map)
    size = int(size) if size is not None else int(z["occ"].shape[0])
    canvas, spawn, spawn_cell = canvas_spec(size)
    segs = T.MapField(np.where(z["known_canvas"], z["occ_canvas"], 0.0), lattice_fallback=True)
    trajs, infos = _trajectories(data_dir)
    cache, tracked = {}, {}
    for t in trajs:
        t0 = time.time()
        scans = scans_for(t, infos[t], cache, with_vo=False)
        interval = capture_interval(infos[t], scans)
        if interval > 1:
            scans = scans_for(t, infos[t], cache, with_vo=True)
        tracked[t] = (scans, *track_traj(infos[t], scans, segs, start=spawn, interval=interval, tdir=t))
        if verbose:
            print(f"retrack {t.name}: {len(infos[t])} frames, {time.time()-t0:.1f}s", flush=True)

    ev = _accumulate_cuts(trajs, tracked, {}, canvas)     # provisional map from every frame
    occ, known = ev.to_grid()
    cuts = {}
    for t, (scans, poses, qual) in tracked.items():
        cut = first_slip(frame_agreement(occ, known, poses, scans))
        if cut is not None:
            cuts[t] = cut
        if verbose:
            print(f"retrack {t.name}: keep frames [0, {cut if cut is not None else len(poses)})", flush=True)
    if cuts:
        ev = _accumulate_cuts(trajs, tracked, cuts, canvas)
        occ, known = ev.to_grid()
    occ_sz, known_sz, (r0, c0) = M.crop_maze(occ, known, size=size, spawn_canvas=spawn_cell)
    poses = {t.name: (tracked[t][1][:cuts[t]] if t in cuts else tracked[t][1]) for t in trajs}
    qual = {t.name: (tracked[t][2][:cuts[t]] if t in cuts else tracked[t][2]) for t in trajs}
    if verbose:
        print(f"retrack: maze ({size}x{size}) window offset (r0, c0) = {(r0, c0)}", flush=True)
    return {"occ": occ_sz, "known": known_sz, "hit": ev.hit, "miss": ev.miss, "poses": poses,
            "quality": qual, "offset": (r0, c0), "occ_canvas": occ, "known_canvas": known,
            "maze_size": size, "spawn_canvas": spawn_cell,
            "cuts": {t.name: c for t, c in cuts.items()}}


AUTO_BUILD_SIZE = 51          # build canvas used when the maze size is inferred
AUTO_SIZES = range(21, AUTO_BUILD_SIZE + 1, 2)
AUTO_WALL_FRAC = 0.95


def infer_size(occ_canvas, known_canvas, spawn_canvas=None, sizes=AUTO_SIZES,
               thresh: float = AUTO_WALL_FRAC, max_size: int = AUTO_BUILD_SIZE):
    """Infer the true odd maze size directly on the full build canvas.

    For each candidate odd size s < max_size, runs M.crop_maze(..., size=s) to find the
    best-fitting s x s window (r0, c0) on the canvas — avoiding the failure mode where an
    oversized 51x51 crop snaps to the right/top outer wall of a smaller maze instead of
    bottom/left. Picks the smallest s whose 4-side, top+right and bottom+left observed
    borders are >= thresh wall (with >= max(8, 20%) of each half-border observed) and that
    drops <= 2 known open corridor cells compared to the max_size crop.
    Returns (size, (r0, c0), scores)."""
    n = int(occ_canvas.shape[0])
    max_size = min(int(max_size), n)
    cand = np.ones((n, n), dtype=bool)
    cand[1::2, 1::2] = False
    open_kn = known_canvas & cand & (occ_canvas <= 0.5)
    total_open = int(open_kn.sum())
    _, _, (r_max, c_max) = M.crop_maze(occ_canvas, known_canvas, size=max_size,
                                       spawn_canvas=spawn_canvas)
    base_out = total_open - int(open_kn[r_max:r_max + max_size, c_max:c_max + max_size].sum())
    scores = {}
    for s in sizes:
        if s >= max_size:
            break
        _, _, (r0, c0) = M.crop_maze(occ_canvas, known_canvas, size=s, spawn_canvas=spawn_canvas)
        o_raw = occ_canvas[r0:r0 + s, c0:c0 + s]
        k_raw = known_canvas[r0:r0 + s, c0:c0 + s]
        c_raw = cand[r0:r0 + s, c0:c0 + s]
        b4 = np.zeros((s, s), dtype=bool)
        b4[0, :] = b4[-1, :] = b4[:, 0] = b4[:, -1] = True
        b4 &= c_raw
        bk = b4 & k_raw
        n_kn = int(bk.sum())
        n_wl = int((bk & (o_raw > 0.5)).sum())
        tr = np.zeros((s, s), dtype=bool)
        tr[-1, 1:] = True
        tr[1:-1, -1] = True
        tr &= c_raw
        bl = np.zeros((s, s), dtype=bool)
        bl[0, :-1] = True
        bl[1:-1, 0] = True
        bl &= c_raw
        tr_kn = int((tr & k_raw).sum())
        tr_wl = int((tr & k_raw & (o_raw > 0.5)).sum())
        tr_tot = int(tr.sum())
        bl_kn = int((bl & k_raw).sum())
        bl_wl = int((bl & k_raw & (o_raw > 0.5)).sum())
        bl_tot = int(bl.sum())
        extra_out = (total_open - int(open_kn[r0:r0 + s, c0:c0 + s].sum())) - base_out
        wf4 = n_wl / max(1, n_kn)
        wf_tr = tr_wl / max(1, tr_kn)
        wf_bl = bl_wl / max(1, bl_kn)
        scores[int(s)] = {"wall_4side": round(float(wf4), 3),
                          "tr": f"{tr_wl}/{tr_kn}", "bl": f"{bl_wl}/{bl_kn}",
                          "extra_out": int(extra_out)}
        if (extra_out <= 2 and wf4 >= thresh
                and tr_kn >= max(8, tr_tot // 5) and wf_tr >= thresh
                and bl_kn >= max(8, bl_tot // 5) and wf_bl >= thresh):
            return int(s), (int(r0), int(c0)), scores
    return int(max_size), (int(r_max), int(c_max)), scores


def recrop(res: dict, size: int, offset: tuple[int, int] | None = None) -> dict:
    """Re-crop a build result to size x size at offset (default: res['offset']), without
    re-tracking anything."""
    size = int(size)
    r0, c0 = (int(v) for v in (offset if offset is not None else res["offset"]))
    if size == int(res["occ"].shape[0]) and (r0, c0) == tuple(int(v) for v in res["offset"]):
        return res
    o = np.array(res["occ_canvas"][r0:r0 + size, c0:c0 + size], dtype=float, copy=True)
    k = np.array(res["known_canvas"][r0:r0 + size, c0:c0 + size], dtype=bool, copy=True)
    border = np.zeros((size, size), dtype=bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    o[border] = 1
    k[border] = True
    out = dict(res)
    out.update(occ=o, known=k, offset=(r0, c0), maze_size=size)
    return out


def build_auto(data_dir: Path, passes: int = 2, verbose=True, clean: bool = True,
               build_size: int = AUTO_BUILD_SIZE):
    """build() at build_size, then infer the true maze size on the full canvas and crop."""
    res = build(data_dir, passes=passes, verbose=verbose, size=build_size, clean=clean)
    sc = res["spawn_canvas"]
    s, off, scores = infer_size(res["occ_canvas"], res["known_canvas"], spawn_canvas=sc,
                                max_size=build_size)
    if verbose:
        brief = {k: f"{v['wall_4side']:.2f}(TR={v['tr']},eo={v['extra_out']})"
                 for k, v in scores.items()}
        print(f"auto size: canvas evidence {brief} -> maze size {s}x{s} offset {off} "
              f"spawn ({sc[0] - off[0]}, {sc[1] - off[1]})"
              + ("" if s < build_size else " (no smaller outer wall found; using the build size)"),
              flush=True)
    out = recrop(res, s, offset=off)
    out["size_scores"] = scores
    out["build_size"] = int(build_size)
    return out


def preflight(data_dir: Path) -> dict:
    """Check the downloaded exploration data before any (slow) build: a readable 4-view
    target.jpg and, for every traj_* directory, a parseable data_info.json whose images exist.
    Raises FileNotFoundError / ValueError with a readable message; returns a short summary."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data directory {data_dir} does not exist (download the challenge's "
                                "exploration data first)")
    tj = data_dir / "target.jpg"
    img = cv2.imread(str(tj)) if tj.exists() else None
    if img is None:
        raise FileNotFoundError(f"{tj} is missing or unreadable")
    if img.ndim != 3 or img.shape[1] < 4 * 32 or img.shape[1] % 4:
        raise ValueError(f"{tj} has shape {img.shape}; expected 4 side-by-side goal views")
    dirs = sorted(p for p in data_dir.glob("traj_*") if p.is_dir())
    if not dirs:
        raise FileNotFoundError(f"no traj_* directories in {data_dir}")
    trajs = {}
    for t in dirs:
        di = t / "data_info.json"
        if not di.exists():
            raise FileNotFoundError(f"{di} is missing (incomplete download?)")
        try:
            info = json.loads(di.read_text())
        except Exception as e:
            raise ValueError(f"{di} is not valid JSON: {e}") from e
        if not isinstance(info, list) or not info:
            raise ValueError(f"{di} has no frames")
        missing = [e.get("image") for e in info if not (t / str(e.get("image"))).is_file()]
        if missing:
            raise FileNotFoundError(f"{t.name}: {len(missing)}/{len(info)} images missing "
                                    f"(first: {missing[0]})")
        trajs[t.name] = len(info)
    return {"target_shape": list(img.shape), "trajs": trajs}


def data_hashes(data_dir: Path) -> dict:
    """sha256 of target.jpg and every trajectory's data_info.json (cache validity key)."""
    import hashlib
    data_dir = Path(data_dir)
    files = [data_dir / "target.jpg"] + sorted(data_dir.glob("traj_*/data_info.json"))
    return {str(p.relative_to(data_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files if p.exists()}


def save(res, out: Path, build_key: dict | None = None):
    """Write the map npz. With build_key, the key (JSON) is stored for cache validation."""
    extra = {}
    if build_key is not None:
        extra["build_key"] = np.array(json.dumps(build_key, sort_keys=True))
    if "size_scores" in res:
        extra["size_scores"] = np.array(json.dumps(res["size_scores"], sort_keys=True))
    np.savez_compressed(out, **extra, occ=res["occ"], known=res["known"], hit=res["hit"], miss=res["miss"],
                        offset=np.array(res["offset"]), occ_canvas=res["occ_canvas"],
                        known_canvas=res["known_canvas"],
                        maze_size=np.array(res.get("maze_size", res["occ"].shape[0])),
                        spawn_canvas=np.array(res.get("spawn_canvas", ((res["occ_canvas"].shape[0] - 1) // 2,) * 2)),
                        **{f"poses_{k}": v for k, v in res["poses"].items()},
                        **{f"quality_{k}": v for k, v in res.get("quality", {}).items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--size", default="auto",
                    help="maze grid size (odd, e.g. 21..51) or 'auto' (build at 51, infer; default)")
    ap.add_argument("--no-clean", action="store_true")
    ap.add_argument("--retrack", type=Path, metavar="BASE_MAP",
                    help="re-track all frames against this trusted gridnav-map.npz")
    a = ap.parse_args()
    size = None if str(a.size).lower() == "auto" else int(a.size)
    if a.retrack:
        res = retrack(a.data_dir, a.retrack, size=size)
    else:
        preflight(a.data_dir)
        res = build(a.data_dir, a.passes, size=size, clean=not a.no_clean) if size else \
            build_auto(a.data_dir, a.passes, clean=not a.no_clean)
    save(res, a.out)
    occ, known = res["occ"], res["known"]
    for r in range(occ.shape[0] - 1, -1, -1):
        print("".join("#" if occ[r, c] > 0.5 and known[r, c] else ("?" if not known[r, c] else ".")
                      for c in range(occ.shape[1])))


if __name__ == "__main__":
    main()
