"""Visual loop-closure anchored SLAM map completer.

Given an initial clean gridnav-map.npz (e.g. covering ~80% of a large 41x41 or 51x51 maze
from clean trajectory prefixes), this script:
  1. Extracts RootSIFT features + compact Mini-VLAD descriptors across all exploration frames
     (in parallel across CPU cores).
  2. Finds high-confidence visual loop-closure anchors linking unmapped trajectory tails to
     already-posed clean frames (verified by BOTH RootSIFT 2D rigid alignment AND depth-scan
     agreement against the trusted map).
  3. Tracks forward and backward from verified anchors with wall-scrape VO + 1D azimuthal
     correlation + MapField(lattice_fallback=True), keeping only high-agreement frames.
  4. Iterates 2-3 rounds as the trusted map grows, saving the completed gridnav-map.npz.

    python source/gridnav/complete_map.py --challenge 70594c50463a --size 51
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source"))

from gridnav import build_map as BM, geometry as G, mapping as M, observe as O, track as T, vo as V  # noqa: E402
import wall_localization as WL  # noqa: E402

K_CAM = np.array([[92.0, 0.0, 160.0], [0.0, 92.0, 120.0], [0.0, 0.0, 1.0]])


def coarse_dyaw_1d(img_prev, img_cur, max_rad=1.05):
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


def _extract_sift_batch(args):
    """Worker: extract compact RootSIFT descriptors (subsampled) for VLAD indexing."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    tdir, names = args
    sift = cv2.SIFT_create(nfeatures=250, contrastThreshold=0.02, edgeThreshold=12)
    out = []
    for name in names:
        img = cv2.imread(str(tdir / name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            out.append(None)
            continue
        _, des = sift.detectAndCompute(img, None)
        if des is None or len(des) == 0:
            out.append(None)
        else:
            des = des / np.maximum(des.sum(axis=1, keepdims=True), 1e-12)
            out.append(np.sqrt(des).astype(np.float32))
    return out


def build_vlad_index(data_dir: Path, trajs: list[Path], infos: dict, stride: int = 2, n_clusters: int = 32):
    """Build compact (N, n_clusters*128) L2-normalized VLAD vectors for every `stride` frame."""
    t0 = time.time()
    keys = []  # (traj_name, frame_idx)
    tasks = []
    for t in trajs:
        info = infos[t]
        idxs = list(range(0, len(info), stride))
        names = [info[i]["image"] for i in idxs]
        keys.extend((t.name, i) for i in idxs)
        # split into chunks of 300 for parallel extraction
        for j in range(0, len(names), 300):
            tasks.append((t, names[j:j + 300]))
    descs = []
    with ProcessPoolExecutor(max_workers=min(10, max(1, len(tasks)))) as ex:
        for batch in ex.map(_extract_sift_batch, tasks):
            descs.extend(batch)
    # Fit MiniBatchKMeans on random subset of descriptors
    rng = np.random.default_rng(42)
    sample = []
    for d in descs[::max(1, len(descs) // 600)]:
        if d is not None:
            sample.append(d)
    stacked = np.vstack(sample)
    if len(stacked) > 40000:
        stacked = stacked[rng.choice(len(stacked), 40000, replace=False)]
    km = MiniBatchKMeans(n_clusters=n_clusters, batch_size=2048, n_init=3, random_state=42).fit(stacked)
    centers = km.cluster_centers_.astype(np.float32)
    vlads = np.zeros((len(descs), n_clusters * 128), dtype=np.float32)
    for idx, d in enumerate(descs):
        if d is None or len(d) == 0:
            continue
        lbl = km.predict(d)
        v = np.zeros((n_clusters, 128), dtype=np.float32)
        for k in range(n_clusters):
            m = lbl == k
            if m.any():
                s = (d[m] - centers[k]).sum(axis=0)
                nrm = np.linalg.norm(s)
                if nrm > 1e-9:
                    v[k] = s / nrm
        vr = v.ravel()
        vr = np.sign(vr) * np.sqrt(np.abs(vr))
        nrm = np.linalg.norm(vr)
        if nrm > 1e-9:
            vlads[idx] = vr / nrm
    print(f"VLAD index: {len(keys)} frames (dim {vlads.shape[1]}) in {time.time()-t0:.1f}s", flush=True)
    return keys, vlads


def wl_to_world_pose(ref_pose, wl_pose):
    """Given ref world pose (x, y, th) and wall_localization pose [right, forward, yaw]
    (query in ref frame), return query world pose (x, y, th)."""
    rx, ry, rth = ref_pose
    right, fwd, dyaw = float(wl_pose[0]), float(wl_pose[1]), float(wl_pose[2])
    lat = -right
    c, s = math.cos(rth), math.sin(rth)
    return np.array([rx + c * fwd - s * lat, ry + s * fwd + c * lat, T.wrap(rth + dyaw)], dtype=float)


def scan_agreement(boxes, pose, sc):
    d, _ = G.raycast_boxes(boxes, pose)
    m = (sc.weight > 0) & np.isfinite(sc.depth) & (sc.depth < 2.0)
    if m.sum() < 25:
        return 0.0
    return float(np.mean(np.abs(sc.depth[m] - d[m]) < 0.05 + 0.05 * d[m]))


def track_segment(tdir: Path, info, start_idx: int, start_pose, direction: int, max_steps: int,
                  field, boxes, interval: int = 5, stop_on_bad: bool = True, known_mask=None):
    """Track forward (+1) or backward (-1) from (start_idx, start_pose), stopping on sustained
    disagreement with the known map (boxes) or on entering already-well-known frames."""
    tr = T.Tracker(start_pose, cov=np.diag([0.015**2, 0.015**2, 0.025**2]))
    odo = T.FrameOdometry(interval=interval) if interval > 1 else None
    search_rad = 0.45 if interval >= 5 else 0.3

    img0 = cv2.imread(str(tdir / info[start_idx]["image"]))
    sc0 = O.extract(img0)
    prev_orb = V.features(img0, sc0) if interval > 1 else None
    prev_img = img0
    prev_sc = sc0
    prev_sift = None

    out = [(start_idx, start_pose.copy(), sc0, 100.0)]
    bad_streak = 0
    for step in range(1, max_steps + 1):
        i = start_idx + direction * step
        if i < 0 or i >= len(info):
            break
        if known_mask is not None and known_mask[i]:
            # Reached already-known region cleanly
            break
        img = cv2.imread(str(tdir / info[i]["image"]))
        sc = O.extract(img)
        q, sg, _ = T.scan_points(sc)
        edges, _ = T.scan_edges(sc)
        if interval == 1:
            pose_start, cov_start = tr.pose.copy(), tr.cov.copy()
            # Action in info[i] took i-1 -> i; for backward step i+1 -> i we invert it
            act_bits = T.action_bits(info[i]["action"]) if direction > 0 else T.action_bits(info[i + 1]["action"])
            if direction > 0:
                tr.predict(act_bits)
            else:
                v, w = T.motion(act_bits)
                tr.predict_delta(np.array([-v, 0.0, -w]), np.diag([0.008**2, 0.004**2, 0.015**2]))
            inf = T.robust_update(tr, q, sg, field) if len(q) > 10 else {"n": 0, "lost": True}
            min_d = float(np.nanmin(sc.depth)) if np.isfinite(sc.depth).any() else 9.0
            if len(q) > 10 and (inf.get("recovered") or inf.get("lost") or inf.get("rms", 0) > 1.3 or min_d < 0.11):
                mo, no = V.relative_motion(V.features(prev_img, prev_sc), V.features(img, sc))
                if mo is not None and no >= 15 and abs(mo[0]) < 0.08 and abs(mo[1]) < 0.05 and abs(mo[2]) < 0.35:
                    sv = 0.003 + 0.03 / np.sqrt(no)
                    tr.pose, tr.cov = pose_start.copy(), cov_start.copy()
                    tr.predict_delta(mo, np.diag([sv**2, sv**2, (0.004 + 0.08 / np.sqrt(no)) ** 2]))
                    inf = T.robust_update(tr, q, sg, field)
            qual_i = 0.0 if inf.get("lost") else float(inf["n"])
        else:
            fo = V.features(img, sc)
            front = sc.depth[100:220]
            front_d = float(np.nanmin(front)) if np.isfinite(front).any() else 9.0
            mid = sc.depth[140:180]
            mid_d = float(np.nanmedian(mid)) if np.isfinite(mid).any() else 9.0
            scrape = (front_d < 0.13) or (mid_d < 0.16) or (len(q) < 20)
            # Action prior (for forward; for backward invert forward action of step i+1)
            if direction > 0:
                prev_a = info[i - 1]["action"][0]
                cur_a = info[i]["action"][0]
                nxt_a = info[i + 1]["action"][0] if i + 1 < len(info) else "IDLE"
                mean, cov = BM._clean_prior_multi(odo, interval, prev_a, cur_a, nxt_a)
                if scrape and cur_a == "FORWARD":
                    mean = np.array([0.055, 0.0, 0.0])
                    cov = np.diag([0.055**2, 0.025**2, 0.25**2])
            else:
                j = i + 1
                prev_a = info[j - 1]["action"][0] if j > 0 else "IDLE"
                cur_a = info[j]["action"][0]
                nxt_a = info[j + 1]["action"][0] if j + 1 < len(info) else "IDLE"
                mf, cov = BM._clean_prior_multi(odo, interval, prev_a, cur_a, nxt_a)
                if scrape and cur_a == "FORWARD":
                    mf = np.array([0.055, 0.0, 0.0])
                    cov = np.diag([0.055**2, 0.025**2, 0.25**2])
                # Inverse rigid 2D transform of (fwd, lat, dth)
                c, s = math.cos(-mf[2]), math.sin(-mf[2])
                mean = np.array([-(c * mf[0] - s * mf[1]), -(s * mf[0] + c * mf[1]), -mf[2]])
            clear_ahead = mid_d > 0.35
            is_straight_fwd = (prev_a == "FORWARD" and cur_a == "FORWARD" and clear_ahead and not scrape)
            exp_fwd = (0.03 * interval) * direction
            mo, no = V.relative_motion(prev_orb, fo)
            max_rot = 1.10 if scrape else 0.45
            lo_f = -0.21 if direction < 0 else -0.05
            hi_f = 0.05 if direction < 0 else 0.21

            def ok_vo(m):
                return m is not None and (lo_f <= m[0] <= hi_f and abs(m[1]) <= 0.08 and abs(m[2]) <= max_rot)

            orb_min = 12 if scrape else 18
            orb_good = ok_vo(mo) and (no >= 28 or (no >= orb_min and (not is_straight_fwd or abs(mo[0] - exp_fwd) < 0.045)))
            if orb_good:
                sv = 0.004 + 0.045 / np.sqrt(no)
                mean, cov = mo, np.diag([sv**2, sv**2, (0.004 + 0.10 / np.sqrt(no)) ** 2])
                prev_sift = None
            else:
                if prev_sift is None:
                    prev_sift = WL.extract_features(prev_img, K_CAM, 0.092)
                cur_sift = WL.extract_features(img, K_CAM, 0.092)
                rs = WL.estimate_pose(prev_sift, cur_sift)
                ms = np.array([rs["pose"][1], -rs["pose"][0], rs["pose"][2]]) if rs else None
                sift_min = 7 if scrape else (9 if is_straight_fwd else 12)
                sift_good = rs is not None and ok_vo(ms) and (
                    rs["inliers"] >= 18 or (rs["inliers"] >= sift_min and (not is_straight_fwd or (abs(ms[0] - exp_fwd) < 0.045 and abs(ms[2]) < 0.08)))
                )
                if sift_good:
                    ni = rs["inliers"]
                    sv = 0.005 + 0.055 / np.sqrt(ni)
                    mean, cov = ms, np.diag([sv**2, sv**2, (0.005 + 0.12 / np.sqrt(ni)) ** 2])
                elif scrape:
                    dy, corr = coarse_dyaw_1d(prev_img, img)
                    if corr > 0.35:
                        mean = np.array([0.05 * direction if cur_a == "FORWARD" else 0.0, 0.0, dy])
                        cov = np.diag([0.06**2, 0.03**2, 0.18**2])
                prev_sift = cur_sift
            tr.predict_delta(mean, cov)
            prev_orb = fo
            if len(q) > 10:
                inf = T.multi_update(tr, q, sg, field, search=search_rad, edges=edges, allow_recovery=True)
                qual_i = 0.0 if inf.get("lost") else float(inf["n"])
            else:
                qual_i = 0.0
        prev_img = img
        prev_sc = sc
        # Check consistency against existing known walls if in a mapped area
        if stop_on_bad and len(q) >= 20:
            # Check if pose jumped wildly or has sustained high rms
            if qual_i == 0 or tr.last.get("rms", 0) > 2.2:
                bad_streak += 1
            else:
                bad_streak = 0
            if bad_streak >= 3:
                out = out[:-2] if len(out) > 2 else out[:1]
                break
        out.append((i, tr.pose.copy(), sc, qual_i))
    return out


def complete(data_dir: Path, cache_dir: Path, size: int = 51, rounds: int = 3, stride: int = 2):
    t_start = time.time()
    z = np.load(cache_dir / "gridnav-map.npz")
    canvas, spawn, spawn_cell = BM.canvas_spec(size)
    trajs, infos = BM._trajectories(data_dir)
    tmap = {t.name: t for t in trajs}

    # Initialize per-trajectory pose arrays (NaN = unmapped) and clean masks from existing map
    poses = {}
    qual = {}
    known_f = {}
    intervals = {}
    ev = M.WallEvidence(canvas)
    ev.hit[:] = z["hit"]
    ev.miss[:] = z["miss"]
    for t in trajs:
        n = len(infos[t])
        P = np.full((n, 3), np.nan)
        Q = np.zeros(n)
        km = np.zeros(n, dtype=bool)
        if f"poses_{t.name}" in z.files:
            p0 = z[f"poses_{t.name}"]
            m = min(len(p0), n)
            P[:m] = p0[:m]
            km[:m] = np.isfinite(p0[:m, 0])
            Q[:m] = z[f"quality_{t.name}"][:m] if f"quality_{t.name}" in z.files else 100.0
        poses[t.name], qual[t.name], known_f[t.name] = P, Q, km
        # detect interval quickly from first 200 frames
        sub_scans = []
        for e in infos[t][:min(200, n)]:
            sc = O.extract(cv2.imread(str(t / e["image"])))
            sub_scans.append((sc.depth.astype(np.float32), sc.weight.astype(np.float32), sc.top.astype(np.float32)))
        intervals[t.name] = BM.capture_interval(infos[t][:len(sub_scans)], sub_scans)
    print("Initial clean frames:", {k: f"{int(v.sum())}/{len(v)}" for k, v in known_f.items()}, flush=True)

    keys, vlads = build_vlad_index(data_dir, trajs, infos, stride=stride)
    key_to_idx = {k: idx for idx, k in enumerate(keys)}
    feat_cache = {}

    def get_wl_feat(tname, i):
        k = (tname, i)
        if k not in feat_cache:
            img = cv2.imread(str(tmap[tname] / infos[tmap[tname]][i]["image"]))
            feat_cache[k] = WL.extract_features(img, K_CAM, 0.092)
        return feat_cache[k]

    for rd in range(rounds):
        occ_c, known_c = ev.to_grid()
        occ_kn = np.where(known_c, occ_c, 0.0)
        boxes = G.wall_boxes(occ_kn)
        field = T.MapField(occ_kn, lattice_fallback=True)
        cand_mask = np.ones((size, size), dtype=bool)
        cand_mask[1::2, 1::2] = False
        occ_sz, known_sz, _ = M.crop_maze(occ_c, known_c, size=size, spawn_canvas=spawn_cell)
        cov_pct = 100.0 * (known_sz & cand_mask).sum() / cand_mask.sum()
        print(f"\n=== Round {rd}: wall coverage {cov_pct:.1f}% ===", flush=True)

        # Partition VLAD keys into known vs unknown
        kn_idxs = [idx for idx, (tn, fi) in enumerate(keys) if known_f[tn][fi]]
        uk_idxs = [idx for idx, (tn, fi) in enumerate(keys) if not known_f[tn][fi]]
        if not uk_idxs:
            print("All frames already mapped!", flush=True)
            break
        V_kn = vlads[kn_idxs]
        V_uk = vlads[uk_idxs]
        sims = V_uk @ V_kn.T  # (N_uk, N_kn)

        # Find verified visual loop-closure anchors per trajectory
        anchors_by_traj = {t.name: [] for t in trajs}
        # Only test every 3rd unknown VLAD frame (every ~6 frames) to be super fast
        order = np.argsort(-sims.max(axis=1))
        checked_per_traj = {t.name: set() for t in trajs}
        n_anchors = 0
        for row in order:
            best_sim = float(sims[row].max())
            if best_sim < 0.28:
                break
            tn, fi = keys[uk_idxs[row]]
            # Skip if we already have an anchor within 25 frames
            if any(abs(fi - a[0]) < 25 for a in anchors_by_traj[tn]):
                continue
            if fi in checked_per_traj[tn]:
                continue
            checked_per_traj[tn].add(fi)
            top_k = np.argsort(-sims[row])[:3]
            q_feat = get_wl_feat(tn, fi)
            q_img = cv2.imread(str(tmap[tn] / infos[tmap[tn]][fi]["image"]))
            q_sc = O.extract(q_img)
            for c_pos in top_k:
                if float(sims[row, c_pos]) < 0.25:
                    continue
                rtn, rfi = keys[kn_idxs[c_pos]]
                r_feat = get_wl_feat(rtn, rfi)
                res = WL.estimate_pose(r_feat, q_feat)
                if res is None or res["inliers"] < 16 or res["error"] > 0.03:
                    continue
                cand_pose = wl_to_world_pose(poses[rtn][rfi], res["pose"])
                # Refine cand_pose against the trusted MapField and verify scan agreement!
                q_pts, sg, _ = T.scan_points(q_sc)
                if len(q_pts) < 20:
                    continue
                tr_chk = T.Tracker(cand_pose, cov=np.diag([0.03**2, 0.03**2, 0.05**2]))
                inf = tr_chk.update(q_pts, sg, field)
                if inf["n"] < 25 or inf["rms"] > 1.4:
                    continue
                agr = scan_agreement(boxes, tr_chk.pose, q_sc)
                if agr >= 0.88:
                    # Reject false reused-texture single-frame anchors: verify neighbor frame fi+2
                    # also matches the map consistently when tracked 2 steps from tr_chk.pose!
                    if fi + 2 < len(infos[tmap[tn]]):
                        chk_seg = track_segment(tmap[tn], infos[tmap[tn]], fi, tr_chk.pose.copy(), +1, 2,
                                                field=field, boxes=boxes, interval=intervals[tn], stop_on_bad=False)
                        if len(chk_seg) < 3 or scan_agreement(boxes, chk_seg[-1][1], chk_seg[-1][2]) < 0.85:
                            continue
                    anchors_by_traj[tn].append((fi, tr_chk.pose.copy(), res["inliers"], agr))
                    n_anchors += 1
                    break
        print(f"Round {rd}: found {n_anchors} verified loop-closure anchors: "
              + str({k: len(v) for k, v in anchors_by_traj.items()}), flush=True)
        if n_anchors == 0:
            break

        # Track forward and backward from each anchor, verify each segment, and merge into ev!
        added_total = 0
        for t in trajs:
            anchs = sorted(anchors_by_traj[t.name], key=lambda x: x[0])
            if not anchs:
                continue
            for fi, apose, inl, agr in anchs:
                if known_f[t.name][fi]:
                    continue
                for direction in (+1, -1):
                    seg = track_segment(t, infos[t], fi, apose, direction, max_steps=350,
                                        field=field, boxes=boxes, interval=intervals[t.name],
                                        known_mask=known_f[t.name])
                    if len(seg) < 5:
                        continue
                    # Validate segment against current map: check contradiction rate + self-agreement
                    ev_tmp = BM._copy_ev(ev)
                    for idx_f, p_f, sc_f, q_f in seg:
                        if q_f > 0:
                            ev_tmp.add_scan(p_f, sc_f.depth, sc_f.weight, w_scale=1.0 if q_f >= 60 else 0.3)
                    occ_t, known_t = ev_tmp.to_grid()
                    boxes_t = G.wall_boxes(np.where(known_t, occ_t, 0.0))
                    # Check agreement every 5th frame of the segment; trim at first bad window!
                    good_len = 0
                    bad_cnt = 0
                    for k_s, (idx_f, p_f, sc_f, q_f) in enumerate(seg):
                        if k_s % 5 == 0:
                            ag = scan_agreement(boxes_t, p_f, sc_f)
                            if ag < 0.72:
                                bad_cnt += 1
                                if bad_cnt >= 2:
                                    break
                            else:
                                bad_cnt = 0
                                good_len = k_s + 1
                        else:
                            if bad_cnt == 0:
                                good_len = k_s + 1
                    keep_seg = seg[:max(0, good_len - (10 if bad_cnt >= 2 else 0))]
                    if len(keep_seg) < 5:
                        continue
                    # Check contradictions didn't jump
                    ev_chk = BM._copy_ev(ev)
                    for idx_f, p_f, sc_f, q_f in keep_seg:
                        if q_f > 0 and not known_f[t.name][idx_f]:
                            ev_chk.add_scan(p_f, sc_f.depth, sc_f.weight, w_scale=1.0 if q_f >= 60 else 0.3)
                    hit, miss = ev_chk.hit, ev_chk.miss
                    nobs = int(((hit + miss) > 1.5).sum())
                    contra = int(((hit > 2) & (miss > 2) & (np.minimum(hit, miss) > 0.3 * np.maximum(hit, miss))).sum())
                    if nobs > 0 and contra / nobs > 0.048:
                        continue
                    # Accept segment!
                    ev = ev_chk
                    for idx_f, p_f, sc_f, q_f in keep_seg:
                        if not known_f[t.name][idx_f]:
                            poses[t.name][idx_f] = p_f
                            qual[t.name][idx_f] = q_f
                            known_f[t.name][idx_f] = True
                            added_total += 1
        print(f"Round {rd}: added {added_total} newly verified frames -> "
              + str({k: f"{int(v.sum())}/{len(v)}" for k, v in known_f.items()}), flush=True)
        if added_total < 30:
            break

    occ, known = ev.to_grid()
    occ_sz, known_sz, (r0, c0) = M.crop_maze(occ, known, size=size, spawn_canvas=spawn_cell)
    cand_mask = np.ones((size, size), dtype=bool)
    cand_mask[1::2, 1::2] = False
    cov_pct = 100.0 * (known_sz & cand_mask).sum() / cand_mask.sum()
    print(f"\nCompleted in {time.time()-t_start:.1f}s | wall coverage={cov_pct:.1f}% | "
          f"offset={(r0, c0)}, spawn={(spawn_cell[0]-r0, spawn_cell[1]-c0)}", flush=True)

    # Save completed map (keep poses arrays with NaNs filtered only for contiguous prefix?
    # Note: quality.py iterates over poses_* and skips NaN if we handle it, or save only valid indices?
    # Better: save full-length poses where unmapped frames stay NaN, and make quality.py skip NaN poses!)
    res = {"occ": occ_sz, "known": known_sz, "hit": ev.hit, "miss": ev.miss,
           "poses": poses, "quality": qual, "offset": (r0, c0),
           "occ_canvas": occ, "known_canvas": known, "maze_size": size,
           "spawn_canvas": spawn_cell}
    BM.save(res, cache_dir / "gridnav-map.npz")
    for p in cache_dir.glob("gridnav-mission*.json"):
        p.unlink()
    for p in cache_dir.glob("gridnav-quality*.json"):
        p.unlink()
    print(f"Saved {cache_dir / 'gridnav-map.npz'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--challenge", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    complete(ROOT / "data" / a.challenge, ROOT / "cache" / a.challenge, size=a.size,
             rounds=a.rounds, stride=a.stride)


if __name__ == "__main__":
    main()
