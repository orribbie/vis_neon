"""Goal pose from the four goal photos and the wall map.

The photos look along target_yaw + 0, 90, 180, 270 degrees from the goal. We compare
their wall depths with raycasts of the map from every free grid position over a fine
yaw grid (via a precomputed 360-degree range profile per position), then refine.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from . import geometry as G
from . import observe as O

NB = 2880                     # bearings in the 360-degree profile (0.125 degree)
K_CAM = np.array([[92.0, 0.0, 160.0], [0.0, 92.0, 120.0], [0.0, 0.0, 1.0]])


def split_views(img: np.ndarray):
    w = img.shape[1] // 4
    return [img[:, k * w:(k + 1) * w] for k in range(4)]


def target_scans(img: np.ndarray):
    return [O.extract(v, O.TARGET_TOP_K, O.TARGET_BOT_K) for v in split_views(img)]


def _observations(scans, max_range=3.0):
    """Relative bearings (rad, CCW from view 0) and ranges of valid columns."""
    bear, rng, sig = [], [], []
    for k, sc in enumerate(scans):
        m = np.isfinite(sc.depth) & (sc.weight > 0)
        u = np.nonzero(m)[0]
        slope = G.SLOPE[u]
        r = sc.depth[u] * np.sqrt(1 + slope**2)
        keep = r < max_range
        bear.append(k * np.pi / 2 + np.arctan(slope[keep]))
        rng.append(r[keep])
        sig.append(0.004 + 0.035 * r[keep] ** 2)
    return np.concatenate(bear), np.concatenate(rng), np.concatenate(sig)


def range_profile(boxes, x, y, nb: int = NB, max_range: float = 3.5):
    # Cull boxes beyond max_range for fast raycasting on large (41x41, 51x51) maps
    if len(boxes):
        pad = max_range + 0.25
        near = ((boxes[:, 2] >= x - pad) & (boxes[:, 0] <= x + pad)
                & (boxes[:, 3] >= y - pad) & (boxes[:, 1] <= y + pad))
        bx = boxes[near]
    else:
        bx = boxes
    if len(bx) == 0:
        return np.full(nb, G.FAR)
    b = np.arange(nb) * 2 * np.pi / nb
    out = np.empty(nb)
    step = min(720, nb)
    for i0 in range(0, nb, step):
        bb = b[i0:i0 + step]
        c, s = np.cos(bb)[:, None], np.sin(bb)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (bx[None, :, 0] - x) / c
            t2 = (bx[None, :, 2] - x) / c
            t3 = (bx[None, :, 1] - y) / s
            t4 = (bx[None, :, 3] - y) / s
        tmin = np.maximum(np.minimum(t1, t2), np.minimum(t3, t4))
        tmax = np.minimum(np.maximum(t1, t2), np.maximum(t3, t4))
        hit = (tmax >= np.maximum(tmin, 0)) & (tmin > 1e-6)
        out[i0:i0 + step] = np.where(hit, tmin, np.inf).min(1)
    return np.minimum(out, G.FAR)


def score_profile(prof, bear, rng, sig, yaws):
    """Robust cost for each candidate yaw (vector)."""
    nb = len(prof)
    idx = np.round(((yaws[:, None] + bear[None]) % (2 * np.pi)) / (2 * np.pi) * nb).astype(int) % nb
    pred = prof[idx]
    z = (rng[None] - pred) / sig[None]
    z = np.minimum(np.abs(z), 4.0)
    return (z**2).mean(1)


def candidates(occ, known=None):
    """Free grid positions (any '.' cell) as (r, c)."""
    o = np.asarray(occ) > 0.5
    R, C = o.shape
    out = []
    for r in range(1, R - 1):
        for c in range(1, C - 1):
            if not o[r, c] and (known is None or known[r, c]):
                out.append((r, c))
    return out


def localize(occ, img, known=None, yaw_step_deg=0.25, top=5):
    scans = target_scans(img)
    bear, rng, sig = _observations(scans)
    boxes = G.wall_boxes(occ)
    cands = candidates(occ, known)
    # Coarse pass across all free cells (fast even on 51x51), then full-res pass on top 30
    coarse_nb = 720
    coarse_yaws = np.radians(np.arange(0, 360, 1.0))
    coarse = []
    for r, c in cands:
        x, y = G.CELL * c, G.CELL * r
        prof = range_profile(boxes, x, y, nb=coarse_nb)
        cost = score_profile(prof, bear, rng, sig, coarse_yaws)
        i = int(np.argmin(cost))
        coarse.append((float(cost[i]), r, c))
    coarse.sort(key=lambda t: t[0])
    fine_cells = [(r, c) for _, r, c in coarse[:min(40, len(coarse))]]
    yaws = np.radians(np.arange(0, 360, yaw_step_deg))
    results = []
    for r, c in fine_cells:
        x, y = G.CELL * c, G.CELL * r
        prof = range_profile(boxes, x, y, nb=NB)
        cost = score_profile(prof, bear, rng, sig, yaws)
        i = int(np.argmin(cost))
        results.append((float(cost[i]), x, y, float(yaws[i]), (r, c)))
    results.sort(key=lambda t: t[0])
    best = results[0]
    # refine position/yaw continuously around the best cell
    x0, y0, yaw0 = best[1], best[2], best[3]
    bestv = best[0]
    refined = (x0, y0, yaw0)
    for dx in np.linspace(-0.04, 0.04, 9):
        for dy in np.linspace(-0.04, 0.04, 9):
            prof = range_profile(boxes, x0 + dx, y0 + dy, nb=NB)
            yy = yaw0 + np.radians(np.arange(-1.5, 1.51, 0.05))
            cost = score_profile(prof, bear, rng, sig, yy)
            i = int(np.argmin(cost))
            if cost[i] < bestv:
                bestv, refined = float(cost[i]), (x0 + dx, y0 + dy, float(yy[i]))
    return {"pose": refined, "cell": best[4], "cost": bestv,
            "alternatives": [(t[0], t[1], t[2], t[3]) for t in results[:top]],
            "n_obs": int(len(rng))}


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def localize_visual(occ, img: np.ndarray, map_npz: Path, data_dir: Path, *,
                    known=None, yaw_step_deg: float = 0.25, top: int = 10,
                    max_cands: int = 8, verbose: bool = False):
    """Joint Geometric + Visual Target Localization.

    1. Runs depth-profile localize() to obtain top-K geometric candidates.
    2. For each geometrically plausible candidate, gathers nearby high-quality exploration
       keyframes from gridnav-map.npz (poses_traj_*) and matches them against all 4 views
       of target.jpg via RootSIFT (wall_localization.estimate_pose).
    3. Re-ranks look-alike geometric rooms by joint geometric+visual evidence (killing
       symmetry aliasing) and pre-calibrates the sub-centimeter map-frame goal pose offline.
    """
    base = localize(occ, img, known=known, yaw_step_deg=yaw_step_deg, top=max(top, max_cands))
    map_npz, data_dir = Path(map_npz), Path(data_dir)
    if not map_npz.exists() or not data_dir.exists():
        base["visual"] = {"used": False, "reason": "no_data"}
        return base

    z = np.load(map_npz)
    if "offset" not in z.files:
        base["visual"] = {"used": False, "reason": "no_offset"}
        return base
    r0, c0 = int(z["offset"][0]), int(z["offset"][1])

    # Load all tracked exploration trajectories in cropped map coordinates
    trajs = []
    for k in sorted(z.files):
        if not k.startswith("poses_"):
            continue
        tname = k[len("poses_"):]
        tdir = data_dir / tname
        info_path = tdir / "data_info.json"
        if not info_path.exists():
            continue
        info = json.loads(info_path.read_text())
        poses = np.asarray(z[k], dtype=float)
        qkey = f"quality_{tname}"
        qual = np.asarray(z[qkey], dtype=float) if qkey in z.files else np.full(len(poses), 200.0)
        n = min(len(poses), len(info), len(qual))
        if n == 0:
            continue
        xy = np.column_stack([poses[:n, 0] - G.CELL * c0, poses[:n, 1] - G.CELL * r0])
        trajs.append((tname, tdir, info[:n], xy, poses[:n, 2], qual[:n]))

    if not trajs:
        base["visual"] = {"used": False, "reason": "no_trajs"}
        return base

    import wall_localization as WL
    target_feats = [WL.extract_features(v, K_CAM, 0.14) for v in split_views(img)]

    # Build deduplicated candidate list starting from base geometric refined pose
    alts = list(base["alternatives"])[:max_cands]
    if not alts:
        base["visual"] = {"used": False, "reason": "no_alts"}
        return base
    best_geo = float(base["cost"])
    cand_list = [(best_geo, float(base["pose"][0]), float(base["pose"][1]), float(base["pose"][2]), True)]
    for cost, x, y, yaw in alts[1:]:
        if float(cost) <= best_geo + 2.5:
            cand_list.append((float(cost), float(x), float(y), float(yaw), False))

    boxes = G.wall_boxes(occ)
    scans = target_scans(img)
    bear, rng, sig = _observations(scans)

    evaluated = []
    for ci, (gcost, cx, cy, cyaw, is_base) in enumerate(cand_list):
        # Gather nearby well-tracked exploration frames within 0.65 m
        near = []
        for ti, (tname, tdir, info, xy, yaws, qual) in enumerate(trajs):
            d = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
            idx = np.nonzero((d <= 0.65) & (qual >= 100.0))[0]
            for j in idx:
                near.append((float(d[j]), ti, int(j), float(xy[j, 0]), float(xy[j, 1]), float(yaws[j])))
        near.sort(key=lambda t: t[0])

        # Select up to 8 spatially/angularly diverse nearby frames
        picked = []
        for item in near:
            _, ti, j, mx, my, mth = item
            if any(math.hypot(mx - p[3], my - p[4]) < 0.055 and abs(_wrap(mth - p[5])) < 0.22 for p in picked):
                continue
            picked.append(item)
            if len(picked) >= 8:
                break

        obs_list = []
        for dist, ti, j, mx, my, mth in picked:
            _, tdir, info, _, _, _ = trajs[ti]
            im_path = tdir / info[j]["image"]
            frame = cv2.imread(str(im_path))
            if frame is None:
                continue
            f = WL.extract_features(frame, K_CAM, 0.092)
            for v, tf in enumerate(target_feats):
                r = WL.estimate_pose(tf, f)
                if r is None or r["inliers"] < 14:
                    continue
                p = np.asarray(r["pose"], dtype=float)
                cv_, sv_ = math.cos(v * math.pi / 2), math.sin(v * math.pi / 2)
                rel = np.array([cv_ * p[0] - sv_ * p[1], sv_ * p[0] + cv_ * p[1],
                                _wrap(p[2] + v * math.pi / 2)], dtype=float)
                tg = _wrap(mth - rel[2])
                fwd = np.array([math.cos(tg), math.sin(tg)])
                right = np.array([math.sin(tg), -math.cos(tg)])
                gxy = np.array([mx, my]) - rel[0] * right - rel[1] * fwd
                if math.hypot(float(gxy[0]) - cx, float(gxy[1]) - cy) <= 0.22:
                    obs_list.append((float(gxy[0]), float(gxy[1]), tg, int(r["inliers"]), float(r["error"]), dist,
                                     ti))

        vis_inliers = 0
        vis_matches = 0
        vis_trajs = 0               # distinct exploration trajectories behind the agreeing matches
        vis_pose = None
        vis_err = 1.0
        if obs_list:
            def _agree(a, b):
                return math.hypot(a[0] - b[0], a[1] - b[1]) < 0.05 and abs(_wrap(a[2] - b[2])) < 0.10

            best_m = max(obs_list, key=lambda a: sum(b[3] for b in obs_list if _agree(a, b)))
            cluster = [b for b in obs_list if _agree(best_m, b)]
            vis_inliers = int(sum(b[3] for b in cluster))
            vis_matches = len(cluster)
            vis_trajs = len({b[6] for b in cluster})
            vis_err = float(np.median([b[4] for b in cluster]))
            ws = np.array([b[3] / (((b[4] + 0.005) ** 2) * (1.0 + 4.0 * b[5] ** 2)) for b in cluster], dtype=float)
            ws /= ws.sum()
            vx = float(sum(w * b[0] for w, b in zip(ws, cluster)))
            vy = float(sum(w * b[1] for w, b in zip(ws, cluster)))
            vth = float(math.atan2(sum(w * math.sin(b[2]) for w, b in zip(ws, cluster)),
                                   sum(w * math.cos(b[2]) for w, b in zip(ws, cluster))))
            vis_pose = (vx, vy, vth)

        strong = (vis_inliers >= 35 and vis_matches >= 2) or (vis_inliers >= 28 and vis_err < 0.015)
        joint_cost = gcost - min(3.0, 0.025 * vis_inliers) if strong else gcost
        evaluated.append({
            "idx": ci, "geo_cost": gcost, "joint_cost": joint_cost,
            "geo_pose": (cx, cy, cyaw), "vis_pose": vis_pose,
            "vis_inliers": vis_inliers, "vis_matches": vis_matches,
            "vis_err": vis_err, "strong": strong, "is_base": is_base,
            "n_frames": len(picked), "vis_trajs": vis_trajs,
            "near_trajs": len({it[1] for it in near}),
        })
        # Fast exit: if candidate 0 has overwhelming visual confirmation and next candidates
        # are already well separated geometrically (> 0.6 worse), skip scanning remaining rooms.
        if ci == 0 and vis_inliers >= 120 and vis_matches >= 3:
            if len(cand_list) <= 1 or cand_list[1][0] > gcost + 0.6:
                break

    evaluated.sort(key=lambda e: e["joint_cost"])
    win = evaluated[0]
    reranked = not win["is_base"]
    final_pose = win["geo_pose"]
    refined = False
    vis_shift_cm = 0.0

    if win["strong"] and win["vis_pose"] is not None:
        vx, vy, vth = win["vis_pose"]
        # Verify geometric depth consistency & wall clearance at the visually calibrated pose
        prof = range_profile(boxes, vx, vy, nb=NB)
        v_gcost = float(score_profile(prof, bear, rng, sig, np.array([vth]))[0])
        shift = math.hypot(vx - win["geo_pose"][0], vy - win["geo_pose"][1])
        d_yaw = abs(_wrap(vth - win["geo_pose"][2]))
        # Check minimum distance to any wall box (>= 0.065 m so goal is strictly navigable)
        if len(boxes):
            dx_b = np.maximum(np.maximum(boxes[:, 0] - vx, 0.0), vx - boxes[:, 2])
            dy_b = np.maximum(np.maximum(boxes[:, 1] - vy, 0.0), vy - boxes[:, 3])
            wall_clr = float(np.hypot(dx_b, dy_b).min())
        else:
            wall_clr = 1.0
        ok_shift = (shift <= 0.10 and d_yaw <= 0.14) or reranked
        if ok_shift and wall_clr >= 0.065 and v_gcost <= max(win["geo_cost"] * 1.8 + 0.8, 2.5):
            final_pose = (vx, vy, vth)
            refined = True
            vis_shift_cm = 100.0 * shift

    cell = (int(round(final_pose[1] / G.CELL)), int(round(final_pose[0] / G.CELL)))
    out = dict(base)
    out["pose"] = final_pose
    out["cell"] = cell
    out["cost"] = float(win["geo_cost"])
    out["visual"] = {
        "used": True,
        "refined": refined,
        "reranked": reranked,
        "vis_inliers": int(win["vis_inliers"]),
        "vis_matches": int(win["vis_matches"]),
        "vis_err": round(float(win["vis_err"]), 4),
        # Independence of the confirmation: keyframes posed by one trajectory share its slips
        "vis_trajs": int(win["vis_trajs"]),
        "near_trajs": int(win["near_trajs"]),
        "vis_shift_cm": round(float(vis_shift_cm), 2),
        "geo_pose": [round(float(v), 4) for v in win["geo_pose"]],
        "cands_checked": len(evaluated),
    }
    if verbose:
        print(f"visual target: refined={refined} reranked={reranked} inl={win['vis_inliers']} "
              f"matches={win['vis_matches']} shift={vis_shift_cm:.2f}cm cands={len(evaluated)}", flush=True)
    return out
