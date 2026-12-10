"""Upgraded hybrid visual odometry (vo_v2) for monocular wall-depth RGB frames.

Addresses five concrete weaknesses of naive ORB in vo.py:
  1. Spatial clumping -> 4x2 grid-bucketed CLAHE-enhanced FAST/ORB extraction ensures
     keypoints spread across left, center, and right walls (well-conditioned yaw + fwd).
  2. Low-contrast dark walls -> CLAHE local contrast normalization boosts texture repeatability.
  3. Straight-corridor foreshortening -> Forward-backward Pyramidal KLT optical flow
     (cv2.calcOpticalFlowPyrLK) tracks subpixel wall corners smoothly where binary BRIEF
     patches fail, running ~10x faster than RootSIFT fallback.
  4. One-way noisy matching -> Mutual cross-checked Lowe-ratio matching + distance-consistency
     pre-filtering (|d_A - d_B| <= tol) before hypothesis scoring.
  5. Unweighted RANSAC -> Inverse-variance depth weighting (1/sigma^2) + MSAC truncated
     quadratic scoring + 3-iteration Cauchy IRLS rigid 2D refinement + spread check.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import geometry as G
from .observe import Scan

_clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
_orb = cv2.ORB_create(nfeatures=900, scaleFactor=1.2, nlevels=5, edgeThreshold=10,
                      patchSize=15, fastThreshold=7)
_bf = cv2.BFMatcher(cv2.NORM_HAMMING)


def _wall_mask(scan: Scan, max_depth: float = 2.0) -> np.ndarray:
    """Binary uint8 mask covering valid interior wall pixels away from depth discontinuities."""
    d = scan.depth
    mask = np.zeros((G.HEIGHT, G.WIDTH), dtype=np.uint8)
    for ui in range(2, G.WIDTH - 2):
        dd = d[ui - 2:ui + 3]
        if not np.all(np.isfinite(dd)):
            continue
        dm = float(dd.mean())
        if dm > max_depth or dm < 0.04 or float(np.ptp(dd)) > 0.05 * dm + 0.01:
            continue
        top = int(np.ceil(G.top_row(dm))) + 3
        bot = int(np.floor(G.bottom_row(dm))) - 3
        if bot > top + 4:
            mask[max(0, top):min(G.HEIGHT, bot), ui] = 255
    return mask


def _pixel_to_metric(uv: np.ndarray, scan: Scan, max_depth: float = 2.0):
    """Project (N, 2) pixel coords (u, v) to ground-plane (fwd, lat) + uncertainty sigma."""
    d = scan.depth
    pts, sigs, keep = [], [], []
    for idx, (u, v) in enumerate(uv):
        ui = int(round(u - 0.5))
        if not (2 <= ui < G.WIDTH - 2):
            continue
        dd = d[ui - 2:ui + 3]
        if not np.all(np.isfinite(dd)):
            continue
        dm = float(dd.mean())
        if dm > max_depth or dm < 0.04 or float(np.ptp(dd)) > 0.05 * dm + 0.01:
            continue
        top, bot = G.top_row(dm), G.bottom_row(dm)
        if not (top + 2.5 < v < bot - 2.5):
            continue
        z = float(np.interp(u - 0.5, np.arange(ui - 2, ui + 3), dd))
        slope = -(u - G.CX) / G.FX
        # Inverse-depth quantization + 0.5 px bearing noise model
        sig_z = 0.004 + 0.018 * (z * z)
        sig_lat = 0.003 + 0.008 * z
        pts.append((z, z * slope))
        sigs.append(float(np.hypot(sig_z, sig_lat)))
        keep.append(idx)
    if not pts:
        return np.zeros((0, 2), float), np.zeros(0, float), np.zeros(0, int)
    return np.asarray(pts, float), np.asarray(sigs, float), np.asarray(keep, int)


def _bucket_keypoints(kps, desc, cols: int = 4, rows: int = 2, per_cell: int = 60):
    """Keep top-response keypoints per spatial bucket so features span the entire FOV."""
    if not kps or desc is None:
        return [], None
    buckets = {}
    cw = G.WIDTH / cols
    ch = G.HEIGHT / rows
    for idx, kp in enumerate(kps):
        bx = min(cols - 1, max(0, int(kp.pt[0] / cw)))
        by = min(rows - 1, max(0, int(kp.pt[1] / ch)))
        buckets.setdefault((bx, by), []).append((kp.response, idx))
    sel = []
    for items in buckets.values():
        items.sort(reverse=True)
        sel.extend(i for _, i in items[:per_cell])
    sel.sort()
    return [kps[i] for i in sel], desc[sel]


def features(img: np.ndarray, scan: Scan, max_depth: float = 2.0):
    """Extract CLAHE-enhanced, spatially bucketed ORB + KLT-ready frame bundle."""
    gray_raw = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = _clahe.apply(gray_raw)
    mask = _wall_mask(scan, max_depth=max_depth)
    kps, desc = _orb.detectAndCompute(gray, mask)
    kps, desc = _bucket_keypoints(kps, desc, cols=4, rows=2, per_cell=65)
    if desc is None or not kps:
        pts = np.zeros((0, 2), float)
        sigs = np.zeros(0, float)
        ds = np.zeros((0, 32), np.uint8)
        uv = np.zeros((0, 2), np.float32)
    else:
        uv_all = np.array([kp.pt for kp in kps], dtype=np.float32)
        pts, sigs, keep = _pixel_to_metric(uv_all, scan, max_depth=max_depth)
        ds = desc[keep] if len(keep) else np.zeros((0, 32), np.uint8)
        uv = uv_all[keep] if len(keep) else np.zeros((0, 2), np.float32)
    return {
        "pts": pts,
        "sig": sigs,
        "desc": ds,
        "uv": uv,
        "gray": gray,
        "mask": mask,
        "scan": scan,
        "max_depth": max_depth,
    }


def _fit_weighted(a: np.ndarray, b: np.ndarray, w: np.ndarray | None = None):
    """Weighted rigid 2D transform minimizing sum w_i ||R a_i + t - b_i||^2."""
    if w is None:
        w = np.ones(len(a), float)
    w = w / max(float(w.sum()), 1e-12)
    ca = (a * w[:, None]).sum(0)
    cb = (b * w[:, None]).sum(0)
    A = a - ca
    B = b - cb
    H = (A * w[:, None]).T @ B
    th = float(np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1]))
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]])
    t = cb - R @ ca
    return th, t


def _solve_rigid_msac(A: np.ndarray, B: np.ndarray, sigA: np.ndarray, sigB: np.ndarray,
                      iters: int = 220, seed: int = 0):
    """Depth-weighted MSAC + 3-step Cauchy IRLS for rigid 2D motion B -> A."""
    n = len(A)
    if n < 6:
        return None, 0, 99.0
    sigma = np.sqrt(sigA * sigA + sigB * sigB)
    thr = np.clip(2.8 * sigma + 0.008, 0.012, 0.065)
    w_inv = 1.0 / np.maximum(sigma, 0.005) ** 2

    rng = np.random.default_rng(seed)
    best_mask, best_score = None, -1.0
    max_trials = min(iters, max(80, 5 * n))
    for _ in range(max_trials):
        i, j = rng.choice(n, 2, replace=False)
        da = A[j] - A[i]
        db = B[j] - B[i]
        la = float(np.hypot(da[0], da[1]))
        lb = float(np.hypot(db[0], db[1]))
        # Distance-preserving geometric pre-filter rejects bad pairs in O(1)
        if min(la, lb) < 0.04 or abs(la - lb) > thr[i] + thr[j]:
            continue
        th = float(np.arctan2(da[1], da[0]) - np.arctan2(db[1], db[0]))
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, -s], [s, c]])
        t = 0.5 * ((A[i] - R @ B[i]) + (A[j] - R @ B[j]))
        err = np.linalg.norm(B @ R.T + t - A, axis=1)
        inl = err < thr
        if inl.sum() < 6:
            continue
        # MSAC truncated quadratic score (rewards tight fits over barely-inside outliers)
        score = float(np.maximum(0.0, 1.0 - (err / thr) ** 2).sum())
        if score > best_score:
            best_score, best_mask = score, inl

    if best_mask is None or best_mask.sum() < 6:
        return None, 0, 99.0

    # 3-iteration Cauchy IRLS refinement with depth uncertainty weights
    mask = best_mask
    th, t = 0.0, np.zeros(2)
    for _ in range(3):
        if mask.sum() < 6:
            return None, 0, 99.0
        th, t = _fit_weighted(B[mask], A[mask], w_inv[mask])
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, -s], [s, c]])
        err = np.linalg.norm(B @ R.T + t - A, axis=1)
        mask = err < thr
        # Cauchy down-weighting for next pass
        cauchy = 1.0 / (1.0 + (err / np.maximum(thr * 0.5, 1e-4)) ** 2)
        w_inv = cauchy / np.maximum(sigma, 0.005) ** 2

    cnt = int(mask.sum())
    if cnt < 6:
        return None, 0, 99.0
    # Require non-degenerate spatial spread so clustered keypoints cannot hallucinate yaw
    spread = float(np.linalg.norm(np.std(B[mask], axis=0)))
    if spread < 0.025:
        return None, 0, 99.0
    th, t = _fit_weighted(B[mask], A[mask], w_inv[mask])
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]])
    rms = float(np.sqrt(np.mean(np.linalg.norm(B[mask] @ R.T + t - A[mask], axis=1) ** 2)))
    return np.array([t[0], t[1], th], float), cnt, rms


def _klt_correspondences(prev: dict, cur: dict):
    """Forward-backward Pyramidal Lucas-Kanade optical flow on Shi-Tomasi wall corners."""
    g1, g2 = prev["gray"], cur["gray"]
    p0 = cv2.goodFeaturesToTrack(g1, maxCorners=220, qualityLevel=0.015,
                                 minDistance=8, mask=prev["mask"], blockSize=5)
    if p0 is None or len(p0) < 8:
        return None
    lk_kw = dict(winSize=(19, 19), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(g1, g2, p0, None, **lk_kw)
    if p1 is None:
        return None
    p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(g2, g1, p1, None, **lk_kw)
    if p0_back is None:
        return None
    fb_err = np.linalg.norm((p0 - p0_back).reshape(-1, 2), axis=1)
    ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 1.2)
    if ok.sum() < 8:
        return None
    uv1 = p0.reshape(-1, 2)[ok]
    uv2 = p1.reshape(-1, 2)[ok]
    ptsA, sigA, kA = _pixel_to_metric(uv1, prev["scan"], prev["max_depth"])
    if len(kA) < 8:
        return None
    ptsB, sigB, kB = _pixel_to_metric(uv2[kA], cur["scan"], cur["max_depth"])
    if len(kB) < 8:
        return None
    return ptsA[kB], ptsB, sigA[kB], sigB


def _orb_correspondences(prev: dict, cur: dict):
    """Mutual cross-checked Lowe-ratio ORB correspondences."""
    pa, da, sa = prev["pts"], prev["desc"], prev["sig"]
    pb, db, sb = cur["pts"], cur["desc"], cur["sig"]
    if len(pa) < 6 or len(pb) < 6:
        return None
    fwd = _bf.knnMatch(db, da, k=2)
    bwd = _bf.match(da, db)
    back = {m.queryIdx: m.trainIdx for m in bwd}
    pairs = []
    for m in fwd:
        if len(m) == 2 and m[0].distance < 0.78 * m[1].distance and m[0].distance < 58:
            if back.get(m[0].trainIdx) == m[0].queryIdx:
                pairs.append((m[0].trainIdx, m[0].queryIdx))
    if len(pairs) < 6:
        return None
    ia, ib = np.array(pairs, dtype=int).T
    return pa[ia], pb[ib], sa[ia], sb[ib]


def relative_motion(prev: dict, cur: dict, mode: str = "hybrid"):
    """Estimate (fwd, lat, dtheta) from prev to cur.

    mode:
      - 'orb': Grid-CLAHE-ORB with mutual matching + weighted MSAC/IRLS
      - 'klt': Forward-backward PyrLK optical flow + weighted MSAC/IRLS
      - 'hybrid': Fuse ORB + KLT correspondences (or pick best conditioned) for maximum
                  accuracy in BOTH large turns (ORB) and foreshortened straight corridors (KLT).
    Returns (motion_vec, n_inliers, rms_m) or (None, 0, 99.0).
    """
    if mode == "orb":
        c = _orb_correspondences(prev, cur)
        return _solve_rigid_msac(*c) if c is not None else (None, 0, 99.0)
    if mode == "klt":
        c = _klt_correspondences(prev, cur)
        return _solve_rigid_msac(*c) if c is not None else (None, 0, 99.0)

    c_orb = _orb_correspondences(prev, cur)
    c_klt = _klt_correspondences(prev, cur)
    # Try fused correspondence set first when both exist, else individual; pick best MSAC fit
    cands = []
    if c_orb is not None and c_klt is not None:
        fused = tuple(np.concatenate([c_orb[i], c_klt[i]], axis=0) for i in range(4))
        m_f, n_f, r_f = _solve_rigid_msac(*fused, iters=240)
        if m_f is not None:
            cands.append((m_f, n_f, r_f, "fused"))
    if c_klt is not None:
        m_k, n_k, r_k = _solve_rigid_msac(*c_klt, iters=180)
        if m_k is not None:
            cands.append((m_k, n_k, r_k, "klt"))
    if c_orb is not None:
        m_o, n_o, r_o = _solve_rigid_msac(*c_orb, iters=180)
        if m_o is not None:
            cands.append((m_o, n_o, r_o, "orb"))
    if not cands:
        return None, 0, 99.0
    # Prefer high inlier count penalized by RMS error
    best = max(cands, key=lambda x: x[1] / (0.008 + x[2]))
    return best[0], best[1], best[2]


def direct_se2_vo(img_prev: np.ndarray, sc_prev: Scan, img_cur: np.ndarray,
                  init_motion: np.ndarray | None = None,
                  max_depth: float = 2.0, n_pts: int = 900, dz: float = 0.0):
    """Direct SE(2) Photometric Odometry (DVO-SE2) using known monocular wall depths.

    Projects high-gradient wall pixels from frame t-1 into 3D (x_fwd, y_left, z_up) using
    sc_prev.depth, warps them analytically under candidate 2D robot motion (fwd, lat, dth)
    into frame t (exact perspective looming & rotation), and solves for (fwd, lat, dth) via
    coarse-to-fine Huber-weighted Gauss-Newton on normalized image intensity residuals.

    Returns (motion_vec [fwd, lat, dth], valid_frac, phot_rmse) or (None, 0.0, 99.0).
    """
    g1 = cv2.cvtColor(img_prev, cv2.COLOR_BGR2GRAY).astype(np.float32) if img_prev.ndim == 3 else img_prev.astype(np.float32)
    g2 = cv2.cvtColor(img_cur, cv2.COLOR_BGR2GRAY).astype(np.float32) if img_cur.ndim == 3 else img_cur.astype(np.float32)
    # Build 2-level Gaussian pyramid (half-res for wide basin of attraction, full-res for sub-mm)
    g1_h = cv2.pyrDown(g1)
    g2_h = cv2.pyrDown(g2)

    # Select semi-dense high-gradient interior wall pixels in frame t-1
    mask = _wall_mask(sc_prev, max_depth=max_depth)
    gx1 = cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3)
    gy1 = cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx1, gy1)
    gmag[mask == 0] = 0.0
    ys, xs = np.nonzero(gmag > 28.0)
    if len(xs) < 40:
        ys, xs = np.nonzero(gmag > 12.0)
    if len(xs) < 30:
        return None, 0.0, 99.0
    if len(xs) > n_pts:
        # Stratified sample by magnitude + uniform spread
        stride = max(1, len(xs) // n_pts)
        xs = xs[::stride][:n_pts]
        ys = ys[::stride][:n_pts]

    # Exact 3D wall coordinates in prev robot frame:
    # X = forward depth z, Y = left = z * (CX - u) / FX, Z = up = z * (CY - v) / FY
    z0 = sc_prev.depth[xs].astype(np.float64)
    ok0 = np.isfinite(z0) & (z0 >= 0.05) & (z0 <= max_depth)
    xs, ys, z0 = xs[ok0], ys[ok0], z0[ok0]
    if len(xs) < 30:
        return None, 0.0, 99.0
    X0 = z0
    Y0 = z0 * (G.CX - (xs + 0.5)) / G.FX
    Z0 = z0 * (G.CY - (ys + 0.5)) / G.FX + float(dz)
    I0_full = g1[ys, xs].astype(np.float64)
    # Also sample half-res intensity at (xs/2, ys/2)
    map_x0 = (xs.astype(np.float32) * 0.5).reshape(-1, 1)
    map_y0 = (ys.astype(np.float32) * 0.5).reshape(-1, 1)
    I0_half = cv2.remap(g1_h, map_x0, map_y0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).ravel().astype(np.float64)

    # Precompute spatial gradients of target image at both pyramid levels
    I2x_h = cv2.Sobel(g2_h, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    I2y_h = cv2.Sobel(g2_h, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    I2x_f = cv2.Sobel(g2, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    I2y_f = cv2.Sobel(g2, cv2.CV_32F, 0, 1, ksize=3) * 0.125

    # State p = [tx, ty, th] where p_prev = R(th) p_cur + t
    # => p_cur = R(-th) (p_prev - t)
    p = np.zeros(3, float) if init_motion is None else np.asarray(init_motion, float).copy()

    def run_level(I0, img_t, Ix_t, Iy_t, scale, max_iter, huber_c):
        nonlocal p
        fx = fy = G.FX * scale
        cx, cy = G.CX * scale, G.CY * scale
        H_im, W_im = img_t.shape
        # Normalize brightness (zero-mean, unit-std) for robustness to exposure jitter
        I0_m = I0 - I0.mean()
        I0_s = max(float(I0_m.std()), 1.0)
        I0_n = I0_m / I0_s
        lam = 1e-2
        last_rmse = 99.0
        last_nok = 0
        for _ in range(max_iter):
            tx, ty, th = p
            c, s = np.cos(th), np.sin(th)
            dx = X0 - tx
            dy = Y0 - ty
            # Point in current robot frame: Xc = c*dx + s*dy, Yc = -s*dx + c*dy, Zc = Z0
            Xc = c * dx + s * dy
            Yc = -s * dx + c * dy
            in_front = Xc > 0.04
            invX = np.where(in_front, 1.0 / np.maximum(Xc, 0.04), 0.0)
            u = cx - fx * Yc * invX
            v = cy - fy * Z0 * invX
            ok = in_front & (u >= 2.0) & (u <= W_im - 3.0) & (v >= 2.0) & (v <= H_im - 3.0)
            n_ok = int(ok.sum())
            if n_ok < 25:
                return 0, 99.0
            ux = u[ok].astype(np.float32).reshape(-1, 1)
            vy = v[ok].astype(np.float32).reshape(-1, 1)
            It = cv2.remap(img_t, ux, vy, cv2.INTER_LINEAR).ravel().astype(np.float64)
            Ixt = cv2.remap(Ix_t, ux, vy, cv2.INTER_LINEAR).ravel().astype(np.float64)
            Iyt = cv2.remap(Iy_t, ux, vy, cv2.INTER_LINEAR).ravel().astype(np.float64)

            It_m = It - It.mean()
            It_s = max(float(It_m.std()), 1.0)
            It_n = It_m / It_s
            res = It_n - I0_n[ok]
            # Huber IRLS weights
            ares = np.abs(res)
            w = np.where(ares <= huber_c, 1.0, huber_c / np.maximum(ares, 1e-9))

            xco = Xc[ok]
            yco = Yc[ok]
            zco = Z0[ok]
            inv_x = 1.0 / xco
            inv_x2 = inv_x * inv_x
            du_dX = fx * yco * inv_x2
            du_dY = -fx * inv_x
            dv_dX = fy * zco * inv_x2

            ix = Ixt / It_s
            iy = Iyt / It_s
            gX = ix * du_dX + iy * dv_dX
            gY = ix * du_dY

            J = np.empty((n_ok, 3), float)
            J[:, 0] = -c * gX + s * gY
            J[:, 1] = -s * gX - c * gY
            J[:, 2] = yco * gX - xco * gY

            Jw = J * w[:, None]
            H_mat = Jw.T @ J + np.diag([lam, lam, lam * 0.5])
            b_vec = -(Jw.T @ res)
            try:
                dp = np.linalg.solve(H_mat, b_vec)
            except np.linalg.LinAlgError:
                break
            dp[0] = np.clip(dp[0], -0.06, 0.06)
            dp[1] = np.clip(dp[1], -0.04, 0.04)
            dp[2] = np.clip(dp[2], -0.20, 0.20)
            p = p + dp
            last_rmse = float(np.sqrt(np.mean((w * res) ** 2)))
            last_nok = n_ok
            if abs(dp[0]) < 2e-4 and abs(dp[1]) < 2e-4 and abs(dp[2]) < 5e-4:
                break
        return last_nok, last_rmse

    run_level(I0_half, g2_h, I2x_h, I2y_h, 0.5, max_iter=12, huber_c=0.8)
    n_ok, rmse = run_level(I0_full, g2, I2x_f, I2y_f, 1.0, max_iter=12, huber_c=0.5)
    if n_ok < 40 or rmse > 0.65:
        return None, n_ok, rmse
    return p, n_ok, rmse


def hybrid_dvo_vo(img_prev: np.ndarray, sc_prev: Scan, f_prev: dict,
                  img_cur: np.ndarray, sc_cur: Scan, f_cur: dict,
                  prior_motion: np.ndarray | None = None):
    """Best-of-both-worlds VO: Grid-CLAHE-ORB initialization -> Direct SE(2) Photometric refinement.

    Uses Grid-CLAHE-ORB when well-conditioned (>= 16 mutual inliers) as an outlier-free seed
    for Direct SE(2) Gauss-Newton (handles arbitrary turns/scrapes), and falls back directly to
    prior-initialized DVO-SE2 in foreshortened straight corridors where ORB loses features.
    """
    mo, no, _ = relative_motion(f_prev, f_cur, mode="orb")
    init = mo if (mo is not None and no >= 16) else prior_motion
    mp, n_ok, rmse = direct_se2_vo(img_prev, sc_prev, img_cur, init_motion=init)
    if mp is not None and rmse < 0.55 and n_ok >= 45:
        # Sanity check against ORB if ORB had strong support
        if mo is not None and no >= 24 and np.hypot(mp[0] - mo[0], mp[1] - mo[1]) > 0.04:
            return mo, no, 0.015
        return mp, n_ok, rmse
    if mo is not None and no >= 12:
        return mo, no, 0.02
    return None, 0, 99.0


# -- v5 direct SE(2) alignment and zero-seed planar RootSIFT PnP for goal servoing

_sift_v5 = None
_bf_l2_v5 = None


def _get_sift_v5():
    global _sift_v5, _bf_l2_v5
    if _sift_v5 is None:
        _sift_v5 = cv2.SIFT_create(nfeatures=900, contrastThreshold=0.015, edgeThreshold=12)
        _bf_l2_v5 = cv2.BFMatcher(cv2.NORM_L2)
    return _sift_v5, _bf_l2_v5


def _empty_dvo_metrics() -> dict:
    return {"zncc": -1.0, "inl15": 0.0, "n_ok": 0, "n_inl15": 0, "raw_rmse": 999.0}


def _wrap_angle(a: float) -> float:
    return (float(a) + float(np.pi)) % (2.0 * float(np.pi)) - float(np.pi)


def _wall_mask_k(scan: Scan, max_depth: float, top_k: float, bot_k: float,
                 h: int, w: int) -> np.ndarray:
    """Vectorized interior wall pixel mask away from depth discontinuities."""
    mask = np.zeros((h, w), dtype=np.uint8)
    d = np.asarray(scan.depth, dtype=np.float64)
    if len(d) != w or w < 5:
        return mask
    win = np.lib.stride_tricks.sliding_window_view(d, 5)
    valid = np.all(np.isfinite(win), axis=1)
    if not valid.any():
        return mask
    dm = np.where(valid, win.mean(axis=1), np.nan)
    span = np.where(valid, win.max(axis=1) - win.min(axis=1), np.inf)
    keep = valid & (dm >= 0.05) & (dm <= max_depth) & (span <= 0.05 * dm + 0.01)
    if not keep.any():
        return mask
    cols = np.nonzero(keep)[0] + 2
    dm_k = dm[keep]
    tops = np.maximum(0, np.ceil(G.CY - top_k / dm_k).astype(np.int32) + 3)
    bots = np.minimum(h, np.floor(G.CY + bot_k / dm_k).astype(np.int32) - 3)
    good = bots > tops + 4
    rows = np.arange(h, dtype=np.int32)[:, None]
    cols_g = cols[good]
    if len(cols_g):
        mask[:, cols_g] = np.where(
            (rows >= tops[good][None, :]) & (rows < bots[good][None, :]),
            np.uint8(255),
            np.uint8(0),
        )
    return mask


def _resize_center_aligned(gray: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return gray
    blurred = cv2.GaussianBlur(gray, (0, 0), 0.6 / scale)
    dw = max(4, int(round(gray.shape[1] * scale)))
    dh = max(4, int(round(gray.shape[0] * scale)))
    return cv2.resize(blurred, (dw, dh), interpolation=cv2.INTER_AREA)


def direct_se2_vo_v5(img_prev: np.ndarray, sc_prev: Scan, img_cur: np.ndarray,
                     init_motion=(0.0, 0.0, 0.0), dz: float = 0.050,
                     max_pts: int = 750, n_buckets: int = 8, *,
                     max_depth: float = 1.8, src_top_k: float | None = None,
                     src_bot_k: float | None = None) -> tuple[np.ndarray | None, int, dict]:
    """Calibrated 3-level bucketed Direct SE(2) alignment with true photometric metrics.

    Matches direct_se2_vo()'s (dx_fwd, dy_lat, dyaw) convention for init_motion and the
    returned pose of img_cur in img_prev's robot frame (p_prev = R(dyaw) @ p_cur + t).
    Fixes the five biases of direct_se2_vo(): 3-level center-aligned pyramid (0.25/0.5/1.0),
    horizontal column bucketing, ok-masked Z-normalization on both I0 and It, -0.5 px
    OpenCV pixel-center remap alignment, and exact default dz=0.050 m.

    Returns (motion_vec3, n_inl15, metrics) or (None, 0, metrics) when degenerate.
    """
    from . import observe as O

    empty = _empty_dvo_metrics()
    if img_prev is None or img_cur is None or sc_prev is None:
        return None, 0, empty
    if img_prev.size == 0 or img_cur.size == 0:
        return None, 0, empty

    g1 = cv2.cvtColor(img_prev, cv2.COLOR_BGR2GRAY).astype(np.float32) if img_prev.ndim == 3 else img_prev.astype(np.float32)
    g2 = cv2.cvtColor(img_cur, cv2.COLOR_BGR2GRAY).astype(np.float32) if img_cur.ndim == 3 else img_cur.astype(np.float32)
    h1, w1 = g1.shape[:2]
    if h1 < 16 or w1 < 16 or g2.shape[0] < 16 or g2.shape[1] < 16:
        return None, 0, empty

    if src_top_k is None:
        src_top_k = O.SUBPIX_TARGET_TOP_K if dz < 0.0 else O.SUBPIX_TOP_K
    if src_bot_k is None:
        src_bot_k = O.SUBPIX_TARGET_BOT_K if dz < 0.0 else O.SUBPIX_BOT_K

    mask = _wall_mask_k(sc_prev, max_depth, float(src_top_k), float(src_bot_k), h1, w1)
    gx1 = cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3)
    gy1 = cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx1, gy1)
    gmag[mask == 0] = 0.0

    nb = max(1, int(n_buckets))
    per_b = max(1, int(max_pts) // nb)
    edges = np.linspace(0, w1, nb + 1, dtype=np.int32)
    xs_l, ys_l = [], []
    for bi in range(nb):
        x0, x1 = int(edges[bi]), int(edges[bi + 1])
        if x1 <= x0:
            continue
        sub = gmag[:, x0:x1]
        yy, xx = np.nonzero(sub > 20.0)
        if len(xx) < 15:
            yy, xx = np.nonzero(sub > 10.0)
        if len(xx) == 0:
            continue
        xx = xx + x0
        if len(xx) > per_b:
            st = max(1, len(xx) // per_b)
            xx = xx[::st][:per_b]
            yy = yy[::st][:per_b]
        xs_l.append(xx)
        ys_l.append(yy)
    if not xs_l:
        return None, 0, empty

    xs = np.concatenate(xs_l)
    ys = np.concatenate(ys_l)
    z0 = np.asarray(sc_prev.depth, dtype=np.float64)[xs]
    ok0 = np.isfinite(z0) & (z0 >= 0.05) & (z0 <= max_depth)
    xs, ys, z0 = xs[ok0], ys[ok0], z0[ok0]
    if len(xs) < 40:
        return None, 0, empty

    X0 = z0
    Y0 = z0 * (G.CX - (xs + 0.5)) / G.FX
    Z0 = z0 * (G.CY - (ys + 0.5)) / G.FX + float(dz)

    p = np.zeros(3, dtype=np.float64) if init_motion is None else np.asarray(init_motion, dtype=np.float64).reshape(3).copy()
    if not np.all(np.isfinite(p)):
        return None, 0, empty

    damp = np.diag([1e-1, 1e-1, 5e-2])
    step_lim = np.array([0.05, 0.04, 0.15], dtype=np.float64)
    I0_full = g1[ys, xs].astype(np.float64)

    for scale, max_iter, huber_c in ((0.25, 16, 1.0), (0.5, 14, 0.7), (1.0, 14, 0.5)):
        g2s = _resize_center_aligned(g2, scale)
        I2x = cv2.Sobel(g2s, cv2.CV_32F, 1, 0, ksize=3) * 0.125
        I2y = cv2.Sobel(g2s, cv2.CV_32F, 0, 1, ksize=3) * 0.125
        h_im, w_im = g2s.shape
        fx = G.FX * scale
        cx = G.CX * scale
        cy = G.CY * scale
        if scale == 1.0:
            I0 = I0_full
        else:
            g1s = _resize_center_aligned(g1, scale)
            ux0 = ((xs + 0.5) * scale - 0.5).astype(np.float32).reshape(-1, 1)
            vy0 = ((ys + 0.5) * scale - 0.5).astype(np.float32).reshape(-1, 1)
            I0 = cv2.remap(g1s, ux0, vy0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel().astype(np.float64)

        for _ in range(max_iter):
            tx, ty, th = p
            c, sn = float(np.cos(th)), float(np.sin(th))
            dx = X0 - tx
            dy = Y0 - ty
            Xc = c * dx + sn * dy
            Yc = -sn * dx + c * dy
            in_front = Xc > 0.04
            invX = np.where(in_front, 1.0 / np.maximum(Xc, 0.04), 0.0)
            u = cx - fx * Yc * invX - 0.5
            v = cy - fx * Z0 * invX - 0.5
            ok = in_front & (u >= 1.5) & (u <= w_im - 2.5) & (v >= 1.5) & (v <= h_im - 2.5)
            n_ok = int(ok.sum())
            if n_ok < 30:
                return None, 0, empty

            ux = u[ok].astype(np.float32).reshape(-1, 1)
            vy = v[ok].astype(np.float32).reshape(-1, 1)
            It = cv2.remap(g2s, ux, vy, cv2.INTER_LINEAR).ravel().astype(np.float64)
            Ixt = cv2.remap(I2x, ux, vy, cv2.INTER_LINEAR).ravel().astype(np.float64)
            Iyt = cv2.remap(I2y, ux, vy, cv2.INTER_LINEAR).ravel().astype(np.float64)

            I0o = I0[ok]
            I0m = I0o - I0o.mean()
            I0s = float(I0m.std())
            Itm = It - It.mean()
            Its = float(Itm.std())
            if I0s < 1e-3 or Its < 1e-3:
                return None, 0, empty
            I0s_d = max(I0s, 1.0)
            Its_d = max(Its, 1.0)
            res = (Itm / Its_d) - (I0m / I0s_d)
            ares = np.abs(res)
            w = np.where(ares <= huber_c, 1.0, huber_c / np.maximum(ares, 1e-9))

            xco = Xc[ok]
            yco = Yc[ok]
            zco = Z0[ok]
            inv_x = 1.0 / xco
            inv_x2 = inv_x * inv_x
            ix = Ixt / Its_d
            iy = Iyt / Its_d
            gX = ix * (fx * yco * inv_x2) + iy * (fx * zco * inv_x2)
            gY = ix * (-fx * inv_x)

            J = np.empty((n_ok, 3), dtype=np.float64)
            J[:, 0] = -c * gX + sn * gY
            J[:, 1] = -sn * gX - c * gY
            J[:, 2] = yco * gX - xco * gY

            Jw = J * w[:, None]
            try:
                dp = -np.linalg.solve(Jw.T @ J + damp, Jw.T @ res)
            except np.linalg.LinAlgError:
                return None, 0, empty
            if not np.all(np.isfinite(dp)):
                return None, 0, empty
            dp = np.clip(dp, -step_lim, step_lim)
            p = p + dp
            if abs(dp[0]) < 1e-4 and abs(dp[1]) < 1e-4 and abs(dp[2]) < 2e-4:
                break

    if not np.all(np.isfinite(p)):
        return None, 0, empty
    p[2] = _wrap_angle(p[2])

    # Evaluate final photometric quality metrics at the converged full-resolution pose.
    h_im, w_im = g2.shape
    c, sn = float(np.cos(p[2])), float(np.sin(p[2]))
    dx = X0 - p[0]
    dy = Y0 - p[1]
    Xc = c * dx + sn * dy
    Yc = -sn * dx + c * dy
    in_front = Xc > 0.04
    invX = np.where(in_front, 1.0 / np.maximum(Xc, 0.04), 0.0)
    u = G.CX - G.FX * Yc * invX - 0.5
    v = G.CY - G.FX * Z0 * invX - 0.5
    ok = in_front & (u >= 1.5) & (u <= w_im - 2.5) & (v >= 1.5) & (v <= h_im - 2.5)
    n_ok = int(ok.sum())
    if n_ok < 40:
        return None, 0, {"zncc": -1.0, "inl15": 0.0, "n_ok": n_ok, "n_inl15": 0, "raw_rmse": 999.0}

    ux = u[ok].astype(np.float32).reshape(-1, 1)
    vy = v[ok].astype(np.float32).reshape(-1, 1)
    It = cv2.remap(g2, ux, vy, cv2.INTER_LINEAR).ravel().astype(np.float64)
    I0o = I0_full[ok]
    I0m = I0o - I0o.mean()
    Itm = It - It.mean()
    denom = float(I0m.std() * Itm.std())
    zncc = float(np.dot(I0m, Itm) / (n_ok * denom)) if denom > 1e-6 else -1.0
    diff = It - I0o
    n_inl15 = int(np.sum(np.abs(diff) < 15.0))
    inl15 = float(n_inl15) / float(n_ok)
    raw_rmse = float(np.sqrt(np.mean(diff * diff)))
    metrics = {
        "zncc": zncc,
        "inl15": inl15,
        "n_ok": n_ok,
        "n_inl15": n_inl15,
        "raw_rmse": raw_rmse,
    }
    if not np.isfinite(zncc) or not np.isfinite(raw_rmse):
        return None, 0, empty
    return p, n_inl15, metrics


def prepare_target_pnp(target_views: list[np.ndarray],
                       target_scans: list[Scan] | None = None) -> list[dict]:
    """Precompute RootSIFT descriptors and lifted 3D wall points for the 4 target views.

    Stored 3D points are in each target view's robot frame (X=fwd, Y=left, Z=up relative
    to the target camera optical center) prior to applying the vertical offset dz.
    """
    from . import observe as O

    if not target_views:
        return []
    sift, _ = _get_sift_v5()
    cache = []
    for v_idx, view in enumerate(target_views):
        empty_entry = {
            "view": v_idx,
            "pts3": np.empty((0, 3), dtype=np.float64),
            "desc": np.empty((0, 128), dtype=np.float32),
        }
        if view is None or view.size == 0:
            cache.append(empty_entry)
            continue
        sc = (target_scans[v_idx]
              if target_scans is not None and v_idx < len(target_scans) and target_scans[v_idx] is not None
              else O.extract_subpixel(view, O.SUBPIX_TARGET_TOP_K, O.SUBPIX_TARGET_BOT_K))
        gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY) if view.ndim == 3 else view
        h, w = gray.shape[:2]
        dt = np.asarray(sc.depth, dtype=np.float64)
        if len(dt) != w or w < 5:
            cache.append(empty_entry)
            continue
        kps, desc = sift.detectAndCompute(gray, None)
        if desc is None or not kps:
            cache.append(empty_entry)
            continue
        pts3 = []
        keep = []
        for idx, kp in enumerate(kps):
            u1, v1 = kp.pt
            ui = int(round(u1))
            if not (2 <= ui < w - 2):
                continue
            dd = dt[ui - 2:ui + 3]
            if not np.all(np.isfinite(dd)):
                continue
            dm = float(dd.mean())
            if float(dd.max() - dd.min()) > 0.04 * dm + 0.008:
                continue
            z = float(np.interp(u1, np.arange(ui - 2, ui + 3, dtype=np.float64), dd))
            if z < 0.06 or z > 2.2:
                continue
            tp = G.CY - O.SUBPIX_TARGET_TOP_K / z
            bt = G.CY + O.SUBPIX_TARGET_BOT_K / z
            if not (tp + 2.5 < v1 + 0.5 < bt - 2.5):
                continue
            X = z
            Y = z * (G.CX - (u1 + 0.5)) / G.FX
            Z = z * (G.CY - (v1 + 0.5)) / G.FX
            pts3.append((X, Y, Z))
            keep.append(idx)
        if not pts3:
            cache.append(empty_entry)
            continue
        d_sel = desc[keep].astype(np.float32)
        d_sel = np.sqrt(d_sel / np.maximum(d_sel.sum(axis=1, keepdims=True), np.float32(1e-12)))
        cache.append({
            "view": v_idx,
            "pts3": np.asarray(pts3, dtype=np.float64),
            "desc": d_sel,
        })
    return cache


def _refine_planar_pnp_gn(pts3: np.ndarray, uv: np.ndarray, q_init: np.ndarray,
                          huber_px: float = 0.8, max_iter: int = 12) -> np.ndarray | None:
    """Huber-weighted Gauss-Newton for live pose q=[fwd, lat, yaw] in target view frame."""
    q = np.asarray(q_init, dtype=np.float64).copy()
    X, Y, Z = pts3[:, 0], pts3[:, 1], pts3[:, 2]
    uo, vo = uv[:, 0], uv[:, 1]
    n = len(X)
    if n < 4:
        return None
    damp = np.diag([1e-4, 1e-4, 1e-4])
    for _ in range(max_iter):
        c, s = float(np.cos(q[2])), float(np.sin(q[2]))
        dx = X - q[0]
        dy = Y - q[1]
        Xc = c * dx + s * dy
        Yc = -s * dx + c * dy
        if np.any(Xc <= 0.04):
            ok = Xc > 0.04
            if int(ok.sum()) < 4:
                return None
        else:
            ok = slice(None)
        xco, yco, zco = Xc[ok], Yc[ok], Z[ok]
        inv_x = 1.0 / xco
        inv_x2 = inv_x * inv_x
        ru = (G.CX - G.FX * yco * inv_x - 0.5) - uo[ok]
        rv = (G.CY - G.FX * zco * inv_x - 0.5) - vo[ok]
        err = np.hypot(ru, rv)
        w = np.where(err <= huber_px, 1.0, huber_px / np.maximum(err, 1e-9))

        du_dX = G.FX * yco * inv_x2
        du_dY = -G.FX * inv_x
        dv_dX = G.FX * zco * inv_x2

        m = len(xco)
        Ju = np.empty((m, 3), dtype=np.float64)
        Ju[:, 0] = -c * du_dX + s * du_dY
        Ju[:, 1] = -s * du_dX - c * du_dY
        Ju[:, 2] = yco * du_dX - xco * du_dY

        Jv = np.empty((m, 3), dtype=np.float64)
        Jv[:, 0] = -c * dv_dX
        Jv[:, 1] = -s * dv_dX
        Jv[:, 2] = yco * dv_dX

        H = (Ju * w[:, None]).T @ Ju + (Jv * w[:, None]).T @ Jv + damp
        g = (Ju * w[:, None]).T @ ru + (Jv * w[:, None]).T @ rv
        try:
            dq = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(dq)):
            return None
        dq = np.clip(dq, [-0.15, -0.15, -0.4], [0.15, 0.15, 0.4])
        q = q + dq
        if abs(dq[0]) < 1e-5 and abs(dq[1]) < 1e-5 and abs(dq[2]) < 2e-5:
            break
    if not np.all(np.isfinite(q)):
        return None
    q[2] = _wrap_angle(q[2])
    return q


def _invert_se2(q: np.ndarray) -> np.ndarray:
    """Invert planar pose [fwd, lat, yaw] so live-in-target becomes target-in-live."""
    th = _wrap_angle(-float(q[2]))
    c, s = float(np.cos(th)), float(np.sin(th))
    tx = -(c * float(q[0]) - s * float(q[1]))
    ty = -(s * float(q[0]) + c * float(q[1]))
    return np.array([tx, ty, th], dtype=np.float64)


def pnp_se2_target(img: np.ndarray, target_cache: list[dict],
                   view_indices: list[int] | None = None,
                   dz: float = 0.050,
                   min_inliers: int = 12) -> tuple[int, np.ndarray, int, float] | None:
    """Zero-seed planar 3-DOF SE(2) RootSIFT PnP against precomputed target views.

    Returns (best_v, motion_vec3, n_inliers, med_px_err) where motion_vec3 follows the
    EXACT same img -> target_view[best_v] (dx_fwd, dy_lat, dyaw) convention as
    direct_se2_vo_v5(), picking the highest-inlier view (>= min_inliers), or None.
    """
    if img is None or img.size == 0 or not target_cache:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if gray.shape[0] < 16 or gray.shape[1] < 16:
        return None

    sift, bf = _get_sift_v5()
    k2, d2 = sift.detectAndCompute(gray, None)
    if d2 is None or len(k2) < max(6, min_inliers):
        return None
    d2 = d2.astype(np.float32)
    d2 = np.sqrt(d2 / np.maximum(d2.sum(axis=1, keepdims=True), np.float32(1e-12)))

    K = np.array([[G.FX, 0.0, G.CX - 0.5], [0.0, G.FX, G.CY - 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    indices = range(len(target_cache)) if view_indices is None else view_indices
    best = None
    dz_f = float(dz)

    for v_idx in indices:
        if not (0 <= v_idx < len(target_cache)):
            continue
        entry = target_cache[v_idx]
        d1 = entry.get("desc")
        pts3_base = entry.get("pts3")
        if d1 is None or pts3_base is None or len(d1) < max(6, min_inliers):
            continue

        fwd = bf.knnMatch(d2, d1, k=2)
        bwd = bf.match(d1, d2)
        back = {m.queryIdx: m.trainIdx for m in bwd}
        pairs = [
            (pair[0].trainIdx, pair[0].queryIdx)
            for pair in fwd
            if len(pair) == 2
            and pair[0].distance < 0.77 * pair[1].distance
            and back.get(pair[0].trainIdx) == pair[0].queryIdx
        ]
        if len(pairs) < max(6, min_inliers):
            continue

        i1 = np.fromiter((p[0] for p in pairs), dtype=np.int32, count=len(pairs))
        i2 = np.fromiter((p[1] for p in pairs), dtype=np.int32, count=len(pairs))
        pts3 = pts3_base[i1].copy()
        # Shift vertical coords from target camera height to live camera height (target is dz lower).
        pts3[:, 2] -= dz_f
        uv2 = np.array([k2[j].pt for j in i2], dtype=np.float64)

        obj = np.column_stack([-pts3[:, 1], -pts3[:, 2], pts3[:, 0]])
        seeds = []
        for flag in (cv2.SOLVEPNP_EPNP, cv2.SOLVEPNP_AP3P):
            try:
                ok, rvec, tvec, inl = cv2.solvePnPRansac(
                    obj, uv2, K, None, iterationsCount=300, reprojectionError=2.2, flags=flag
                )
            except cv2.error:
                continue
            if not ok or inl is None or len(inl) < 6:
                continue
            R, _ = cv2.Rodrigues(rvec)
            C = (-R.T @ tvec).ravel()
            yaw = float(np.arctan2(-R[0, 2], R[0, 0]))
            q0 = np.array([C[2], -C[0], yaw], dtype=np.float64)
            if np.all(np.isfinite(q0)) and np.hypot(q0[0], q0[1]) <= 2.0:
                seeds.append((q0, inl.ravel()))
            if len(inl) >= max(min_inliers + 4, int(0.45 * len(pairs))):
                break

        view_best = None
        for q0, inl_idx in seeds:
            q1 = _refine_planar_pnp_gn(pts3[inl_idx], uv2[inl_idx], q0, huber_px=0.8, max_iter=12)
            if q1 is None:
                continue
            c, s = float(np.cos(q1[2])), float(np.sin(q1[2]))
            dx = pts3[:, 0] - q1[0]
            dy = pts3[:, 1] - q1[1]
            Xc = c * dx + s * dy
            Yc = -s * dx + c * dy
            with np.errstate(divide="ignore", invalid="ignore"):
                ee = np.hypot(
                    (G.CX - G.FX * Yc / Xc - 0.5) - uv2[:, 0],
                    (G.CY - G.FX * pts3[:, 2] / Xc - 0.5) - uv2[:, 1],
                )
            mask = (Xc > 0.04) & (ee < 1.5)
            n_inl = int(mask.sum())
            if n_inl < min_inliers:
                continue
            q2 = _refine_planar_pnp_gn(pts3[mask], uv2[mask], q1, huber_px=0.5, max_iter=12)
            if q2 is None or float(np.hypot(q2[0], q2[1])) > 1.2:
                continue
            c, s = float(np.cos(q2[2])), float(np.sin(q2[2]))
            dx = pts3[:, 0] - q2[0]
            dy = pts3[:, 1] - q2[1]
            Xc = c * dx + s * dy
            Yc = -s * dx + c * dy
            with np.errstate(divide="ignore", invalid="ignore"):
                ee = np.hypot(
                    (G.CX - G.FX * Yc / Xc - 0.5) - uv2[:, 0],
                    (G.CY - G.FX * pts3[:, 2] / Xc - 0.5) - uv2[:, 1],
                )
            mask = (Xc > 0.04) & (ee < 1.5)
            n_inl = int(mask.sum())
            if n_inl < min_inliers:
                continue
            # Require horizontal spread across matched wall points to avoid yaw hallucination.
            if float(np.linalg.norm(np.std(pts3[mask, :2], axis=0))) < 0.018:
                continue
            med_err = float(np.median(ee[mask]))
            if med_err > 2.0 or not np.isfinite(med_err):
                continue
            cand = (n_inl, -med_err, int(v_idx), _invert_se2(q2), med_err)
            if view_best is None or cand[:2] > view_best[:2]:
                view_best = cand

        if view_best is not None and (best is None or view_best[:2] > best[:2]):
            best = view_best

    if best is None:
        return None
    return best[2], best[3], best[0], best[4]

