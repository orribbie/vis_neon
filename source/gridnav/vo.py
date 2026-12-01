"""Frame-to-frame visual odometry from wall-texture features.

Each ORB keypoint on a wall gets a 3D position from the per-column wall depth. Matching
consecutive frames gives 3D-3D correspondences in the ground plane; a 2D rigid motion is
fitted with RANSAC and refined by least squares.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import geometry as G
from .observe import Scan

_orb = cv2.ORB_create(nfeatures=600, scaleFactor=1.2, nlevels=4, edgeThreshold=12,
                      patchSize=15, fastThreshold=10)
_bf = cv2.BFMatcher(cv2.NORM_HAMMING)


def features(img: np.ndarray, scan: Scan, max_depth: float = 2.0):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kps, desc = _orb.detectAndCompute(gray, None)
    if desc is None or not kps:
        return np.zeros((0, 2)), np.zeros((0, 32), np.uint8)
    pts, ds = [], []
    d = scan.depth
    for kp, de in zip(kps, desc):
        u, v = kp.pt
        ui = int(round(u - 0.5))
        if not (2 <= ui < G.WIDTH - 2):
            continue
        dd = d[ui - 2:ui + 3]
        if not np.all(np.isfinite(dd)) or np.ptp(dd) > 0.05 * dd.mean() + 0.01:
            continue                     # near a depth edge: ambiguous surface
        top, bot = G.top_row(dd.mean()), G.bottom_row(dd.mean())
        if not (top + 3 < v < bot - 3) or dd.mean() > max_depth:
            continue
        z = float(np.interp(u - 0.5, np.arange(ui - 2, ui + 3), dd))
        slope = -(u - G.CX) / G.FX
        pts.append((z, z * slope))
        ds.append(de)
    if not pts:
        return np.zeros((0, 2)), np.zeros((0, 32), np.uint8)
    return np.asarray(pts), np.asarray(ds, np.uint8)


def _fit(a, b):
    """Rigid 2D transform with b ~ R a + t (least squares)."""
    ca, cb = a.mean(0), b.mean(0)
    A, B = a - ca, b - cb
    H = A.T @ B
    th = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    t = cb - R @ ca
    return th, t


def relative_motion(prev, cur, rng=None, iters=150, thresh=0.02):
    """Robot motion (fwd, lat, dtheta) from the previous frame to the current one.

    prev, cur: (points, descriptors). Returns (motion, n_inliers) or (None, 0)."""
    pa, da = prev
    pb, db = cur
    if len(pa) < 6 or len(pb) < 6:
        return None, 0
    knn = _bf.knnMatch(db, da, k=2)
    pairs = []
    for m in knn:
        if len(m) == 2 and m[0].distance < 0.8 * m[1].distance and m[0].distance < 64:
            pairs.append((m[0].trainIdx, m[0].queryIdx))
    if len(pairs) < 6:
        return None, 0
    ia, ib = np.array(pairs).T
    A, B = pa[ia], pb[ib]          # same world points in prev / cur robot frames
    rng = rng or np.random.default_rng(0)
    best = None
    sig = thresh + 0.02 * A[:, 0]
    for _ in range(iters):
        i, j = rng.choice(len(A), 2, replace=False)
        if np.linalg.norm(B[i] - B[j]) < 0.05:
            continue
        th, t = _fit(B[[i, j]], A[[i, j]])
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        err = np.linalg.norm(B @ R.T + t - A, axis=1)
        inl = err < sig
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 6:
        return None, 0
    th, t = _fit(B[best], A[best])
    # pose of cur in prev frame: p_prev = R p_cur + t  ->  motion = (t, th)
    return np.array([t[0], t[1], th]), int(best.sum())
