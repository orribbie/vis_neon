"""Pose prediction from actions and scan-to-structure alignment (point-to-line ICP).

Two structural models are supported:
- the wall lattice: every wall lies on a line x = 0.4k or y = 0.4k; this needs no map
  and fixes heading and the position modulo 0.4 m (perpendicular to visible walls);
- a wall map: a list of axis-aligned segments; points are matched to the nearest one,
  which also fixes position along corridors through wall ends.
"""
from __future__ import annotations

import numpy as np

from . import geometry as G
from .observe import Scan

STEP = 0.03
TURN = 0.06
LATTICE = 2 * G.CELL

ACTION_BITS = {"FORWARD": 1, "BACKWARD": 2, "LEFT": 4, "RIGHT": 8, "IDLE": 0}


def action_bits(names) -> int:
    bits = 0
    for n in names:
        bits |= ACTION_BITS[str(n).upper()]
    return bits


def motion(bits: int):
    v = (STEP if bits & 1 else 0.0) - (STEP if bits & 2 else 0.0)
    w = (TURN if bits & 4 else 0.0) - (TURN if bits & 8 else 0.0)
    if bits & 2 and not bits & 1:
        w = -w                       # reversing inverts steering
    return v, w


def predict(pose, bits: int, repeat: int = 1):
    x, y, th = pose
    v, w = motion(bits)
    for _ in range(repeat):
        x += v * np.cos(th)
        y += v * np.sin(th)
        th += w
    return np.array([x, y, th])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def scan_points(scan: Scan, max_depth: float = 2.5, cols=None):
    """Robot-frame points (forward, left), per-point sigma, and column indices."""
    d = scan.depth
    m = np.isfinite(d) & (scan.weight > 0) & (d < max_depth)
    if cols is not None:
        mm = np.zeros_like(m)
        mm[cols] = True
        m &= mm
    u = np.nonzero(m)[0]
    dd = d[u]
    q = np.stack([dd, dd * G.SLOPE[u]], axis=1)
    # edge rows are integers: half a row of error, bottom edge (K~19.4) when it agreed
    k_edge = np.where(scan.weight[u] >= 1.0, 19.4, 8.4)
    sigma = 0.003 + 0.6 * dd * dd / k_edge
    return q, sigma, u


def scan_edges(scan: Scan, max_depth: float = 2.0, max_gap: int = 1):
    """Free wall ends: the near side of depth discontinuities between adjacent columns
    (or separated by up to ``max_gap - 1`` consecutive invalid/NaN columns when ``max_gap > 1``).

    Returns robot-frame edge points (n, 2) and the side the wall lies on (+1: wall at
    larger column index)."""
    d = scan.depth
    valid = np.isfinite(d) & (scan.weight > 0)
    sky = ~np.isfinite(scan.top) if scan.top is not None else np.zeros_like(valid)
    if max_gap > 1 and scan.bottom is not None:
        sky = sky & ~np.isfinite(scan.bottom)
    n = len(d)
    pts, sides = [], []
    if max_gap <= 1:
        for u in range(n - 1):
            a, b = u, u + 1
            if valid[a] and (valid[b] or sky[b]):
                near, far, side = a, b, -1
            elif valid[b] and (valid[a] or sky[a]):
                near, far, side = b, a, +1
            else:
                continue
            dn = d[near]
            df = d[far] if valid[far] else np.inf
            if dn > max_depth or df < dn * 1.15 + 0.06:
                continue
            # require the near wall to continue over a few columns (not a speck)
            rng_ = range(near, near + 4 * side, side) if side > 0 else range(near, near - 4, -1)
            idx = [i for i in rng_ if 0 <= i < n]
            if len(idx) < 4 or not all(valid[i] and abs(d[i] - dn) < 0.08 * dn + 0.03 for i in idx):
                continue
            slope = -(u + 1 - G.CX) / G.FX
            pts.append((dn, dn * slope))
            sides.append(side)
        return np.asarray(pts, dtype=float).reshape(-1, 2), np.asarray(sides, dtype=int)

    for u in range(n - 1):
        if not (valid[u] or sky[u]):
            continue
        hi_gap = min(int(max_gap), n - 1 - u)
        b = -1
        for gap in range(1, hi_gap + 1):
            cand = u + gap
            if valid[cand] or sky[cand]:
                b = cand
                break
        if b < 0:
            continue
        a = u
        if valid[a] and valid[b]:
            near, far, side = (a, b, -1) if d[a] <= d[b] else (b, a, +1)
        elif valid[a] and sky[b]:
            near, far, side = a, b, -1
        elif valid[b] and sky[a]:
            near, far, side = b, a, +1
        else:
            continue
        dn = d[near]
        df = d[far] if valid[far] else np.inf
        if dn > max_depth or df < dn * 1.15 + 0.06:
            continue
        rng_ = range(near, near + 4 * side, side) if side > 0 else range(near, near - 4, -1)
        idx = [i for i in rng_ if 0 <= i < n]
        if len(idx) < 4 or not all(valid[i] and abs(d[i] - dn) < 0.08 * dn + 0.03 for i in idx):
            continue
        edge_col = float(near) if side > 0 else float(near + 1)
        slope = -(edge_col - G.CX) / G.FX
        pts.append((dn, dn * slope))
        sides.append(side)
    return np.asarray(pts, dtype=float).reshape(-1, 2), np.asarray(sides, dtype=int)


def _edge_dirs(edges, q, dirs, ok):
    """Wall direction at each edge: from the nearest scan point with a direction."""
    out = np.zeros((len(edges), 2))
    good = np.zeros(len(edges), dtype=bool)
    if len(q) == 0:
        return out, good
    for i, e in enumerate(edges):
        dd = np.linalg.norm(q - e, axis=1) + np.where(ok, 0.0, 1e3)
        j = int(np.argmin(dd))
        if dd[j] < 0.06 + 0.03 * e[0]:
            out[i], good[i] = dirs[j], True
    return out, good


def edge_residuals(edges, edirs, pose):
    """Along-line coordinate of each wall end minus the nearest odd multiple of 0.1 m."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    P = np.stack([pose[0] + c * edges[:, 0] - s * edges[:, 1], pose[1] + s * edges[:, 0] + c * edges[:, 1]], 1)
    wd = np.stack([c * edirs[:, 0] - s * edirs[:, 1], s * edirs[:, 0] + c * edirs[:, 1]], 1)
    along_x = np.abs(wd[:, 0]) >= np.abs(wd[:, 1])
    a = np.where(along_x, P[:, 0], P[:, 1])
    r = a - (G.CELL * np.round((a - 0.1) / G.CELL) + 0.1)
    J = np.zeros((len(edges), 3))
    J[:, 0] = np.where(along_x, 1.0, 0.0)
    J[:, 1] = np.where(along_x, 0.0, 1.0)
    J[:, 2] = np.where(along_x, -(P[:, 1] - pose[1]), P[:, 0] - pose[0])
    return r, J


def _orient(q, k: int = 4):
    """Local wall direction per point from a window of 2k+1 neighbouring columns that
    lie on one continuous surface (vectorized 2x2 closed-form PCA). Returns (unit directions, ok mask)."""
    n = len(q)
    dirs = np.zeros((n, 2))
    ok = np.zeros(n, dtype=bool)
    m = 2 * k + 1
    if n < m:
        return dirs, ok
    dq = np.diff(q, axis=0)
    gap = np.hypot(dq[:, 0], dq[:, 1])
    lim = 0.03 + 0.04 * np.minimum(q[:-1, 0], q[1:, 0])
    brk = np.empty(n, dtype=np.int32)
    brk[0] = 0
    np.cumsum(gap > lim, out=brk[1:])
    cont = brk[:-2 * k] == brk[2 * k:]
    idx = np.nonzero(cont)[0]
    if len(idx) == 0:
        return dirs, ok
    # Sliding windows over continuous surface segments: shape (M, 2, 2k+1)
    win = np.lib.stride_tricks.sliding_window_view(q, m, axis=0)[idx]
    inv_m = 1.0 / m
    inv_dof = 1.0 / (m - 1)
    dx = win[:, 0, :] - win[:, 0, :].sum(axis=1, keepdims=True) * inv_m
    dy = win[:, 1, :] - win[:, 1, :].sum(axis=1, keepdims=True) * inv_m
    cxx = (dx * dx).sum(axis=1) * inv_dof
    cyy = (dy * dy).sum(axis=1) * inv_dof
    cxy = (dx * dy).sum(axis=1) * inv_dof
    half_tr = 0.5 * (cxx + cyy)
    half_diff = 0.5 * (cxx - cyy)
    rad = np.hypot(half_diff, cxy)
    ev1 = half_tr + rad
    ev0 = half_tr - rad
    good = (ev1 >= 1e-8) & (ev0 <= 0.05 * ev1)
    if np.any(good):
        gi = idx[good] + k
        th = 0.5 * np.arctan2(2.0 * cxy[good], cxx[good] - cyy[good])
        dirs[gi, 0] = np.cos(th)
        dirs[gi, 1] = np.sin(th)
        ok[gi] = True
    return dirs, ok


def align_lattice(q, sigma, pose0, prior_sigma=(0.02, 0.02, 0.03), iters=6, huber=2.0):
    """Refine pose so that points fall on lattice lines; returns (pose, info)."""
    pose = np.array(pose0, dtype=float)
    dirs, ok = _orient(q)
    pinv = 1.0 / np.square(np.asarray(prior_sigma))
    info = {"n": 0}
    for _ in range(iters):
        c, s = np.cos(pose[2]), np.sin(pose[2])
        P = np.stack([pose[0] + c * q[:, 0] - s * q[:, 1], pose[1] + s * q[:, 0] + c * q[:, 1]], 1)
        wd = np.stack([c * dirs[:, 0] - s * dirs[:, 1], s * dirs[:, 0] + c * dirs[:, 1]], 1)
        horiz = np.abs(wd[:, 0]) > np.abs(wd[:, 1])        # wall along x -> constrain y
        rx = P[:, 0] - LATTICE * np.round(P[:, 0] / LATTICE)
        ry = P[:, 1] - LATTICE * np.round(P[:, 1] / LATTICE)
        # without a direction, use whichever line is nearer
        horiz = np.where(ok, horiz, np.abs(ry) < np.abs(rx))
        r = np.where(horiz, ry, rx)
        J = np.zeros((len(q), 3))
        J[:, 0] = np.where(horiz, 0.0, 1.0)
        J[:, 1] = np.where(horiz, 1.0, 0.0)
        J[:, 2] = np.where(horiz, P[:, 0] - pose[0], -(P[:, 1] - pose[1]))
        z = np.abs(r) / sigma
        w = np.where(z < huber, 1.0, huber / np.maximum(z, 1e-9)) / sigma**2
        w[np.abs(r) > 0.08] = 0.0
        H = (J * w[:, None]).T @ J + np.diag(pinv)
        g = (J * w[:, None]).T @ r + pinv * (pose - pose0) * np.array([1, 1, 1])
        g[2] = (J[:, 2] * w) @ r + pinv[2] * wrap(pose[2] - pose0[2])
        dx = -np.linalg.solve(H, g)
        pose += dx
        info = {"n": int((w > 0).sum()), "nx": int(((w > 0) & ~horiz).sum()),
                "ny": int(((w > 0) & horiz).sum())}
        if np.abs(dx).max() < 1e-5:
            break
    info["cov"] = np.linalg.inv(H)
    return pose, info


def lattice_heading(q, pose_pred):
    """Absolute heading from wall directions (all walls are axis-aligned), resolved to
    the multiple of 90 degrees nearest the prediction. Returns (heading, strength)."""
    dirs, ok = _orient(q)
    if ok.sum() < 8:
        return None, 0.0
    ang = np.arctan2(dirs[ok, 1], dirs[ok, 0])          # robot frame
    wts = 1.0 / (0.02 + q[ok, 0])
    z = np.exp(4j * ang)
    m = (wts * z).sum() / wts.sum()
    strength = float(np.abs(m))
    if strength < 0.3:
        return None, strength
    # walls at world angle 0 mod 90: robot-frame wall angle = -heading (mod 90)
    base = -np.angle(m) / 4.0
    k = np.round((pose_pred[2] - base) / (np.pi / 2))
    return base + k * np.pi / 2, strength


def lattice_candidates(q, pose_pred, half_range=0.75, step=0.005, top=4):
    """Several heading hypotheses (local maxima of the lattice concentration score),
    each with the lattice-phase positions nearest the prediction."""
    dirs, ok = _orient(q)
    if ok.sum() < 8:
        return []
    qq, dd = q[ok], dirs[ok]
    w = 1.0 / (1.0 + (qq[:, 0] / 0.8) ** 2)
    ths = pose_pred[2] + np.arange(-half_range, half_range + 1e-9, step)
    c, s = np.cos(ths)[:, None], np.sin(ths)[:, None]
    # classify per candidate heading (direction rotates with it)
    wx = c * dd[None, :, 0] - s * dd[None, :, 1]
    wy = s * dd[None, :, 0] + c * dd[None, :, 1]
    along_x = np.abs(wx) >= np.abs(wy)
    X = c * qq[None, :, 0] - s * qq[None, :, 1]
    Y = s * qq[None, :, 0] + c * qq[None, :, 1]
    k = 2 * np.pi / LATTICE
    wv = np.where(along_x, 0.0, w[None])
    wh = np.where(along_x, w[None], 0.0)
    zx = (wv * np.exp(1j * k * X)).sum(1)
    zy = (wh * np.exp(1j * k * Y)).sum(1)
    score = (np.abs(zx) + np.abs(zy)) / w.sum()
    peaks = [i for i in range(1, len(ths) - 1) if score[i] >= score[i - 1] and score[i] >= score[i + 1]]
    peaks = sorted(peaks, key=lambda i: -score[i])[:top]
    out = []
    for i in peaks:
        base_xy = []
        for z, ww in ((zx[i], wv[i]), (zy[i], wh[i])):
            if ww.sum() < 0.5 or np.abs(z) / ww.sum() < 0.4:
                base_xy.append(None)
            else:
                base_xy.append(-np.angle(z) / k)
        opts = []
        for j in range(2):
            if base_xy[j] is None:
                opts.append([pose_pred[j]])
            else:
                b = base_xy[j]
                n0 = np.round((pose_pred[j] - b) / LATTICE)
                cand = [b + LATTICE * (n0 + dn) for dn in (-1, 0, 1)]
                opts.append([v for v in cand if abs(v - pose_pred[j]) < 0.3])
        for x in opts[0]:
            for y in opts[1]:
                out.append((np.array([x, y, ths[i]]), float(score[i])))
    return out


def lattice_search(q, sigma, pose_pred, half_range=0.25, step=0.004):
    """Heading and lattice offsets by maximising the concentration of wall points on
    lines x = 0.4k (walls along y) and y = 0.4k (walls along x), circular statistics.
    Points are classified by local wall direction at the predicted heading. Position is
    resolved to the lattice phase nearest the prediction. Returns (pose, score)."""
    pose = np.array(pose_pred, dtype=float)
    dirs, ok = _orient(q)
    if ok.sum() < 8:
        return pose, 0.0
    qq = q[ok]
    dd = dirs[ok]
    c0, s0 = np.cos(pose_pred[2]), np.sin(pose_pred[2])
    wx = c0 * dd[:, 0] - s0 * dd[:, 1]
    wy = s0 * dd[:, 0] + c0 * dd[:, 1]
    along_x = np.abs(wx) >= np.abs(wy)
    w = 1.0 / (1.0 + (qq[:, 0] / 0.8) ** 2)
    ths = pose_pred[2] + np.arange(-half_range, half_range + 1e-9, step)
    c = np.cos(ths)[:, None]
    s = np.sin(ths)[:, None]
    X = c * qq[None, :, 0] - s * qq[None, :, 1]
    Y = s * qq[None, :, 0] + c * qq[None, :, 1]
    k = 2 * np.pi / LATTICE
    wv = np.where(along_x, 0.0, w)
    wh = np.where(along_x, w, 0.0)
    zx = (wv * np.exp(1j * k * X)).sum(1)
    zy = (wh * np.exp(1j * k * Y)).sum(1)
    score = (np.abs(zx) + np.abs(zy)) / w.sum()
    i = int(np.argmax(score))
    th = ths[i]
    if 0 < i < len(ths) - 1:
        a, b, cc = score[i - 1], score[i], score[i + 1]
        den = a - 2 * b + cc
        if den < 0:
            th = ths[i] + 0.5 * (a - cc) / den * step
    cth, sth = np.cos(th), np.sin(th)
    X = cth * qq[:, 0] - sth * qq[:, 1]
    Y = sth * qq[:, 0] + cth * qq[:, 1]
    pose[2] = th
    for j, (z, ww) in enumerate((((wv * np.exp(1j * k * X)).sum(), wv), ((wh * np.exp(1j * k * Y)).sum(), wh))):
        if ww.sum() < 0.5 or np.abs(z) / ww.sum() < 0.5:
            continue                      # no reliable walls in this direction
        base = -np.angle(z) / k
        pose[j] = base + LATTICE * np.round((pose_pred[j] - base) / LATTICE)
    return pose, float(score[i])


class Tracker:
    """Pose filter: action prediction with process noise, scan update by robust
    point-to-line Gauss-Newton against the lattice or a wall-segment map."""

    def __init__(self, pose, cov=None, wall_half: float = 0.0):
        self.pose = np.array(pose, dtype=float)
        self.cov = np.diag([1e-6, 1e-6, 1e-6]) if cov is None else np.array(cov, float)
        self.wall_half = float(wall_half)
        self.last = {}

    def predict(self, bits: int, repeat: int = 1):
        v, w = motion(bits)
        for _ in range(repeat):
            th = self.pose[2]
            self.pose = predict(self.pose, bits, 1)
            c, s = np.cos(th), np.sin(th)
            sa = 0.12 * abs(v) + 1e-4            # along-track
            sl = 0.03 * abs(v) + 1e-4            # lateral
            st = 0.04 * abs(w) + 0.004 * abs(v) + 1e-5
            Rm = np.array([[c, -s], [s, c]])
            Q = np.zeros((3, 3))
            Q[:2, :2] = Rm @ np.diag([sa**2, sl**2]) @ Rm.T
            Q[2, 2] = st**2
            F = np.eye(3)
            F[0, 2] = -v * s
            F[1, 2] = v * c
            self.cov = F @ self.cov @ F.T + Q

    def predict_delta(self, mean, cov):
        """Apply a robot-frame displacement (fwd, lat, dtheta) with its covariance."""
        th = self.pose[2]
        c, s = np.cos(th), np.sin(th)
        f, l, dth = mean
        self.pose = self.pose + np.array([c * f - s * l, s * f + c * l, dth])
        Rm = np.eye(3)
        Rm[:2, :2] = [[c, -s], [s, c]]
        F = np.eye(3)
        F[0, 2] = -s * f - c * l
        F[1, 2] = c * f - s * l
        self.cov = F @ self.cov @ F.T + Rm @ np.asarray(cov) @ Rm.T

    def update(self, q, sigma, segs=None, iters=8, gate=0.06, prior_mean=None, edges=None):
        pose0 = self.pose.copy() if prior_mean is None else np.array(prior_mean, float)
        P0inv = np.linalg.inv(self.cov)
        dirs, ok = _orient(q)
        map_edges = None
        if edges is not None and len(edges) and segs is None:
            edirs, eok = _edge_dirs(edges, q, dirs, ok)
            edges, edirs = edges[eok], edirs[eok]
            esig = 0.006 + 0.012 * edges[:, 0]
        elif edges is not None and len(edges) and isinstance(segs, MapField) and segs.ends is not None:
            map_edges = edges
            edges = None
        else:
            edges = None
        pose = self.pose.copy()
        H = P0inv
        res = None
        for _ in range(iters):
            if isinstance(segs, MapField):
                wh = self.wall_half if self.wall_half > 0.0 else segs.wall_half
                r, J, valid, wmul = field_residuals(q, dirs, ok, pose, segs, wall_half=wh)
            else:
                r, J, valid, wmul = residuals(q, dirs, ok, pose, segs)
            z = np.abs(r) / sigma
            w = wmul * np.where(z < 2.0, 1.0, 2.0 / np.maximum(z, 1e-9)) / sigma**2
            w[~valid | (np.abs(r) > gate)] = 0.0
            dp = pose - pose0
            dp[2] = wrap(dp[2])
            H = (J * w[:, None]).T @ J + P0inv
            g = (J * w[:, None]).T @ r + P0inv @ dp
            if map_edges is not None:
                re, Je, eok = edge_map_residuals(map_edges, pose, segs.ends, return_mask=True)
                if len(re):
                    rr_ = np.linalg.norm(map_edges[eok], axis=1)
                    es = 0.004 + 0.006 * np.minimum(rr_, 3.0)
                    ze = np.abs(re) / es
                    we = np.where(ze < 2.0, 1.0, 2.0 / np.maximum(ze, 1e-9)) / es**2
                    we[np.abs(re) > 0.03] = 0.0
                    H = H + (Je * we[:, None]).T @ Je
                    g = g + (Je * we[:, None]).T @ re
            if edges is not None and len(edges):
                re, Je = edge_residuals(edges, edirs, pose)
                ze = np.abs(re) / esig
                we = np.where(ze < 2.0, 1.0, 2.0 / np.maximum(ze, 1e-9)) / esig**2
                we[np.abs(re) > 0.045] = 0.0
                H = H + (Je * we[:, None]).T @ Je
                g = g + (Je * we[:, None]).T @ re
            step = -np.linalg.solve(H, g)
            pose = pose + step
            res = (r, w, wmul)
            if np.abs(step).max() < 1e-5:
                break
        self.pose = pose
        self.cov = np.linalg.inv(H)
        r, w, wmul = res
        used = w > 0
        dp = pose - pose0
        dp[2] = wrap(dp[2])
        z = np.abs(r) / sigma
        rho = wmul * np.where(z < 2.0, 0.5 * z**2, 2.0 * z - 2.0)
        rho = np.where(used, rho, 0.5 * (gate / sigma) ** 2 * 0 + 2.0 * 3.0)   # outliers: flat cost
        self.last = {"cost": float(rho.sum() + 0.5 * dp @ P0inv @ dp), "dcost": float(rho.sum()),
                     "n": int(used.sum()),
                     "rms": float(np.sqrt(np.mean((r[used] / sigma[used]) ** 2))) if used.any() else np.nan,
                     "frac": float(used.mean()) if len(used) else 0.0}
        return self.last


class FrameOdometry:
    """Per-frame motion of recordings captured every few ticks, from an empirical table
    keyed by (previous, current, next) action initials."""

    def __init__(self, path=None, interval: int = 3):
        import json
        from pathlib import Path
        if path is None:
            cand = Path(__file__).with_name(f"odom_c{interval}.json")
            path = cand if cand.exists() else Path(__file__).with_name("odom_c3.json")
            self.scale = 1.0 if cand.exists() else interval / 3.0
        else:
            path = Path(path)
            self.scale = 1.0
        self.table = json.loads(path.read_text())

    def __call__(self, prev: str, cur: str, nxt: str):
        key = prev[0] + cur[0] + nxt[0]
        e = self.table.get(key)
        if e is None:
            cands = [v for k, v in self.table.items() if k[1] == cur[0]]
            if not cands:
                return np.zeros(3), np.diag([(0.05 * self.scale) ** 2, 0.01**2, (0.2 * self.scale) ** 2])
            e = max(cands, key=lambda v: v["n"])
        cov = (self.scale**2) * np.array(e["cov"]) + np.diag([0.004**2, 0.003**2, 0.01**2])
        return self.scale * np.array(e["mean"]), cov


def _robust_prior(pose, pose0, cov0):
    dp = pose - pose0
    dp[2] = wrap(dp[2])
    m2 = float(dp @ np.linalg.solve(cov0, dp))
    m = np.sqrt(m2)
    return 0.5 * m2 if m < 3.0 else 3.0 * m - 4.5


def multi_update(tr: "Tracker", q, sigma, segs=None, search=0.3, edges=None, allow_recovery=True):
    """Update from the prediction and from heading/phase hypotheses; every candidate is
    scored by robust data cost + a robust (capped) prior under the original prediction
    covariance, so collisions can win only with clearly better data."""
    pose0, cov0 = tr.pose.copy(), tr.cov.copy()
    best = None

    def consider(init, cov_init, tag):
        nonlocal best
        tr.pose, tr.cov = init.copy(), cov_init.copy()
        info = tr.update(q, sigma, segs, prior_mean=pose0, edges=edges)
        if info["n"] < 15:
            return
        total = info["dcost"] + _robust_prior(tr.pose, pose0, cov0)
        if best is None or total < best[0]:
            best = (total, tr.pose.copy(), tr.cov.copy(), dict(info, tag=tag))

    consider(pose0, cov0, "pred")
    cand, sc = lattice_search(q, sigma, pose0, half_range=search)
    if sc > 0.3 and abs(wrap(cand[2] - pose0[2])) > 0.01:
        consider(np.array([pose0[0], pose0[1], cand[2]]), cov0, "heading")
    if allow_recovery and (best is None or best[3]["rms"] > 1.6):
        loose = np.diag([0.08**2, 0.08**2, 0.4**2])
        for c2, sc2 in lattice_candidates(q, pose0):
            consider(c2, loose, "recovered")
    if best is None:
        tr.pose, tr.cov = pose0, cov0
        tr.last = {"n": 0, "rms": np.nan, "frac": 0.0, "lost": True}
        return tr.last
    _, tr.pose, tr.cov, tr.last = best
    if tr.last["tag"] == "recovered":
        tr.cov = tr.cov + np.diag([0.02**2, 0.02**2, 0.05**2])
        tr.last["recovered"] = True
    return tr.last


def robust_update(tr: "Tracker", q, sigma, segs=None):
    """Update; if the scan disagrees with the prediction (e.g. after a collision),
    retry from a wide lattice heading search with an inflated prior."""
    pose0, cov0 = tr.pose.copy(), tr.cov.copy()
    info = tr.update(q, sigma, segs)
    if info["n"] >= 20 and info["rms"] < 2.0 and info["frac"] > 0.6:
        return info
    best = (info["rms"] if info["n"] >= 20 else np.inf, tr.pose.copy(), tr.cov.copy(), info)
    for half in (0.15, 0.45):
        cand, sc = lattice_search(q, sigma, pose0, half_range=half)
        tr.pose = cand
        tr.cov = np.diag([0.03**2, 0.03**2, (half / 2) ** 2])
        inf2 = tr.update(q, sigma, segs)
        key = inf2["rms"] if inf2["n"] >= 20 and inf2["frac"] > 0.4 else np.inf
        if key < best[0]:
            best = (key, tr.pose.copy(), tr.cov.copy(), dict(inf2, recovered=half))
    _, tr.pose, tr.cov, info = best
    if not np.isfinite(best[0]):
        tr.pose, tr.cov = pose0, cov0 + np.diag([1e-4, 1e-4, 1e-3])
        info = dict(info, lost=True)
    tr.last = info
    return info


def residuals(q, dirs, ok, pose, segs=None):
    """Signed point-to-structure residuals and Jacobians wrt (x, y, theta).

    ``segs`` None: lattice lines. Otherwise an array (n, 5): x0, y0, x1, y1, orient
    (0 = along x, 1 = along y), matched by wall orientation and nearest distance."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    P = np.stack([pose[0] + c * q[:, 0] - s * q[:, 1], pose[1] + s * q[:, 0] + c * q[:, 1]], 1)
    wd = np.stack([c * dirs[:, 0] - s * dirs[:, 1], s * dirs[:, 0] + c * dirs[:, 1]], 1)
    along_x = np.abs(wd[:, 0]) >= np.abs(wd[:, 1])
    n = len(q)
    J = np.zeros((n, 3))
    dxp = P[:, 0] - pose[0]
    dyp = P[:, 1] - pose[1]
    wmul = np.ones(n)
    if segs is None:
        rx = P[:, 0] - LATTICE * np.round(P[:, 0] / LATTICE)
        ry = P[:, 1] - LATTICE * np.round(P[:, 1] / LATTICE)
        # isolated wall cells can lie on odd 0.2 m lines: allowed, at reduced weight
        hx = G.CELL
        rx2 = P[:, 0] - hx * np.round(P[:, 0] / hx)
        ry2 = P[:, 1] - hx * np.round(P[:, 1] / hx)
        horiz = np.where(ok, along_x, np.abs(ry) < np.abs(rx))
        r4 = np.where(horiz, ry, rx)
        r2 = np.where(horiz, ry2, rx2)
        odd = np.abs(r2) < np.abs(r4) - 1e-9
        r = np.where(odd, r2, r4)
        wmul = np.where(odd, 0.25, 1.0)
        valid = np.ones(n, dtype=bool)
    else:
        r, horiz, valid = _seg_match(P, along_x, ok, segs)
    J[:, 0] = np.where(horiz, 0.0, 1.0)
    J[:, 1] = np.where(horiz, 1.0, 0.0)
    J[:, 2] = np.where(horiz, dxp, -dyp)
    return r, J, valid, wmul


def _seg_match(P, along_x, ok, segs, end_margin=0.015):
    """Match points to the nearest segment; residual is the perpendicular offset when
    the point projects inside the segment (plus margin)."""
    n = len(P)
    r = np.zeros(n)
    horiz = np.zeros(n, dtype=bool)
    valid = np.zeros(n, dtype=bool)
    if len(segs) == 0:
        return r, horiz, valid
    x0, y0, x1, y1, ori = (segs[:, i] for i in range(5))
    # perpendicular offsets and in-extent tests, (n, m)
    hx = ori == 0
    px = P[:, 0:1]
    py = P[:, 1:2]
    perp = np.where(hx[None], py - y0[None], px - x0[None])
    lo = np.where(hx, x0, y0)[None]
    hi = np.where(hx, x1, y1)[None]
    t = np.where(hx[None], px, py)
    outside = np.maximum(lo - end_margin - t, 0) + np.maximum(t - hi - end_margin, 0)
    dist = np.abs(perp) + 3.0 * outside
    # orientation consistency where known
    want = np.where(ok, along_x, True)
    mism = ok[:, None] & (hx[None] != along_x[:, None])
    dist = np.where(mism, np.inf, dist)
    j = np.argmin(dist, axis=1)
    best = dist[np.arange(n), j]
    r = perp[np.arange(n), j]
    horiz = hx[j]
    valid = np.isfinite(best) & (outside[np.arange(n), j] == 0)
    return r, horiz, valid


def map_segments(occ) -> np.ndarray:
    """Wall boxes of a 31-grid as zero-thickness segments (x0, y0, x1, y1, orient)."""
    b = G.wall_boxes(occ, 0.0)
    out = []
    for x0, y0, x1, y1 in b:
        if x1 - x0 >= y1 - y0:
            out.append((x0, y0, x1, y0, 0))
        else:
            out.append((x0, y0, x0, y1, 1))
    return np.asarray(out, dtype=float).reshape(-1, 5)


def map_endpoints(occ) -> np.ndarray:
    """End points of every rendered wall slab (candidate visible wall edges)."""
    pts = []
    for x0, y0, x1, y1 in G.wall_boxes(occ, 0.0):
        if x1 - x0 >= y1 - y0:
            pts += [(x0, y0), (x1, y0)]
        else:
            pts += [(x0, y0), (x0, y1)]
    pts = np.unique(np.round(np.asarray(pts), 4), axis=0)
    return pts


def edge_map_residuals(edges, pose, ends, gate=0.06, return_mask: bool = False):
    """Bearing residuals of detected wall edges against the nearest map wall end:
    lateral offset of the map end from the edge's viewing ray (metres at its range)."""
    if len(edges) == 0 or len(ends) == 0:
        if return_mask:
            return np.zeros(0), np.zeros((0, 3)), np.zeros(len(edges), dtype=bool)
        return np.zeros(0), np.zeros((0, 3))
    c, s = np.cos(pose[2]), np.sin(pose[2])
    P = np.stack([pose[0] + c * edges[:, 0] - s * edges[:, 1], pose[1] + s * edges[:, 0] + c * edges[:, 1]], 1)
    d2 = ((P[:, None, :] - ends[None]) ** 2).sum(2)
    j = np.argmin(d2, 1)
    ok = d2[np.arange(len(P)), j] < gate**2
    E = ends[j[ok]]
    q = edges[ok]
    rng = np.linalg.norm(q, axis=1)

    def lateral(ps):
        cc, ss = np.cos(ps[2]), np.sin(ps[2])
        # map end in the robot frame
        dx, dy = E[:, 0] - ps[0], E[:, 1] - ps[1]
        fx, fy = cc * dx + ss * dy, -ss * dx + cc * dy
        # signed angle between the edge ray and the map end, times range
        return (np.arctan2(fy, fx) - np.arctan2(q[:, 1], q[:, 0])) * rng

    r = lateral(pose)
    r = (r / np.maximum(rng, 1e-6) + np.pi) % (2 * np.pi) - np.pi
    r = r * rng
    J = np.zeros((len(r), 3))
    for k, h in enumerate((1e-4, 1e-4, 1e-5)):
        dp = np.zeros(3)
        dp[k] = h
        rp = lateral(pose + dp)
        rp = ((rp / np.maximum(rng, 1e-6) + np.pi) % (2 * np.pi) - np.pi) * rng
        J[:, k] = (rp - r) / h
    if return_mask:
        return r, J, ok
    return r, J


class MapField:
    """Nearest-wall lookups at 1 cm for fast point-to-wall residuals against a known map.

    For walls along x (orient 0) we store, per raster point, the y of the nearest such
    wall whose extent covers the point's x (within a margin); likewise for walls along y.
    """

    def __init__(self, occ, res=0.01, margin=0.012, reach=0.25, lattice_fallback: bool = False,
                 wall_half: float = 0.0):
        segs = map_segments(occ)
        self.ends = map_endpoints(occ)
        self.lattice_fallback = bool(lattice_fallback)
        self.wall_half = float(wall_half)
        n = int(round((np.asarray(occ).shape[0] - 1) * G.CELL / res)) + 1
        self.res, self.n = res, n
        self.wall = []
        for o in (0, 1):
            best = np.full((n, n), np.inf)
            coord = np.full((n, n), np.nan)
            for x0, y0, x1, y1, ori in segs:
                if int(ori) != o:
                    continue
                if o == 0:
                    ix0 = max(0, int(np.ceil((x0 - margin) / res)))
                    ix1 = min(n - 1, int(np.floor((x1 + margin) / res)))
                    iy0 = max(0, int(np.ceil((y0 - reach) / res)))
                    iy1 = min(n - 1, int(np.floor((y0 + reach) / res)))
                    if ix0 > ix1 or iy0 > iy1:
                        continue
                    ys_sub = (np.arange(iy0, iy1 + 1) * res)[:, None]
                    d = np.abs(ys_sub - y0)
                    c = y0
                else:
                    ix0 = max(0, int(np.ceil((x0 - reach) / res)))
                    ix1 = min(n - 1, int(np.floor((x0 + reach) / res)))
                    iy0 = max(0, int(np.ceil((y0 - margin) / res)))
                    iy1 = min(n - 1, int(np.floor((y1 + margin) / res)))
                    if ix0 > ix1 or iy0 > iy1:
                        continue
                    xs_sub = (np.arange(ix0, ix1 + 1) * res)[None, :]
                    d = np.abs(xs_sub - x0)
                    c = x0
                b_sub = best[iy0:iy1 + 1, ix0:ix1 + 1]
                upd = (d < b_sub) & (d < reach)
                b_sub[upd] = np.broadcast_to(d, b_sub.shape)[upd]
                coord[iy0:iy1 + 1, ix0:ix1 + 1][upd] = c
            self.wall.append(coord)

    def lookup(self, o, x, y):
        i = np.clip(np.round(x / self.res).astype(int), 0, self.n - 1)
        j = np.clip(np.round(y / self.res).astype(int), 0, self.n - 1)
        return self.wall[o][j, i]


def field_residuals(q, dirs, ok, pose, field: MapField, wall_half: float | None = None):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    P = np.stack([pose[0] + c * q[:, 0] - s * q[:, 1], pose[1] + s * q[:, 0] + c * q[:, 1]], 1)
    wd = np.stack([c * dirs[:, 0] - s * dirs[:, 1], s * dirs[:, 0] + c * dirs[:, 1]], 1)
    along_x = np.abs(wd[:, 0]) >= np.abs(wd[:, 1])
    wy = field.lookup(0, P[:, 0], P[:, 1])
    wx = field.lookup(1, P[:, 0], P[:, 1])
    wh = field.wall_half if wall_half is None else float(wall_half)
    if wh > 0.0:
        wy = wy + np.sign(pose[1] - wy) * wh
        wx = wx + np.sign(pose[0] - wx) * wh
    ry = P[:, 1] - wy
    rx = P[:, 0] - wx
    ay = np.where(np.isfinite(ry), np.abs(ry), np.inf)
    ax = np.where(np.isfinite(rx), np.abs(rx), np.inf)
    horiz = np.where(ok, along_x, ay <= ax)
    r = np.where(horiz, ry, rx)
    valid = np.isfinite(r)
    wmul = np.ones(len(q))
    if getattr(field, "lattice_fallback", False) and not valid.all():
        # In unexplored frontiers where no mapped wall is nearby, fall back to the 0.4 m lattice
        lrx = P[:, 0] - LATTICE * np.round(P[:, 0] / LATTICE)
        lry = P[:, 1] - LATTICE * np.round(P[:, 1] / LATTICE)
        lhoriz = np.where(ok, along_x, np.abs(lry) < np.abs(lrx))
        lr = np.where(lhoriz, lry, lrx)
        horiz = np.where(valid, horiz, lhoriz)
        r = np.where(valid, r, lr)
        wmul = np.where(valid, 1.0, 0.5)
        valid = np.ones(len(q), dtype=bool)
    else:
        r = np.where(valid, r, 0.0)
    n = len(q)
    J = np.zeros((n, 3))
    J[:, 0] = np.where(horiz, 0.0, 1.0)
    J[:, 1] = np.where(horiz, 1.0, 0.0)
    J[:, 2] = np.where(horiz, P[:, 0] - pose[0], -(P[:, 1] - pose[1]))
    return r, J, valid, wmul
