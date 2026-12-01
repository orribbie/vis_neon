"""Wall-map estimation from posed scans.

A ``#`` grid cell (r, c) at (0.2c, 0.2r) renders up to four 0.1 m stubs (E, W, N, S;
see geometry.cell_stubs). Every stub is one 0.1 m *piece* of a line y = 0.2r (E/W) or
x = 0.2c (N/S). We count per piece rays that ended on it (hits) and rays that crossed
it (misses), then infer the grid jointly (iterated conditional modes), since a cell's
rendered stubs depend on its neighbours.
"""
from __future__ import annotations

import numpy as np

from . import geometry as G

PIECE = 0.1
EPS_MISS = 0.12      # P(ray crosses | piece present): pose/edge errors
EPS_HIT = 0.04       # P(ray ends on | piece absent)
LLR_HIT = np.log((1 - EPS_MISS) / EPS_HIT)
LLR_MISS = np.log(EPS_MISS / (1 - EPS_HIT))


class WallEvidence:
    def __init__(self, n: int = 31):
        # [orient, line, piece]; orient 0: lines y = 0.2*line, piece p spans x in
        # [0.1p, 0.1p + 0.1]; orient 1: lines x = 0.2*line, piece spans y likewise.
        self.n = n
        self.np_ = 2 * (n - 1)
        self.hit = np.zeros((2, n, self.np_))
        self.miss = np.zeros((2, n, self.np_))

    def add_scan(self, pose, depth, weight, slopes=G.SLOPE, max_depth=2.0, w_scale=1.0):
        from .track import _orient
        m = np.isfinite(depth) & (weight > 0) & (depth < max_depth)
        if m.sum() < 3:
            return
        x, y, th = pose
        c, s = np.cos(th), np.sin(th)
        d = depth[m]
        a = slopes[m]
        q = np.stack([d, d * a], 1)
        dirs, ok = _orient(q)
        dx = c - a * s
        dy = s + a * c
        px = x + d * dx
        py = y + d * dy
        wt = w_scale * np.minimum(1.0, 0.8 / np.maximum(d, 0.3)) ** 2
        L = G.CELL
        ex = np.abs(px - L * np.round(px / L))
        ey = np.abs(py - L * np.round(py / L))
        wdx = c * dirs[:, 0] - s * dirs[:, 1]
        wdy = s * dirs[:, 0] + c * dirs[:, 1]
        along_x = np.where(ok, np.abs(wdx) >= np.abs(wdy), ey < ex)
        tol = 0.015 + 0.03 * d * d
        on_h = along_x & (ey < tol)
        on_v = ~along_x & (ex < tol)
        self._acc(self.hit, 0, np.round(py[on_h] / L), px[on_h], wt[on_h])
        self._acc(self.hit, 1, np.round(px[on_v] / L), py[on_v], wt[on_v])
        # misses: line crossings strictly before the hit
        for orient, p0, dp, q0, dq in ((1, x, dx, y, dy), (0, y, dy, x, dx)):
            lo = np.minimum(p0, p0 + d * dp)
            hi = np.maximum(p0, p0 + d * dp)
            k0 = np.ceil(lo / L).astype(int)
            k1 = np.floor(hi / L).astype(int)
            kmax = int((k1 - k0).max(initial=-1)) + 1
            for j in range(kmax):
                k = k0 + j
                okk = k <= k1
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = (k * L - p0) / dp
                okk &= np.isfinite(t) & (t > 0.03) & (t < d - (0.03 + 0.04 * d * d))
                if not okk.any():
                    continue
                qq = q0 + t[okk] * dq[okk]
                frac = qq / PIECE - np.floor(qq / PIECE)
                good = (frac > 0.15) & (frac < 0.85)
                self._acc(self.miss, orient, k[okk][good].astype(float), qq[good], wt[okk][good])

    def _acc(self, arr, orient, line, along, wt):
        li = line.astype(int)
        pi = np.floor(along / PIECE).astype(int)
        ok = (li >= 0) & (li < self.n) & (pi >= 0) & (pi < self.np_)
        np.add.at(arr[orient], (li[ok], pi[ok]), wt[ok])

    def merge(self, other: "WallEvidence"):
        self.hit += other.hit
        self.miss += other.miss

    # -- inference

    def piece_llr(self):
        """log P(evidence | piece present) - log P(evidence | absent)."""
        return self.hit * LLR_HIT + self.miss * LLR_MISS

    def stub_llr(self):
        """LLR per cell and stub direction: array (n, n, 4) for E, W, N, S; plus the
        total evidence weight per stub."""
        n = self.n
        llr = self.piece_llr()
        tot = self.hit + self.miss
        out = np.zeros((n, n, 4))
        wgt = np.zeros((n, n, 4))
        for r in range(n):
            for c in range(n):
                for k, (o, line, p) in enumerate((
                        (0, r, 2 * c), (0, r, 2 * c - 1), (1, c, 2 * r), (1, c, 2 * r - 1))):
                    if 0 <= p < self.np_:
                        out[r, c, k] = llr[o, line, p]
                        wgt[r, c, k] = tot[o, line, p]
        return out, wgt

    def to_grid(self, min_obs=1.5, iters=6, fixed=None):
        """ICM estimate of the grid. Returns (occ float 0/1, known bool)."""
        n = self.n
        S, W = self.stub_llr()
        cand = np.ones((n, n), dtype=bool)
        cand[1::2, 1::2] = False                       # room centres are never walls
        prior = np.where((np.arange(n)[:, None] % 2 == 0) & (np.arange(n)[None] % 2 == 0),
                         np.log(0.6 / 0.4), np.log(0.45 / 0.55))
        o = cand & ((S * (W > 0)).sum(2) > 0)
        if fixed is not None:
            for (r, c), v in fixed.items():
                o[r, c] = v

        def local_ll(r, c):
            tot = 0.0
            for rr, cc in ((r, c), (r, c + 1), (r, c - 1), (r + 1, c), (r - 1, c)):
                if 0 <= rr < n and 0 <= cc < n and o[rr, cc]:
                    st = G.cell_stubs(o, rr, cc)
                    tot += sum(S[rr, cc, k] for k in range(4) if st[k])
            return tot

        for _ in range(iters):
            changed = 0
            for r in range(n):
                for c in range(n):
                    if not cand[r, c] or (fixed is not None and (r, c) in fixed):
                        continue
                    if W[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].sum() == 0:
                        continue
                    cur = o[r, c]
                    o[r, c] = True
                    l1 = local_ll(r, c) + prior[r, c]
                    o[r, c] = False
                    l0 = local_ll(r, c)
                    o[r, c] = l1 > l0
                    changed += int(o[r, c] != cur)
            if changed == 0:
                break
        known = ~cand | (W.sum(2) >= min_obs)
        return o.astype(float), known


def crop_maze(occ, known, size: int = 31, spawn_canvas=None, spawn_cell=(13, 1)):
    """The size x size window (offset at even indices) whose border best matches a
    closed outer wall while keeping the most observed wall cells. An explored region
    enclosed by walls can fit several windows equally well; ties go to the window that
    puts the spawn at ``spawn_cell`` (where the maze generator places it).
    Returns (occ31, known31, (r0, c0))."""
    n = occ.shape[0]
    cand = np.ones((n, n), dtype=bool)
    cand[1::2, 1::2] = False                 # room centres are never evidence
    kw = known & cand
    border = np.zeros((size, size), dtype=bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    best = None
    for r0 in range(0, n - size + 1, 2):
        for c0 in range(0, n - size + 1, 2):
            o = occ[r0:r0 + size, c0:c0 + size]
            k = kw[r0:r0 + size, c0:c0 + size]
            bk = border & k
            b_wall = int((bk & (o > 0.5)).sum())
            b_free = int((bk & (o <= 0.5)).sum())
            outside = int(kw.sum() - k.sum())
            score = b_wall - 5 * b_free - 0.5 * outside
            tie = 0.0
            if spawn_canvas is not None:
                tie = -abs(spawn_canvas[0] - r0 - spawn_cell[0]) - abs(spawn_canvas[1] - c0 - spawn_cell[1])
            key = (score, tie)
            if best is None or key > best[0]:
                best = (key, r0, c0)
    _, r0, c0 = best
    o = occ[r0:r0 + size, c0:c0 + size].copy()
    k = known[r0:r0 + size, c0:c0 + size].copy()
    o[border] = 1
    k[border] = True
    return o, k, (r0, c0)
