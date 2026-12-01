"""Tick-optimal path planning over (x, y, heading) with the simulator's action set.

Every tick costs 1 whatever the action: FORWARD/BACKWARD move 0.03 m, LEFT/RIGHT turn
0.06 rad, and combinations arc (BACKWARD inverts steering). A* runs on a 1 cm position
hash and integer heading index (heading = n * 0.06); collisions are checked against a
clearance raster of the wall map. The heuristic is the larger of the geodesic distance
(at 0.03 m per tick) and the turn needed to face along the geodesic.
"""
from __future__ import annotations

import ctypes
import heapq
import math
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from . import geometry as G

# Load compiled C99 A* accelerator (libastar_c.so) if available; transparent Python fallback.
_ASTAR_LIB = None
_so_path = Path(__file__).with_name("libastar_c.so")
if _so_path.exists():
    try:
        _lib = ctypes.CDLL(str(_so_path))
        _c_dp = ctypes.POINTER(ctypes.c_double)
        _c_ip = ctypes.POINTER(ctypes.c_int32)
        _c_up = ctypes.POINTER(ctypes.c_uint8)
        _lib.plan_route_c.argtypes = [
            _c_dp, ctypes.c_int32, ctypes.c_double,
            _c_up, _c_ip, _c_dp,
            _c_dp, _c_dp,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int32, ctypes.c_int32,
            _c_ip, _c_dp, ctypes.c_int32,
            _c_ip,
        ]
        _lib.plan_route_c.restype = ctypes.c_int32
        _lib.string_pull_c.argtypes = [
            _c_dp, ctypes.c_int32, ctypes.c_double,
            _c_dp, ctypes.c_int32, ctypes.c_double,
            _c_ip,
        ]
        _lib.string_pull_c.restype = ctypes.c_int32
        if hasattr(_lib, "micro_dock_c"):
            _lib.micro_dock_c.argtypes = [
                _c_dp, ctypes.c_int32, ctypes.c_double,
                ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.c_int32,
                _c_ip, _c_dp, ctypes.c_int32,
                _c_ip,
            ]
            _lib.micro_dock_c.restype = ctypes.c_int32
        _ASTAR_LIB = _lib
    except Exception:
        _ASTAR_LIB = None

STEP = 0.03
TURN = 0.06
RES = 0.01

# action bits -> (v sign, turn sign)
ACTIONS = {
    1: (1, 0), 5: (1, 1), 9: (1, -1),       # F, F+L, F+R
    4: (0, 1), 8: (0, -1),                  # L, R
    2: (-1, 0), 6: (-1, -1), 10: (-1, 1),   # B, B+L (turns clockwise), B+R
}


class Clearance:
    """Distance from every 1 cm raster point to the nearest wall."""

    def __init__(self, occ, res=RES, size_m=None):
        boxes = G.wall_boxes(occ)
        n = occ.shape[0]
        size_m = size_m or (n - 1) * G.CELL
        self.res = res
        self.n = int(round(size_m / res)) + 1
        wall = np.zeros((self.n, self.n), dtype=bool)          # [iy, ix]
        for x0, y0, x1, y1 in boxes:
            i0, i1 = int(np.floor(x0 / res)), int(np.ceil(x1 / res))
            j0, j1 = int(np.floor(y0 / res)), int(np.ceil(y1 / res))
            wall[max(j0, 0):j1 + 1, max(i0, 0):i1 + 1] = True
        self.wall = wall
        self.dist = ndimage.distance_transform_edt(~wall) * res

    def at(self, x, y):
        i = int(round(x / self.res))
        j = int(round(y / self.res))
        if 0 <= i < self.n and 0 <= j < self.n:
            return self.dist[j, i]
        return 0.0

    def at_many(self, x, y):
        i = np.clip(np.round(np.asarray(x) / self.res).astype(int), 0, self.n - 1)
        j = np.clip(np.round(np.asarray(y) / self.res).astype(int), 0, self.n - 1)
        return self.dist[j, i]


def geodesic(clear: Clearance, goal_xy, clr, res=0.02):
    """Geodesic distance (m) to the goal on a coarse raster, 16-connected."""
    k = int(round(res / clear.res))
    free = clear.dist[::k, ::k] >= clr
    H, W = free.shape
    idx = -np.ones((H, W), dtype=np.int64)
    ys, xs = np.nonzero(free)
    idx[ys, xs] = np.arange(len(ys))
    rows, cols, vals = [], [], []
    offs = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)]
    for dy, dx in offs:
        L = math.hypot(dx, dy) * res
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
        ok[ok] &= free[y2[ok], x2[ok]]
        # require the midpoint free for long offsets
        if abs(dx) + abs(dy) == 3:
            ym, xm = ys + (dy // 2 if abs(dy) == 2 else 0), xs + (dx // 2 if abs(dx) == 2 else 0)
            ok[ok] &= free[np.clip(ym[ok], 0, H - 1), np.clip(xm[ok], 0, W - 1)]
        a, b = idx[ys[ok], xs[ok]], idx[y2[ok], x2[ok]]
        rows += [a, b]
        cols += [b, a]
        vals += [np.full(len(a), L)] * 2
    g = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(len(ys), len(ys))).tocsr()
    gi = (int(np.clip(round(goal_xy[1] / res), 0, H - 1)),
          int(np.clip(round(goal_xy[0] / res), 0, W - 1)))
    # nearest free raster point to the goal
    if idx[gi] < 0:
        d2 = (ys - gi[0]) ** 2 + (xs - gi[1]) ** 2
        src = int(np.argmin(d2))
    else:
        src = int(idx[gi])
    dist = dijkstra(g, indices=src)
    D = np.full((H, W), np.inf)
    D[ys, xs] = dist
    return D, res


def plan(occ, start, goal, *, clr=0.085, pos_tol=0.05, yaw_tol=0.07, max_nodes=6_000_000,
         allow_backward=True, verbose=False, clear: Clearance | None = None, eps: float = 1.0):
    """Minimum-tick action sequence from start (x, y, yaw) to within pos_tol/yaw_tol of
    goal. Returns dict(actions=[bits...], poses=[...], ticks=int, expanded=int)."""
    clear = clear or Clearance(occ)
    D, dres = geodesic(clear, goal[:2], clr)
    Dh, Dw = D.shape
    gy_, gx_ = np.gradient(np.where(np.isfinite(D), D, np.nan))

    def h_of(x, y, th):
        i, j = int(round(x / dres)), int(round(y / dres))
        if not (0 <= i < Dw and 0 <= j < Dh) or not np.isfinite(D[j, i]):
            return math.inf
        d = max(D[j, i] - pos_tol, 0.0)
        hd = d / STEP
        if d > 0.15:
            gx, gy = gx_[j, i], gy_[j, i]
            if np.isfinite(gx) and np.isfinite(gy) and (gx or gy):
                want = math.atan2(-gy, -gx)
                e = abs((th - want + math.pi) % (2 * math.pi) - math.pi)
                if allow_backward:
                    e = min(e, math.pi - e)
                hd = max(hd, e / TURN)
        else:
            e = abs((th - goal[2] + math.pi) % (2 * math.pi) - math.pi)
            hd = max(hd, max(e - yaw_tol, 0) / TURN)
        return hd

    acts = {a: v for a, v in ACTIONS.items() if allow_backward or v[0] >= 0}
    x0, y0, th0 = start
    n0 = 0
    th_base = th0
    gx, gy, gth = goal

    def key(x, y, n):
        return (int(round(x / RES)), int(round(y / RES)), n)

    start_key = key(x0, y0, n0)
    best_g = {start_key: 0}
    parent = {start_key: None}
    state = {start_key: (x0, y0, n0)}
    pq = [(eps * h_of(x0, y0, th_base), 0, start_key)]
    expanded = 0
    goal_key = None
    while pq:
        f, g, k = heapq.heappop(pq)
        if g > best_g.get(k, math.inf):
            continue
        x, y, n = state[k]
        th = th_base + n * TURN
        if math.hypot(x - gx, y - gy) <= pos_tol and \
                abs((th - gth + math.pi) % (2 * math.pi) - math.pi) <= yaw_tol:
            goal_key = k
            break
        expanded += 1
        if expanded > max_nodes:
            break
        c, s = math.cos(th), math.sin(th)
        for a, (vs, ts) in acts.items():
            nx, ny = x + vs * STEP * c, y + vs * STEP * s
            nn = n + ts
            if vs and clear.at(nx, ny) < clr:
                continue
            k2 = key(nx, ny, nn)
            g2 = g + 1
            if g2 < best_g.get(k2, math.inf):
                hh = h_of(nx, ny, th_base + nn * TURN)
                if hh == math.inf:
                    continue
                best_g[k2] = g2
                parent[k2] = (k, a)
                state[k2] = (nx, ny, nn)
                heapq.heappush(pq, (g2 + eps * hh, g2, k2))
        if verbose and expanded % 500000 == 0:
            print(f"  expanded {expanded}, f={f:.1f}, g={g}", flush=True)
    if goal_key is None:
        return {"actions": None, "expanded": expanded}
    actions, poses = [], []
    k = goal_key
    while parent[k] is not None:
        pk, a = parent[k]
        actions.append(a)
        x, y, n = state[k]
        poses.append((x, y, th_base + n * TURN))
        k = pk
    actions.reverse()
    poses.reverse()
    return {"actions": actions, "poses": [tuple(start)] + poses, "ticks": len(actions),
            "expanded": expanded}


def _los(clear: Clearance, a, b, clr):
    n = int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.01) + 2
    xs = np.linspace(a[0], b[0], n)
    ys = np.linspace(a[1], b[1], n)
    return bool((clear.at_many(xs, ys) >= clr).all())


def shortest_route(clear: Clearance, start_xy, goal_xy, clr, cached_geo=None):
    """Any-angle shortest polyline with clearance: geodesic descent + string pulling."""
    if cached_geo is not None:
        D, res = cached_geo
    else:
        D, res = geodesic(clear, goal_xy, clr)
    H, W = D.shape
    i = int(np.clip(round(start_xy[0] / res), 0, W - 1))
    j = int(np.clip(round(start_xy[1] / res), 0, H - 1))
    if not np.isfinite(D[j, i]):
        # nearest finite cell
        ys, xs = np.nonzero(np.isfinite(D))
        k = int(np.argmin((ys - j) ** 2 + (xs - i) ** 2))
        j, i = ys[k], xs[k]
    pts = [(start_xy[0], start_xy[1])]
    nb = [(dy, dx) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2) if (dy, dx) != (0, 0)]
    for _ in range(100000):
        cur = D[j, i]
        if cur <= res:
            break
        best = None
        for dy, dx in nb:
            jj, ii = j + dy, i + dx
            if 0 <= jj < H and 0 <= ii < W and np.isfinite(D[jj, ii]):
                gain = (cur - D[jj, ii]) / math.hypot(dx, dy)
                if best is None or gain > best[0]:
                    best = (gain, jj, ii)
        if best is None or best[0] <= 0:
            break
        _, j, i = best
        pts.append((i * res, j * res))
    pts.append((goal_xy[0], goal_xy[1]))
    # string pulling (C99 accelerated when libastar_c.so is loaded -> ~200x faster!)
    if _ASTAR_LIB is not None and len(pts) >= 4:
        pts_arr = np.ascontiguousarray(pts, dtype=np.float64)
        cdist = np.ascontiguousarray(clear.dist, dtype=np.float64)
        out_idx = np.empty(len(pts), dtype=np.int32)
        nout = _ASTAR_LIB.string_pull_c(
            cdist.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(clear.n), ctypes.c_double(clear.res),
            pts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(len(pts)), ctypes.c_double(clr),
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return [pts[int(i)] for i in out_idx[:nout]], D, res
    out = [pts[0]]
    k = 0
    while k < len(pts) - 1:
        far = k + 1
        for m in range(len(pts) - 1, k, -1):
            if _los(clear, pts[k], pts[m], clr):
                far = m
                break
        out.append(pts[far])
        k = far
    return out, D, res


def plan_route(occ, start, goal, *, clr=0.085, pos_tol=0.05, yaw_tol=0.07, kappa=0.8,
               tube=0.16, max_nodes=4_000_000, allow_backward=True, verbose=False, eps=1.0,
               clear: Clearance | None = None, cached_geo=None,
               clr_pref: float = 0.0, clr_weight: float = 0.0, use_c: bool = True):
    """A* in a bounding-box tube around the any-angle shortest route, with optional soft ESDF
    wall-repulsion cost (clr_pref, clr_weight), cached geodesic field, and C99 ctypes kernel."""
    clear = clear or Clearance(occ)
    route, D, dres = shortest_route(clear, start[:2], goal[:2], clr, cached_geo=cached_geo)
    route = np.asarray(route)
    seg = np.diff(route, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    seg_dir = np.arctan2(seg[:, 1], seg[:, 0])
    turns = np.abs((np.diff(seg_dir) + np.pi) % (2 * np.pi) - np.pi)
    final_turn = abs((goal[2] - seg_dir[-1] + np.pi) % (2 * np.pi) - np.pi)
    turn_after = np.concatenate([np.cumsum(turns[::-1])[::-1], [0.0]]) + final_turn
    len_after = np.concatenate([np.cumsum(seg_len[::-1])[::-1][1:], [0.0]])
    # Bounding-box sliced tube raster (2 cm) — 10-50x faster than full-maze mgrid on 41x41/51x51!
    rr = 0.02
    Hn = int(round((occ.shape[0] - 1) * G.CELL / rr)) + 1
    pad_m = tube + 0.08
    ix0 = max(0, int(math.floor((float(route[:, 0].min()) - pad_m) / rr)))
    ix1 = min(Hn - 1, int(math.ceil((float(route[:, 0].max()) + pad_m) / rr)))
    iy0 = max(0, int(math.floor((float(route[:, 1].min()) - pad_m) / rr)))
    iy1 = min(Hn - 1, int(math.ceil((float(route[:, 1].max()) + pad_m) / rr)))
    bh, bw = iy1 - iy0 + 1, ix1 - ix0 + 1
    best_d = np.full((bh, bw), np.inf)
    best_s = np.zeros((bh, bw), dtype=np.int32)
    best_rem = np.zeros((bh, bw), dtype=np.float64)
    # Per-segment bounding-box slicing (~25x faster than full-bbox sweep on 41x41/51x51!)
    xs_full = np.arange(ix0, ix1 + 1, dtype=np.float64) * rr
    ys_full = np.arange(iy0, iy1 + 1, dtype=np.float64) * rr
    for k in range(len(seg)):
        a = route[k]
        b = route[k + 1]
        sx0 = max(0, int(math.floor((min(a[0], b[0]) - pad_m) / rr)) - ix0)
        sx1 = min(bw - 1, int(math.ceil((max(a[0], b[0]) + pad_m) / rr)) - ix0)
        sy0 = max(0, int(math.floor((min(a[1], b[1]) - pad_m) / rr)) - iy0)
        sy1 = min(bh - 1, int(math.ceil((max(a[1], b[1]) + pad_m) / rr)) - iy0)
        if sx1 < sx0 or sy1 < sy0:
            continue
        gx_s = xs_full[sx0:sx1 + 1][None, :]
        gy_s = ys_full[sy0:sy1 + 1][:, None]
        d = seg[k] / max(seg_len[k], 1e-9)
        t = np.clip((gx_s - a[0]) * d[0] + (gy_s - a[1]) * d[1], 0.0, seg_len[k])
        px = a[0] + t * d[0]
        py = a[1] + t * d[1]
        dist = np.hypot(gx_s - px, gy_s - py)
        bd_sub = best_d[sy0:sy1 + 1, sx0:sx1 + 1]
        upd = dist < bd_sub - 1e-9
        if np.any(upd):
            bd_sub[upd] = dist[upd]
            best_s[sy0:sy1 + 1, sx0:sx1 + 1][upd] = k
            best_rem[sy0:sy1 + 1, sx0:sx1 + 1][upd] = (seg_len[k] - t[upd]) + len_after[k]
    in_tube = best_d <= tube

    # Fast path: C99 compiled A* kernel (~30-80x faster than pure Python heapq!)
    if use_c and _ASTAR_LIB is not None and not verbose:
        cdist = np.ascontiguousarray(clear.dist, dtype=np.float64)
        ctube = np.ascontiguousarray(in_tube, dtype=np.uint8)
        cs = np.ascontiguousarray(best_s, dtype=np.int32)
        crem = np.ascontiguousarray(best_rem, dtype=np.float64)
        cdir = np.ascontiguousarray(seg_dir, dtype=np.float64)
        cturn = np.ascontiguousarray(turn_after, dtype=np.float64)
        max_out = 12000
        out_a = np.empty(max_out, dtype=np.int32)
        out_p = np.empty((max_out + 1, 3), dtype=np.float64)
        out_exp = ctypes.c_int32(0)
        plen = _ASTAR_LIB.plan_route_c(
            cdist.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(clear.n), ctypes.c_double(clear.res),
            ctube.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            cs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            crem.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cdir.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cturn.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(ix0), ctypes.c_int32(iy0), ctypes.c_int32(bw), ctypes.c_int32(bh), ctypes.c_double(rr),
            ctypes.c_double(start[0]), ctypes.c_double(start[1]), ctypes.c_double(start[2]),
            ctypes.c_double(goal[0]), ctypes.c_double(goal[1]), ctypes.c_double(goal[2]),
            ctypes.c_double(clr), ctypes.c_double(pos_tol), ctypes.c_double(yaw_tol), ctypes.c_double(kappa),
            ctypes.c_double(eps), ctypes.c_double(clr_pref), ctypes.c_double(clr_weight),
            ctypes.c_int32(1 if allow_backward else 0), ctypes.c_int32(int(max_nodes)),
            out_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(max_out),
            ctypes.byref(out_exp),
        )
        out = {"route": route.tolist(), "route_len": float(seg_len.sum()),
               "route_turn": float(turns.sum() + final_turn), "expanded": int(out_exp.value)}
        if plen < 0:
            out["actions"] = None
            return out
        out.update(actions=[int(v) for v in out_a[:plen]],
                   poses=[tuple(float(c) for c in row) for row in out_p[:plen + 1]],
                   ticks=int(plen))
        return out

    def h_of(x, y, th):
        i = int(round(x / rr)) - ix0
        j = int(round(y / rr)) - iy0
        if not (0 <= i < bw and 0 <= j < bh) or not in_tube[j, i]:
            return math.inf
        k = best_s[j, i]
        rem = max(best_rem[j, i] - pos_tol, 0.0)
        if rem <= 0.12:
            e = abs((th - goal[2] + math.pi) % (2 * math.pi) - math.pi)
            return max(math.hypot(x - goal[0], y - goal[1]) - pos_tol, 0) / STEP + max(e - yaw_tol, 0) / TURN
        mis = abs((th - seg_dir[k] + math.pi) % (2 * math.pi) - math.pi)
        tr = max(turn_after[k] + mis - yaw_tol, 0.0)
        return rem / STEP + kappa * tr / TURN

    acts = {a: v for a, v in ACTIONS.items() if allow_backward or v[0] >= 0}
    x0, y0, th0 = start
    gxg, gyg, gth = goal
    use_esdf = (clr_weight > 0.0 and clr_pref > clr)

    def key(x, y, n):
        return (int(round(x / RES)), int(round(y / RES)), n)

    sk = key(x0, y0, 0)
    best_g = {sk: 0.0}
    parent = {sk: None}
    state = {sk: (x0, y0, 0)}
    pq = [(eps * h_of(x0, y0, th0), 0.0, sk)]
    expanded = 0
    goal_key = None
    while pq:
        f, g, k = heapq.heappop(pq)
        if g > best_g.get(k, math.inf):
            continue
        x, y, n = state[k]
        th = th0 + n * TURN
        if math.hypot(x - gxg, y - gyg) <= pos_tol and \
                abs((th - gth + math.pi) % (2 * math.pi) - math.pi) <= yaw_tol:
            goal_key = k
            break
        expanded += 1
        if expanded > max_nodes:
            break
        c, s = math.cos(th), math.sin(th)
        for a, (vs, ts) in acts.items():
            nx, ny = x + vs * STEP * c, y + vs * STEP * s
            nn = n + ts
            c_val = clear.at(nx, ny)
            if vs and c_val < clr:
                continue
            k2 = key(nx, ny, nn)
            step_cost = 1.0
            if use_esdf and c_val < clr_pref:
                pen = clr_pref - c_val
                step_cost += clr_weight * pen * pen
            g2 = g + step_cost
            if g2 < best_g.get(k2, math.inf):
                hh = h_of(nx, ny, th0 + nn * TURN)
                if hh == math.inf:
                    continue
                best_g[k2] = g2
                parent[k2] = (k, a)
                state[k2] = (nx, ny, nn)
                heapq.heappush(pq, (g2 + eps * hh, g2, k2))
        if verbose and expanded % 500000 == 0:
            print(f"  expanded {expanded}, f={f:.1f}, g={g}", flush=True)
    out = {"route": route.tolist(), "route_len": float(seg_len.sum()),
           "route_turn": float(turns.sum() + final_turn), "expanded": expanded}
    if goal_key is None:
        out["actions"] = None
        return out
    actions, poses = [], []
    k = goal_key
    while parent[k] is not None:
        pk, a = parent[k]
        actions.append(a)
        x, y, n = state[k]
        poses.append((x, y, th0 + n * TURN))
        k = pk
    actions.reverse()
    poses.reverse()
    out.update(actions=actions, poses=[tuple(start)] + poses, ticks=len(actions))
    return out


def micro_dock(clear: Clearance, start, goal, *, clr=0.085, pos_tol=0.006, yaw_tol=0.032,
               micro_res=0.005, eps=1.12, max_r=None, max_nodes=80_000):
    """Fast tube-free C99 5 mm Micro-A* docking for final approach (<= 0.45 m).

    Searches all 8 exact simulator actions (including reverse parallel-parking arcs) at 5 mm
    resolution without geodesic/tube construction, eliminating CHECKIN-noplan on tight goals.
    """
    if _ASTAR_LIB is None or not hasattr(_ASTAR_LIB, "micro_dock_c"):
        return None
    # Discrete heading lattice has step TURN = 0.06 rad: any yaw_tol < TURN/2 (0.03 rad)
    # is mathematically unreachable for some start headings th0. Enforce reachable floor!
    eff_yaw_tol = max(float(yaw_tol), 0.5 * TURN + 0.0015)
    x0, y0, th0 = (float(v) for v in start)
    gx, gy, gth = (float(v) for v in goal)
    dg0 = math.hypot(x0 - gx, y0 - gy)
    if dg0 > 0.45:
        return None
    if max_r is None:
        max_r = max(0.32, dg0 + 0.26)
    cdist = np.ascontiguousarray(clear.dist, dtype=np.float64)
    max_out = 512
    out_a = np.empty(max_out, dtype=np.int32)
    out_p = np.empty((max_out + 1, 3), dtype=np.float64)
    out_exp = ctypes.c_int32(0)
    plen = _ASTAR_LIB.micro_dock_c(
        cdist.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int32(clear.n), ctypes.c_double(clear.res),
        ctypes.c_double(x0), ctypes.c_double(y0), ctypes.c_double(th0),
        ctypes.c_double(gx), ctypes.c_double(gy), ctypes.c_double(gth),
        ctypes.c_double(clr), ctypes.c_double(pos_tol), ctypes.c_double(eff_yaw_tol),
        ctypes.c_double(micro_res), ctypes.c_double(eps), ctypes.c_double(max_r),
        ctypes.c_int32(int(max_nodes)),
        out_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int32(max_out),
        ctypes.byref(out_exp),
    )
    if plen < 0:
        return {"actions": None, "expanded": int(out_exp.value)}
    return {
        "actions": [int(v) for v in out_a[:plen]],
        "poses": [tuple(float(c) for c in row) for row in out_p[:plen + 1]],
        "ticks": int(plen),
        "expanded": int(out_exp.value),
    }
