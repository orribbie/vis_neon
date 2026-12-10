"""Per-column wall edges from one BGR frame.

Above the walls the sky is pure white; the floor is a white/light-blue checkerboard
(rendered BGR (232,232,232) and (218,181,157), and blends of the two at checker
edges). For each pixel column we find the first non-sky row from the top (wall top
edge) and the first non-floor row from the bottom (wall bottom edge), and convert
each to a depth with the calibrated wall/camera heights.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import geometry as G

FLOOR_A = np.array([232.0, 232.0, 232.0], dtype=np.float32)
FLOOR_B = np.array([218.0, 181.0, 157.0], dtype=np.float32)
_DV = (FLOOR_B - FLOOR_A).astype(np.float32)
_DV2 = np.float32(float(_DV @ _DV))
_INV_DV2 = np.float32(1.0 / float(_DV2))
_FA0, _FA1, _FA2 = float(FLOOR_A[0]), float(FLOOR_A[1]), float(FLOOR_A[2])
_DV0, _DV1, _DV2C = float(_DV[0]), float(_DV[1]), float(_DV[2])
# Calibrated edge constants: top = CY - TOP_K/depth, bottom = CY + BOT_K/depth.
TOP_K = G.FX * G.WALL_ABOVE
BOT_K = G.FX * G.CAM_ABOVE_FLOOR


@dataclass
class Scan:
    top: np.ndarray        # row of the first non-sky pixel (nan: no wall)
    bottom: np.ndarray     # row just below the lowest non-floor pixel (nan: off-screen/none)
    depth: np.ndarray      # fused depth estimate per column (nan: invalid)
    weight: np.ndarray     # 0..1 confidence per column


def floor_mask(img: np.ndarray, tol: float = 9.0) -> np.ndarray:
    b = img[:, :, 0].astype(np.float32)
    g = img[:, :, 1].astype(np.float32)
    r = img[:, :, 2].astype(np.float32)
    db = b - _FA0
    dg = g - _FA1
    dr = r - _FA2
    t = (db * _DV0 + dg * _DV1 + dr * _DV2C) * _INV_DV2
    np.clip(t, 0.0, 1.0, out=t)
    eb = np.abs(db - t * _DV0)
    eg = np.abs(dg - t * _DV1)
    er = np.abs(dr - t * _DV2C)
    return (eb <= tol) & (eg <= tol) & (er <= tol)


def sky_mask(img: np.ndarray, thresh: int = 244) -> np.ndarray:
    return (img[:, :, 0] >= thresh) & (img[:, :, 1] >= thresh) & (img[:, :, 2] >= thresh)


# The four goal photos are rendered from a lower camera (same focal length and walls).
TARGET_TOP_K = 13.00
TARGET_BOT_K = 14.89


def extract(img: np.ndarray, top_k: float = None, bot_k: float = None) -> Scan:
    h, w = img.shape[:2]
    # Sky only exists above the horizon (top < CY - 0.5) and floor only below (bottom > CY + 0.5);
    # keep 3-row padding past CY so the 3-pixel run filter is bit-identical to full-frame scanning.
    cy_i = int(round(G.CY))
    top_end = min(h, cy_i + 3)
    bot_start = max(0, cy_i - 3)

    sky = sky_mask(img[:top_end])
    # A column's top edge: first row that is not sky, requiring a short non-sky run so
    # that isolated JPEG specks do not end the sky early.
    nonsky = ~sky
    run = nonsky.copy()
    run[:-2] &= nonsky[1:-1] & nonsky[2:]
    top = np.argmax(run, axis=0).astype(np.float64)
    top[~run.any(axis=0)] = np.nan
    top[top <= 0] = np.nan          # wall reaches the image top: too close to measure

    floor = floor_mask(img[bot_start:])
    nonfloor = ~floor
    nf = nonfloor[::-1]
    nrun = nf.copy()
    nrun[:-2] &= nf[1:-1] & nf[2:]
    first = np.argmax(nrun, axis=0)
    bottom = (h - first).astype(np.float64)       # row just below the wall
    bottom[~nrun.any(axis=0)] = np.nan
    bottom[first == 0] = np.nan                   # wall reaches the image bottom
    top_k = TOP_K if top_k is None else top_k
    bot_k = BOT_K if bot_k is None else bot_k
    d_top = top_k / np.maximum(G.CY - top, 1e-6)
    d_top[~np.isfinite(top) | (top >= G.CY - 0.5)] = np.nan
    d_bot = bot_k / np.maximum(bottom - G.CY, 1e-6)
    d_bot[~np.isfinite(bottom) | (bottom <= G.CY + 0.5)] = np.nan
    depth = np.full(w, np.nan)
    weight = np.zeros(w)
    both = np.isfinite(d_top) & np.isfinite(d_bot)
    agree = both & (np.abs(d_top - d_bot) <= 0.08 * np.minimum(d_top, d_bot) + 0.01)
    depth[agree] = d_bot[agree]
    weight[agree] = 1.0
    only_top = np.isfinite(d_top) & ~np.isfinite(d_bot) & (d_top < 0.25 * top_k / TOP_K)
    depth[only_top] = d_top[only_top]
    weight[only_top] = 0.7
    return Scan(top=top, bottom=bottom, depth=depth, weight=weight)


# Exact pin-hole edge constants for unbiased 50%-alpha subpixel boundary crossing
# (0.300 m total wall height; live: 0.090 m above / 0.210 m below; target: 0.140 / 0.160 m).
SUBPIX_TOP_K = 92.0 * 0.090          # 8.28
SUBPIX_BOT_K = 92.0 * 0.210          # 19.32
SUBPIX_TARGET_TOP_K = 92.0 * 0.140   # 12.88
SUBPIX_TARGET_BOT_K = 92.0 * 0.160   # 14.72
SUBPIX_DZ = 0.050                    # goal camera sits 0.050 m lower than live camera

_TOP_OFFS = np.array([-1, 0, 1, 2], dtype=np.int32)
_BOT_OFFS = np.array([-3, -2, -1, 0, 1], dtype=np.int32)


def extract_subpixel(img: np.ndarray, top_k: float = SUBPIX_TOP_K,
                     bot_k: float = SUBPIX_BOT_K) -> Scan:
    """Vectorized 50%-alpha subpixel wall edge extractor (eliminates outer-halo bias).

    Locates the 0.5 linear midpoint crossing between pure white sky and interior wall color
    at the top edge, and between interior wall color and the clamped checkerboard floor
    segment (FLOOR_A..FLOOR_B) at the bottom edge, in pixel-edge coordinates where row r
    has center r + 0.5. Uses the combined-height depth (top_k + bot_k) / (bot_sp - top_sp)
    when both interior boundaries are valid and mutually consistent.
    """
    if img is None or img.size == 0:
        empty = np.full(G.WIDTH, np.nan, dtype=np.float64)
        return Scan(top=empty.copy(), bottom=empty.copy(), depth=empty.copy(),
                    weight=np.zeros(G.WIDTH, dtype=np.float64))
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    h, w = img.shape[:2]
    sc = extract(img, top_k, bot_k)
    if h < 8 or w < 1:
        return sc

    cy = float(G.CY)
    top_sp = np.full(w, np.nan, dtype=np.float64)
    bot_sp = np.full(w, np.nan, dtype=np.float64)

    # Top sky -> wall 50%-alpha crossing across rows [r0 - 1 .. r0 + 2]
    mt = np.isfinite(sc.top) & (sc.top >= 2.0) & (sc.top <= min(cy - 2.0, float(h - 3)))
    if mt.any():
        ut = np.nonzero(mt)[0]
        r0 = sc.top[ut].astype(np.int32)
        sb_u = sc.bottom[ut]
        bot_lim = np.where(np.isfinite(sb_u), np.nan_to_num(sb_u, nan=float(h)), float(h)).astype(np.int32) - 1
        r_ref = np.maximum(r0, np.minimum(r0 + 2, bot_lim))
        diff_sw = img[r_ref, ut].astype(np.float32) - np.float32(255.0)
        d2 = (diff_sw * diff_sw).sum(axis=1)
        good = d2 > np.float32(625.0)
        if good.any():
            ut, r0, diff_sw, d2 = ut[good], r0[good], diff_sw[good], d2[good]
            rows = r0[:, None] + _TOP_OFFS[None, :]
            pix = img[rows, ut[:, None]].astype(np.float32) - np.float32(255.0)
            alphas = (pix * diff_sw[:, None, :]).sum(axis=2) / d2[:, None]
            a0 = alphas[:, :-1]
            da = alphas[:, 1:] - a0
            cross = (a0 <= 0.5) & (alphas[:, 1:] >= 0.5) & (da > 0.05)
            has = cross.any(axis=1)
            if has.any():
                ni = np.nonzero(has)[0]
                ii = np.argmax(cross[ni], axis=1)
                frac = (0.5 - a0[ni, ii]) / da[ni, ii]
                top_sp[ut[ni]] = (r0[ni] - 1 + ii).astype(np.float64) + 0.5 + frac

    # Bottom wall -> floor 50%-alpha crossing across rows [r1 - 3 .. r1 + 1]
    mb = np.isfinite(sc.bottom) & (sc.bottom >= max(cy + 2.0, 3.0)) & (sc.bottom <= float(h - 3))
    if mb.any():
        ub = np.nonzero(mb)[0]
        r1 = sc.bottom[ub].astype(np.int32)
        f_raw = img[r1 + 1, ub].astype(np.float32)
        t_fl = ((f_raw - FLOOR_A) * _DV).sum(axis=1) * _INV_DV2
        np.clip(t_fl, 0.0, 1.0, out=t_fl)
        f_ref = FLOOR_A + t_fl[:, None] * _DV
        st_u = sc.top[ub]
        top_lim = np.where(np.isfinite(st_u), np.nan_to_num(st_u, nan=0.0), 0.0).astype(np.int32)
        r_ref = np.minimum(r1 - 1, np.maximum(r1 - 3, top_lim))
        w_ref = img[r_ref, ub].astype(np.float32)
        diff_wf = f_ref - w_ref
        d2 = (diff_wf * diff_wf).sum(axis=1)
        good = d2 > np.float32(625.0)
        if good.any():
            ub, r1, w_ref, diff_wf, d2 = ub[good], r1[good], w_ref[good], diff_wf[good], d2[good]
            rows = r1[:, None] + _BOT_OFFS[None, :]
            pix = img[rows, ub[:, None]].astype(np.float32) - w_ref[:, None, :]
            alphas = (pix * diff_wf[:, None, :]).sum(axis=2) / d2[:, None]
            a0 = alphas[:, :-1]
            da = alphas[:, 1:] - a0
            cross = (a0 <= 0.5) & (alphas[:, 1:] >= 0.5) & (da > 0.05)
            has = cross.any(axis=1)
            if has.any():
                ni = np.nonzero(has)[0]
                ii = np.argmax(cross[ni], axis=1)
                frac = (0.5 - a0[ni, ii]) / da[ni, ii]
                bot_sp[ub[ni]] = (r1[ni] - 3 + ii).astype(np.float64) + 0.5 + frac

    d_top = top_k / np.maximum(cy - top_sp, 1e-6)
    d_top[~np.isfinite(top_sp) | (top_sp >= cy - 0.5)] = np.nan
    d_bot = bot_k / np.maximum(bot_sp - cy, 1e-6)
    d_bot[~np.isfinite(bot_sp) | (bot_sp <= cy + 0.5)] = np.nan

    depth = np.full(w, np.nan, dtype=np.float64)
    weight = np.zeros(w, dtype=np.float64)
    both = np.isfinite(d_top) & np.isfinite(d_bot)
    agree = both & (np.abs(d_top - d_bot) <= 0.06 * np.minimum(d_top, d_bot) + 0.008)
    depth[agree] = (top_k + bot_k) / (bot_sp[agree] - top_sp[agree])
    weight[agree] = 1.0

    bot_clipped = ~np.isfinite(sc.bottom) | (sc.bottom > float(h - 3))
    only_top = np.isfinite(d_top) & ~np.isfinite(d_bot) & bot_clipped & (d_top < 0.28 * top_k / SUBPIX_TOP_K)
    depth[only_top] = d_top[only_top]
    weight[only_top] = 0.7

    top_clipped = ~np.isfinite(sc.top) | (sc.top < 2.0)
    only_bot = np.isfinite(d_bot) & ~np.isfinite(d_top) & top_clipped
    depth[only_bot] = d_bot[only_bot]
    weight[only_bot] = 0.7

    # Sparse safety fallback (e.g. near-white synthetic wall lacking a 0.5-alpha bracket)
    if int((weight > 0).sum()) < 40:
        miss = ~np.isfinite(depth) & np.isfinite(sc.depth)
        if miss.any():
            idx_m = np.nonzero(miss)[0]
            rt = sc.top[idx_m] + 0.45
            rb = sc.bottom[idx_m] - 0.45
            dt2 = top_k / np.maximum(cy - rt, 1e-6)
            dt2[~np.isfinite(rt) | (rt >= cy - 0.5)] = np.nan
            db2 = bot_k / np.maximum(rb - cy, 1e-6)
            db2[~np.isfinite(rb) | (rb <= cy + 0.5)] = np.nan
            use_b = np.isfinite(db2) & np.isfinite(dt2) & (sc.weight[idx_m] >= 1.0)
            depth[idx_m[use_b]] = (top_k + bot_k) / (rb[use_b] - rt[use_b])
            weight[idx_m[use_b]] = 0.5
            use_t = ~use_b & np.isfinite(dt2)
            depth[idx_m[use_t]] = dt2[use_t]
            weight[idx_m[use_t]] = 0.4

    return Scan(top=top_sp, bottom=bot_sp, depth=depth, weight=weight)
