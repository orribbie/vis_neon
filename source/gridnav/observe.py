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
