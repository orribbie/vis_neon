"""Camera and maze geometry shared by mapping, localization and planning.

The simulator's 31x31 character grid (``#`` wall, ``.`` free) maps index i to
coordinate 0.2*i. Walls are rendered as thin slabs through ``#`` cells (see
wall_boxes), so the free corridors between wall lines are ~0.4 m wide. The
camera is at the robot's pose point; the robot collides at ~0.06 m from a wall.
"""
from __future__ import annotations

import numpy as np

CELL = 0.2
ROOM = 0.4
FX = 92.0
CX = 160.0
CY = 120.0
WIDTH = 320
HEIGHT = 240
WALL_HALF = 0.002          # half thickness of wall slabs (calibrated)
WALL_ABOVE = 0.0910        # wall top above the camera, metres
CAM_ABOVE_FLOOR = 0.211    # camera height above the floor, metres
ROBOT_RADIUS = 0.06
FAR = 5.0

COLS = np.arange(WIDTH, dtype=np.float64)
SLOPE = -(COLS + 0.5 - CX) / FX     # left offset per metre of depth, per column


def cell_stubs(o: np.ndarray, r: int, c: int):
    """Rendered stubs (E, W, N, S) of a ``#`` cell given the bool grid ``o``.

    Calibrated against the renderer: a 0.1 m stub toward every ``#`` 4-neighbour; with
    exactly one neighbour the stub also extends straight through; an isolated cell is a
    0.2 m slab along x."""
    R, C = o.shape
    e = c + 1 < C and o[r, c + 1]
    w_ = c > 0 and o[r, c - 1]
    n = r + 1 < R and o[r + 1, c]
    s_ = r > 0 and o[r - 1, c]
    k = int(e) + int(w_) + int(n) + int(s_)
    if k == 0:
        return True, True, False, False
    if k == 1:
        hz = bool(e or w_)
        return hz, hz, not hz, not hz
    return bool(e), bool(w_), bool(n), bool(s_)


def wall_boxes(occ: np.ndarray, half: float = WALL_HALF) -> np.ndarray:
    """Axis-aligned boxes (xmin, ymin, xmax, ymax) for the thin walls of a 31-grid.

    Every ``#`` cell at (0.2c, 0.2r) renders the stubs given by cell_stubs. ``occ`` may
    be float evidence (> 0.5 = wall)."""
    o = np.asarray(occ) > 0.5
    h = CELL / 2
    boxes = []
    for r, c in zip(*np.nonzero(o)):
        x, y = CELL * c, CELL * r
        e, w_, n, s_ = cell_stubs(o, r, c)
        if e and w_:
            boxes.append((x - h, y - half, x + h, y + half))
        elif e:
            boxes.append((x, y - half, x + h, y + half))
        elif w_:
            boxes.append((x - h, y - half, x, y + half))
        if n and s_:
            boxes.append((x - half, y - h, x + half, y + h))
        elif n:
            boxes.append((x - half, y, x + half, y + h))
        elif s_:
            boxes.append((x - half, y - h, x + half, y))
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


def raycast_boxes(boxes: np.ndarray, pose, slopes: np.ndarray = SLOPE, max_depth: float = FAR):
    """Depth along the optical axis of the first box hit per column (slab method)."""
    x, y, th = pose
    c, s = np.cos(th), np.sin(th)
    dx = (c - slopes * s)[:, None]
    dy = (s + slopes * c)[:, None]
    if len(boxes) == 0:
        return np.full(slopes.shape, max_depth), np.full(slopes.shape, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_x = 1.0 / dx
        inv_y = 1.0 / dy
        t1 = (boxes[None, :, 0] - x) * inv_x
        t2 = (boxes[None, :, 2] - x) * inv_x
        t3 = (boxes[None, :, 1] - y) * inv_y
        t4 = (boxes[None, :, 3] - y) * inv_y
    tmin = np.maximum(np.minimum(t1, t2), np.minimum(t3, t4))
    tmax = np.minimum(np.maximum(t1, t2), np.maximum(t3, t4))
    hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 1e-6)
    t = np.where(hit, tmin, np.inf)
    idx = np.argmin(t, axis=1)
    depth = t[np.arange(len(slopes)), idx]
    idx = np.where(np.isfinite(depth) & (depth < max_depth), idx, -1)
    depth = np.minimum(depth, max_depth)
    return depth, idx


def top_row(depth):
    return CY - FX * WALL_ABOVE / depth


def bottom_row(depth):
    return CY + FX * CAM_ABOVE_FLOOR / depth


def depth_from_top(row):
    return FX * WALL_ABOVE / np.maximum(CY - row, 1e-6)


def depth_from_bottom(row):
    return FX * CAM_ABOVE_FLOOR / np.maximum(row - CY, 1e-6)


def grid_xy(r, c):
    return CELL * c, CELL * r


def xy_to_room(x, y):
    """15x15 room index (i, j) containing a point."""
    return int(np.floor(y / ROOM)), int(np.floor(x / ROOM))


def room_center(i, j):
    return ROOM * j + CELL, ROOM * i + CELL
