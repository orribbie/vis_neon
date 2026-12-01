"""Sparse SE(2) Pose-Graph Optimizer (PGO) for global trajectory loop-closure refinement.

Instead of discarding everything after a trajectory's first drift/slip, PGO jointly optimizes
all trajectory poses x_i = (x_i, y_i, th_i) by minimizing weighted Huber residuals over:
  1. Consecutive relative odometry factors (i -> i+1) from tracked poses / DVO-SE2
  2. Anchor / prior factors pinning trusted frames (e.g., spawn or clean-prefix poses)
  3. Verified visual loop-closure factors (i -> j) from RootSIFT / DVO-SE2 alignment

Solved via damped sparse Gauss-Newton (Levenberg-Marquardt) with scipy.sparse.linalg.spsolve.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def se2_between(pi: np.ndarray, pj: np.ndarray) -> np.ndarray:
    """Relative SE(2) transform z_ij = pi^{-1} * pj = [fwd, lat, dth]."""
    dx = float(pj[0] - pi[0])
    dy = float(pj[1] - pi[1])
    c, s = math.cos(float(pi[2])), math.sin(float(pi[2]))
    return np.array([c * dx + s * dy, -s * dx + c * dy, _wrap(float(pj[2] - pi[2]))], dtype=float)


def se2_compose(pi: np.ndarray, zij: np.ndarray) -> np.ndarray:
    """Compose world pose pi with local delta zij = [fwd, lat, dth]."""
    c, s = math.cos(float(pi[2])), math.sin(float(pi[2]))
    return np.array([
        float(pi[0]) + c * float(zij[0]) - s * float(zij[1]),
        float(pi[1]) + s * float(zij[0]) + c * float(zij[1]),
        _wrap(float(pi[2]) + float(zij[2])),
    ], dtype=float)


def optimize_se2(
    init_poses: np.ndarray,
    edges: list[tuple[int, int, np.ndarray, np.ndarray]],
    priors: list[tuple[int, np.ndarray, np.ndarray]] | None = None,
    *,
    iters: int = 18,
    dcs_phi: float = 2.0,
    damping: float = 1e-3,
):
    """Optimize (N, 3) SE(2) poses via Dynamic Covariance Scaling (DCS) sparse Levenberg-Marquardt.

    DCS (Agarwal et al., ICRA 2013) scales each non-consecutive loop-closure edge's information
    by s = min(1, 2*phi / (phi + chi2))^2 so massive false loop closures automatically drop to
    ~0 weight while true loop closures pull at full quadratic strength. Uses vectorized COO
    sparse matrix assembly (~150x faster than lil_matrix).
    """
    poses = np.asarray(init_poses, dtype=float).copy()
    n = len(poses)
    if n == 0:
        return poses, {"init_cost": 0.0, "final_cost": 0.0, "n_edges": 0, "n_iters": 0}
    if not priors:
        priors = [(0, poses[0].copy(), np.array([1e6, 1e6, 1e6], dtype=float))]

    m = len(edges)
    ei = np.array([e[0] for e in edges], dtype=np.int32)
    ej = np.array([e[1] for e in edges], dtype=np.int32)
    ez = np.array([e[2] for e in edges], dtype=float)
    ew = np.array([e[3] for e in edges], dtype=float)
    is_lc = np.abs(ej - ei) > 1  # loop-closure edges get DCS; odometry edges get Cauchy on slips

    # Precompute static COO sparsity indices for all (i,j) 3x3 blocks + diagonal priors
    off3 = np.arange(3, dtype=np.int32)
    rr_blk = np.repeat(off3, 3)  # [0,0,0,1,1,1,2,2,2]
    cc_blk = np.tile(off3, 3)    # [0,1,2,0,1,2,0,1,2]
    si = (3 * ei)[:, None]
    sj = (3 * ej)[:, None]
    rows_edge = np.concatenate([
        (si + rr_blk[None, :]).ravel(),
        (si + rr_blk[None, :]).ravel(),
        (sj + rr_blk[None, :]).ravel(),
        (sj + rr_blk[None, :]).ravel(),
    ])
    cols_edge = np.concatenate([
        (si + cc_blk[None, :]).ravel(),
        (sj + cc_blk[None, :]).ravel(),
        (si + cc_blk[None, :]).ravel(),
        (sj + cc_blk[None, :]).ravel(),
    ])
    diag_idx = np.arange(3 * n, dtype=np.int32)

    lam = float(damping)
    init_cost = None
    last_cost = 0.0
    used_iters = 0

    for it in range(iters):
        used_iters = it + 1
        xi = poses[ei]
        xj = poses[ej]
        dx = xj[:, 0] - xi[:, 0]
        dy = xj[:, 1] - xi[:, 1]
        c = np.cos(xi[:, 2])
        s = np.sin(xi[:, 2])

        ex = c * dx + s * dy - ez[:, 0]
        ey = -s * dx + c * dy - ez[:, 1]
        eth = (xj[:, 2] - xi[:, 2] - ez[:, 2] + math.pi) % (2.0 * math.pi) - math.pi
        err = np.stack([ex, ey, eth], axis=1)  # (m, 3)

        chi2 = np.sum(ew * err * err, axis=1)
        # Graduated Non-Convexity (GNC-DCS): anneal phi from large -> dcs_phi so true loop
        # closures pull slipped loops shut first, then mutually inconsistent outliers collapse to 0!
        scale = np.ones(m, dtype=float)
        if np.any(is_lc):
            if it == 0:
                phi_lc = max(dcs_phi * 100.0, float(np.median(chi2[is_lc])) * 2.0)
            else:
                phi_lc = max(dcs_phi, phi_lc * 0.45)
            s_lc = np.minimum(1.0, (2.0 * phi_lc) / (phi_lc + chi2[is_lc]))
            scale[is_lc] = s_lc * s_lc
        if np.any(~is_lc) and it >= 2:
            # Cauchy down-weighting for rare odometry slips (> 6 cm / > 0.10 rad) once loop pulls
            e_odo = (ex[~is_lc] / 0.08) ** 2 + (ey[~is_lc] / 0.08) ** 2 + (eth[~is_lc] / 0.12) ** 2
            scale[~is_lc] = 1.0 / (1.0 + e_odo)

        W = ew * scale[:, None]  # (m, 3)
        cost = 0.5 * float(np.sum(W * err * err))

        # Vectorized Jacobians Ji, Jj of shape (m, 3, 3)
        Ji = np.zeros((m, 3, 3), dtype=float)
        Ji[:, 0, 0] = -c; Ji[:, 0, 1] = -s; Ji[:, 0, 2] = -s * dx + c * dy
        Ji[:, 1, 0] =  s; Ji[:, 1, 1] = -c; Ji[:, 1, 2] = -c * dx - s * dy
        Ji[:, 2, 2] = -1.0

        Jj = np.zeros((m, 3, 3), dtype=float)
        Jj[:, 0, 0] =  c; Jj[:, 0, 1] =  s
        Jj[:, 1, 0] = -s; Jj[:, 1, 1] =  c
        Jj[:, 2, 2] =  1.0

        JiT_W = np.transpose(Ji, (0, 2, 1)) * W[:, None, :]  # (m, 3, 3)
        JjT_W = np.transpose(Jj, (0, 2, 1)) * W[:, None, :]
        Hii = JiT_W @ Ji
        Hij = JiT_W @ Jj
        Hji = np.transpose(Hij, (0, 2, 1))
        Hjj = JjT_W @ Jj

        bi = np.einsum("mij,mj->mi", JiT_W, err)
        bj = np.einsum("mij,mj->mi", JjT_W, err)

        b = np.zeros(3 * n, dtype=float)
        np.add.at(b, si + off3[None, :], bi)
        np.add.at(b, sj + off3[None, :], bj)

        h_diag = np.full(3 * n, lam, dtype=float)
        for idx, p_ref, w_diag in priors:
            r = np.array([poses[idx, 0] - p_ref[0], poses[idx, 1] - p_ref[1],
                          _wrap(poses[idx, 2] - p_ref[2])], dtype=float)
            s0 = 3 * idx
            for k in range(3):
                wk = float(w_diag[k])
                h_diag[s0 + k] += wk
                b[s0 + k] += wk * r[k]
                cost += 0.5 * wk * r[k] * r[k]

        if init_cost is None:
            init_cost = cost
        last_cost = cost

        vals = np.concatenate([Hii.ravel(), Hij.ravel(), Hji.ravel(), Hjj.ravel(), h_diag])
        rows = np.concatenate([rows_edge, diag_idx])
        cols = np.concatenate([cols_edge, diag_idx])
        H = coo_matrix((vals, (rows, cols)), shape=(3 * n, 3 * n)).tocsc()

        dx_vec = spsolve(H, -b)
        if not np.all(np.isfinite(dx_vec)):
            lam *= 10.0
            continue
        dx_mat = dx_vec.reshape(n, 3)
        # Trust-region step clamp for smooth nonlinear convergence
        dx_mat[:, :2] = np.clip(dx_mat[:, :2], -0.4, 0.4)
        dx_mat[:, 2] = np.clip(dx_mat[:, 2], -0.4, 0.4)
        poses[:, 0] += dx_mat[:, 0]
        poses[:, 1] += dx_mat[:, 1]
        poses[:, 2] = (poses[:, 2] + dx_mat[:, 2] + math.pi) % (2.0 * math.pi) - math.pi
        if float(np.max(np.abs(dx_mat))) < 2e-4:
            break

    return poses, {
        "init_cost": float(init_cost or 0.0),
        "final_cost": float(last_cost),
        "n_edges": m,
        "n_iters": used_iters,
        "lc_weights": scale[is_lc].tolist() if np.any(is_lc) else [],
    }
