"""Image-only planar localization using the uniform-height wall silhouette.

Coordinates are (right, forward). ``estimate_pose(ref, query)`` returns the
query camera pose in the reference frame: ref.xy = R(yaw) @ query.xy + t.
Positive yaw turns forward toward left. No simulator state is used here.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FeatureSet:
    pixels: np.ndarray
    xy: np.ndarray
    descriptors: np.ndarray
    sigma: np.ndarray
    camera_matrix: np.ndarray
    height_above_camera: float = 0.092

    def __len__(self) -> int:
        return len(self.xy)


def wall_top(image: np.ndarray, camera_matrix: np.ndarray | None = None) -> np.ndarray:
    """Subpixel upper wall boundary; NaN where sky or a clean edge is absent.

    White sky is a property of the supplied renderer. The small robust line
    fit smooths raster stair steps without mixing depths across wall corners.
    """
    h, w = image.shape[:2]
    cy = float(camera_matrix[1, 2]) if camera_matrix is not None else h / 2
    brightness = np.min(image, axis=2) if image.ndim == 3 else image
    dark = brightness[: max(1, int(cy) - 2)] < 227
    first = np.argmax(dark, axis=0)
    valid = dark.any(axis=0) & (first >= 2)
    raw = first.astype(np.float64) - 0.5
    raw[~valid] = np.nan
    # A truly white texel at the edge can give an isolated late detection.
    padded = np.pad(raw, 2, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 5)
    with np.errstate(invalid="ignore"):
        clean = np.sort(np.where(np.isfinite(windows), windows, np.inf), axis=1)[:, 2]
    clean[~np.isfinite(clean)] = np.nan
    result = np.full(w, np.nan)
    offsets = np.arange(-5, 6, dtype=float)
    for x in range(5, w - 5):
        y = clean[x - 5 : x + 6]
        ok = np.isfinite(y)
        if ok.sum() < 9 or not valid[x]:
            continue
        # Sharp depth jumps denote an occlusion boundary, not one wall plane.
        if np.max(np.abs(np.diff(y[ok]))) > 3.5:
            continue
        a, b = np.polyfit(offsets[ok], y[ok], 1)
        residual = np.abs(y[ok] - (a * offsets[ok] + b))
        if np.median(residual) > 0.8 or np.max(residual) > 2.0:
            continue
        result[x] = b
    return result.astype(np.float32)


def extract_features(
    image: np.ndarray, camera_matrix: np.ndarray | None = None, height_above_camera: float = 0.092
) -> FeatureSet:
    """Extract RootSIFT features with metric wall positions inferred from sky.

    The configurable height is the wall top height above the camera, in metres.
    The 0.092 m default is calibrated from known offline renderer translations
    with the published 92-pixel intrinsics. An incorrect height scales all
    translations equally while leaving rotations unchanged.
    """
    if height_above_camera <= 0:
        raise ValueError("height_above_camera must be positive")
    h, w = image.shape[:2]
    if camera_matrix is None:
        camera_matrix = np.array(
            [[92.0 * w / 320, 0, w / 2], [0, 92.0 * h / 240, h / 2], [0, 0, 1]]
        )
    k = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    empty = FeatureSet(
        np.empty((0, 2), np.float32),
        np.empty((0, 2), np.float32),
        np.empty((0, 128), np.float32),
        np.empty(0, np.float32),
        k,
        height_above_camera,
    )
    top = wall_top(image, k)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    y = np.arange(h)[:, None]
    mask = (
        (y > top[None, :] + 3) & (y < 2 * k[1, 2] - top[None, :] - 3) & np.isfinite(top)[None, :]
    ).astype(np.uint8) * 255
    sift = cv2.SIFT_create(nfeatures=900, contrastThreshold=0.015, edgeThreshold=12)
    keypoints, desc = sift.detectAndCompute(gray, mask)
    if desc is None:
        return empty
    pixels = np.array([p.pt for p in keypoints], dtype=np.float32)
    u = pixels[:, 0]
    columns = np.clip(np.rint(u).astype(int), 0, w - 1)
    # Interpolate an inverse-depth boundary, while avoiding undefined neighbors.
    lo = np.floor(u).astype(int)
    hi = np.minimum(lo + 1, w - 1)
    edge = top[lo] * (1 - (u - lo)) + top[hi] * (u - lo)
    denom = k[1, 2] - edge
    depth = height_above_camera * k[1, 1] / denom
    keep = (
        np.isfinite(depth)
        & (denom >= 6)
        & (depth >= 0.035)
        & (depth <= 1.6)
        & np.isfinite(top[columns])
    )
    if not keep.any():
        return empty
    pixels, depth, desc = pixels[keep], depth[keep], desc[keep]
    right = (pixels[:, 0] - k[0, 2]) * depth / k[0, 0]
    xy = np.column_stack((right, depth)).astype(np.float32)
    # Includes silhouette quantization and about half a pixel of keypoint noise.
    sigma = np.sqrt(
        (0.65 * depth**2 / (height_above_camera * k[1, 1])) ** 2 + (0.5 * depth / k[0, 0]) ** 2
    ).astype(np.float32)
    desc = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-12))
    return FeatureSet(pixels, xy, desc.astype(np.float32), sigma, k, height_above_camera)


def _fit(query: np.ndarray, reference: np.ndarray, weights: np.ndarray | None = None):
    if weights is None:
        weights = np.ones(len(query))
    weights = weights / weights.sum()
    q = (query * weights[:, None]).sum(axis=0)
    r = (reference * weights[:, None]).sum(axis=0)
    u, _, vt = np.linalg.svd(((query - q) * weights[:, None]).T @ (reference - r))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    translation = r - rotation @ q
    return rotation, translation


def estimate_pose(reference: FeatureSet, query: FeatureSet) -> dict | None:
    """Robustly fit the rigid query-to-reference camera transform.

    Returns ``pose`` [right, forward, yaw], ``inliers`` count, RMS metric
    ``error``, all mutual ratio-test ``matches`` (reference, query indices),
    ``inlier_mask``, and ``scale`` as a diagnostic. Returns None when evidence
    cannot constrain a rigid transform or contradicts a common metric scale.
    """
    if len(reference) < 6 or len(query) < 6:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(query.descriptors, reference.descriptors, k=2)
    backward = matcher.match(reference.descriptors, query.descriptors)
    back = {m.queryIdx: m.trainIdx for m in backward}
    accepted = [
        a
        for pair in forward
        if len(pair) == 2
        for a, b in [pair]
        if a.distance < 0.77 * b.distance and back.get(a.trainIdx) == a.queryIdx
    ]
    if len(accepted) < 6:
        return None
    matches = np.array([(m.trainIdx, m.queryIdx) for m in accepted], dtype=np.int32)
    ref = reference.xy[matches[:, 0]].astype(np.float64)
    qry = query.xy[matches[:, 1]].astype(np.float64)
    sigma = np.sqrt(reference.sigma[matches[:, 0]] ** 2 + query.sigma[matches[:, 1]] ** 2)
    threshold = np.clip(3 * sigma + 0.0025, 0.007, 0.045)
    weights = 1 / np.maximum(sigma, 0.003) ** 2
    n = len(matches)
    rng = np.random.default_rng(42)
    best_mask, best_score = None, -1.0
    # Batched two-point hypotheses keep localization inexpensive and repeatable.
    for _ in range(min(300, max(80, 4 * n))):
        i, j = rng.choice(n, 2, replace=False)
        dq, dr = qry[j] - qry[i], ref[j] - ref[i]
        lq, lr = np.linalg.norm(dq), np.linalg.norm(dr)
        if min(lq, lr) < 0.025 or abs(lq - lr) > threshold[i] + threshold[j]:
            continue
        angle = np.arctan2(dr[1], dr[0]) - np.arctan2(dq[1], dq[0])
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        translation = ((ref[i] - rotation @ qry[i]) + (ref[j] - rotation @ qry[j])) / 2
        residual = np.linalg.norm(qry @ rotation.T + translation - ref, axis=1)
        mask = residual < threshold
        score = float(np.maximum(0, 1 - (residual / threshold) ** 2).sum())
        if mask.sum() >= 6 and score > best_score:
            best_score, best_mask = score, mask
    if best_mask is None:
        return None
    for _ in range(3):
        rotation, translation = _fit(qry[best_mask], ref[best_mask], weights[best_mask])
        residual = np.linalg.norm(qry @ rotation.T + translation - ref, axis=1)
        mask = residual < threshold
        if mask.sum() < 6:
            return None
        best_mask = mask
    count = int(best_mask.sum())
    if count < max(6, int(0.22 * n)):
        return None
    # Disallow a few coincident keypoints from pretending to constrain rotation.
    spread = np.linalg.norm(np.std(qry[best_mask], axis=0))
    if spread < 0.018:
        return None
    q0 = qry[best_mask] - np.mean(qry[best_mask], axis=0)
    r0 = ref[best_mask] - np.mean(ref[best_mask], axis=0)
    scale = float(np.sum((q0 @ rotation.T) * r0) / max(np.sum(q0 * q0), 1e-12))
    if not 0.84 <= scale <= 1.19:
        return None
    yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    return {
        "pose": np.array([*translation, yaw]),
        "inliers": count,
        "error": float(np.sqrt(np.mean(residual[best_mask] ** 2))),
        "matches": matches,
        "inlier_mask": best_mask,
        "scale": scale,
    }


def wall_scan(
    image: np.ndarray, camera_matrix: np.ndarray | None = None, height_above_camera: float = 0.092
) -> np.ndarray:
    """Visible wall surface points in local (right, forward), in column order.

    Missing silhouette means unknown range, never free space. Boundaries with
    a wall reaching the top of the image are deliberately omitted as unknown.
    """
    h, w = image.shape[:2]
    if camera_matrix is None:
        camera_matrix = np.array(
            [[92.0 * w / 320, 0, w / 2], [0, 92.0 * h / 240, h / 2], [0, 0, 1]]
        )
    k = np.asarray(camera_matrix, dtype=float).reshape(3, 3)
    top = wall_top(image, k)
    # Feature extraction rejects corners because they do not fit one wall plane.
    # For collision sensing a visible corner still provides a conservative range.
    # Keep genuinely clipped or absent skyline columns unknown.
    brightness = np.min(image, axis=2) if image.ndim == 3 else image
    dark = brightness[: max(1, int(k[1, 2]) - 2)] < 227
    first = np.argmax(dark, axis=0).astype(float)
    raw_valid = dark.any(axis=0) & (first >= 2)
    raw = np.where(raw_valid, first - 0.5, np.inf)
    neighbors = np.lib.stride_tricks.sliding_window_view(np.pad(raw, 2, mode="edge"), 5)
    conservative = np.min(neighbors, axis=1)
    fill = ~np.isfinite(top) & raw_valid & np.isfinite(conservative)
    top[fill] = conservative[fill]
    denom = k[1, 2] - top
    z = height_above_camera * k[1, 1] / denom
    valid = np.isfinite(z) & (denom >= 4) & (z >= 0.035) & (z <= 2.5)
    x = (np.arange(w)[valid] - k[0, 2]) * z[valid] / k[0, 0]
    return np.column_stack((x, z[valid])).astype(np.float32)
