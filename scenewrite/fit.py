"""Experimental fixed-size, axis-aligned box fitting in a metric world frame."""

from itertools import product

import numpy as np

_CORNERS = np.array(list(product((-0.5, 0.5), repeat=3)))
_GRID = np.array(list(product(range(-5, 6), repeat=2)))


def _bounds(masks):
    rectangles = []
    for mask in masks:
        rows, cols = np.nonzero(mask)
        if len(rows) < 4:
            raise ValueError("Provide a visible part mask in each working view")
        rectangles.append([cols.min() - 0.5, rows.min() - 0.5, cols.max() + 0.5, rows.max() + 0.5])
    return np.array(rectangles)


def _image_loss(boxes, offsets, K, poses, measured, shape):
    """Truncated silhouette extent errors converted approximately to metres."""
    h, w = shape
    losses = []
    for C, observed in zip(poses, measured, strict=True):
        world = boxes[:, None, :] + offsets
        rays = (world - C[:3, 3]) @ C[:3, :3]
        depth = rays[:, :, 2:3]
        uv = (rays @ K.T)[:, :, :2] / np.maximum(0.001, depth)
        rect = np.column_stack([uv.min(1), uv.max(1)])
        clipped = np.clip(rect, -0.5, [w - 0.5, h - 0.5, w - 0.5, h - 0.5])
        error = np.abs(clipped - observed) / np.tile([K[0, 0], K[1, 1]], 2)
        loss = np.minimum(error * depth.mean(1), 0.16).mean(1)
        losses.append(np.where(depth.min((1, 2)) > 0.001, loss, np.inf))
    return np.mean(losses, axis=0)


def _scan_loss(boxes, half, points):
    # Signed distance to the nearest surface, including points inside the box.
    total = np.zeros(len(boxes))
    for i in range(0, len(points), 256):
        d = np.abs(boxes[:, None, :] - points[None, i : i + 256, :]) - half
        distance = np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0)
        total += np.minimum(np.abs(distance), 0.05).sum(1)
    return total / len(points)


def mask_support(points, masks, K, c2w):
    """Fraction of in-frame scan returns inside the proposed mask per view."""
    fractions = []
    for C, mask in zip(c2w, masks, strict=True):
        h, w = mask.shape
        uvz = (points - C[:3, 3]) @ C[:3, :3] @ K.T
        visible = uvz[uvz[:, 2] > 0.001]
        x, y = np.rint(visible[:, :2] / visible[:, 2:]).astype(int).T
        use = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        if use.sum() < 10:
            raise ValueError("Too few in-frame scan points to check this mask")
        fractions.append(float(mask[y[use], x[use]].mean()))
    return fractions


def fit_xy(center, size, *, points=None, masks=None, K=None, c2w=None):
    """Return a new XYZ centre. Supply part-specific XYZ and/or working boolean masks.

    Keep Z, orientation, full dimensions, camera intrinsics and extrinsics fixed.
    Search up to 25 cm per horizontal axis. Input selection and acceptance are external.
    """
    center = np.asarray(center, dtype=float)
    size = np.asarray(size, dtype=float)
    if (
        center.shape != (3,)
        or size.shape != (3,)
        or not np.isfinite([center, size]).all()
        or np.any(size <= 0)
    ):
        raise ValueError("Expected finite XYZ centre and three positive dimensions")
    if points is None and masks is None:
        raise ValueError("No observations")
    if points is not None:
        points = np.asarray(points, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not len(points)
            or not np.isfinite(points).all()
        ):
            raise ValueError("Expected finite part-specific XYZ points")
    if masks is not None:
        masks = np.asarray(masks)
        K = np.asarray(K, dtype=float)
        c2w = np.asarray(c2w, dtype=float)
        if (
            masks.ndim != 3
            or not len(masks)
            or masks.dtype != bool
            or K.shape != (3, 3)
            or c2w.shape != (len(masks), 4, 4)
            or not np.isfinite(K).all()
            or not np.isfinite(c2w).all()
            or min(K[0, 0], K[1, 1]) <= 0
        ):
            raise ValueError("Expected N boolean masks, one K and N calibrated poses")
        measured = _bounds(masks)
        if points is not None:
            support = mask_support(points, masks, K, c2w)
            if np.median(support) < 0.5:
                raise ValueError(
                    f"Check part association and camera calibration. Mask support {support}"
                )
    best = center.copy()
    for step in (0.05, 0.01, 0.002):
        trials = np.tile(best, (len(_GRID), 1))
        trials[:, :2] = np.clip(best[:2] + step * _GRID, center[:2] - 0.25, center[:2] + 0.25)
        cost = np.zeros(len(trials))
        if points is not None:
            cost += _scan_loss(trials, size / 2, points)
        if masks is not None:
            cost += 0.25 * _image_loss(trials, _CORNERS * size, K, c2w, measured, masks.shape[1:])
        if not np.isfinite(cost).any():
            raise ValueError("The search region crosses the camera plane")
        # Prefer the smallest displacement when the observations cannot constrain an axis.
        cost += 1e-8 * np.linalg.norm(trials - center, axis=1)
        best = trials[np.argmin(cost)]
    return best.copy()
