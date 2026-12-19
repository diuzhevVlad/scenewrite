"""Shared pinhole path contract used in core Python, Blender and the gsplat profile."""

import numpy as np


def load(path):
    with np.load(path) as a:
        poses, f = a["c2w"], a["focal"]
    if (
        poses.ndim != 3
        or f.ndim != 1
        or not len(poses)
        or poses.shape != (len(f), 4, 4)
        or not np.isfinite(poses).all()
        or not np.isfinite(f).all()
        or (f <= 0).any()
    ):
        raise ValueError(f"Invalid cameras in {path}")
    r = poses[:, :3, :3]
    if not (
        np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-5)
        and np.allclose(np.linalg.det(r), 1)
        and np.allclose(poses[:, 3], [0, 0, 0, 1])
    ):
        raise ValueError("Expected rigid OpenCV poses")
    return poses, f
