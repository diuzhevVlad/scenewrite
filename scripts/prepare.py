"""Export registered OpenCV cameras, with explicit view roles, from a local capture."""
import argparse
import json
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare(root):
    w, h = json.loads((root / "config.json").read_text())["size"]
    require(all(type(i) is int and i > 0 for i in (w, h)), "Invalid resolution")
    with np.load(root / "poses.npz", allow_pickle=False) as data:
        K, poses, times, frames, hold = (data[k] for k in ("K", "c2w", "time", "frame", "hold"))
    n = len(times)
    require(n and times.shape == frames.shape == hold.shape == (n,), "Inconsistent frame metadata")
    require(np.isfinite(times).all() and (np.diff(times) > 0).all(), "Timestamps must increase")
    require(frames.dtype.kind in "iu" and len(np.unique(frames)) == n, "Need unique integer frame IDs")
    require(hold.dtype.kind in "iu" and (hold >= 0).all() and (hold == 0).any(), "Invalid split")
    require(K.shape == (3, 3) and np.isfinite(K).all() and min(K[0, 0], K[1, 1]) > 0
            and np.allclose(K[2], [0, 0, 1]) and np.allclose([K[0, 1], K[1, 0]], 0),
            "Expected one rectified pinhole camera without skew")
    require(poses.shape == (n, 4, 4) and np.isfinite(poses).all()
            and np.allclose(poses[:, 3], [0, 0, 0, 1]), "Invalid homogeneous pose")
    R = poses[:, :3, :3]
    require(np.allclose(R.transpose(0, 2, 1) @ R, np.eye(3), atol=1e-5)
            and np.allclose(np.linalg.det(R), 1), "Invalid rotation or reflection")
    if (root / "rgb.npy").is_file():
        rgb = np.load(root / "rgb.npy", mmap_mode="r")
        require(rgb.shape == (n, h, w, 3) and rgb.dtype == np.uint8, "Unexpected RGB format")
    if (root / "xyz.npy").is_file():
        xyz = np.load(root / "xyz.npy", mmap_mode="r")
        require(xyz.ndim == 2 and xyz.shape[1] == 3 and len(xyz) and np.isfinite(xyz).all(),
                "Expected finite XYZ in metres")
    return {"size": [w, h], "K": K.tolist(), "views": [
        {"id": int(f), "time": float(t), "hold": int(g), "c2w": pose.tolist()}
        for f, t, g, pose in zip(frames, times, hold, poses)
    ]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = prepare(args.capture)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    views = result["views"]
    print(len(views), "cameras,", sum(v["hold"] > 0 for v in views), "reserved")
