"""Generate a small analytic RGB and scan capture. No Blender, cameras or weights needed."""

import json
import sys
from pathlib import Path

import numpy as np


def generate(root):
    root.mkdir(exist_ok=False, parents=True)
    w, h = 320, 192
    k = np.array([[230.0, 0, 157.2], [0, 229.0, 96.1], [0, 0, 1]])
    v, u = np.indices((h, w))
    rays = np.stack((u, v, np.ones_like(u)), axis=-1) @ np.linalg.inv(k).T
    # Finite slabs form an open display alcove and three alternating plinths.
    solids = [
        ((-4, -3, -0.08), (4, 3, 0), (155, 153, 140)),
        ((-4, 2.8, 0), (4, 3, 3.8), (212, 217, 213)),
        ((-3.2, -2, 0), (-3, 2.8, 3.8), (169, 180, 185)),
        ((3, -2, 0), (3.2, 2.8, 3.8), (181, 191, 194)),
        ((-1.6, 0.7, 0), (-0.8, 1.5, 1.1), (174, 71, 45)),
        ((-0.45, 1.2, 0), (0.45, 2, 1.65), (33, 89, 113)),
        ((0.8, 0.7, 0), (1.6, 1.5, 0.75), (197, 140, 45)),
    ]
    poses = []
    images = []
    scan = []
    hold = np.array([0, 0, 1, 0, 0, 0, 0, 2, 0, 0])
    for i, x in enumerate(np.linspace(-1.9, 1.9, len(hold))):
        origin = np.array([x, -2.55, 1.45 + 0.32 * np.cos(x * 2)])
        forward = np.array([0, 1.2, 0.95]) - origin
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
        pose[:3, 3] = origin
        poses.append(pose)
        directions = rays @ pose[:3, :3].T
        depth = np.full((h, w), np.inf)
        rgb = np.full((h, w, 3), 235, np.uint8)
        for low, high, color in solids:
            a = (low - origin) / directions
            b = (high - origin) / directions
            entry = np.minimum(a, b)
            z = entry.max(axis=-1)
            closer = (z > 0) & (z < depth) & (z < np.maximum(a, b).min(axis=-1))
            light = np.array([0.74, 0.94, 1.1])[entry.argmax(axis=-1)]
            rgb[closer] = light[closer, None] * color
            depth[closer] = z[closer]
        images.append(rgb)
        if not hold[i]:
            hits = origin + directions * depth[:, :, None]
            scan.append(hits[np.isfinite(depth)][::13])
    (root / "config.json").write_text(json.dumps({"size": [w, h]}))
    np.savez(
        root / "poses.npz",
        K=k,
        c2w=poses,
        time=np.arange(len(poses)) / 5,
        frame=np.arange(len(poses)) * 7 + 42,
        hold=hold,
    )
    np.save(root / "xyz.npy", np.vstack(scan))
    np.save(root / "rgb.npy", images)


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
