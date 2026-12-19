"""Estimate which visible mesh hits have unobstructed training support before rendering."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from embreex import rtcore_scene
from embreex.mesh_construction import TriangleMesh

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scenewrite.flight.optics import load


def support(acc, pose, focal, training, lenses):
    # Small centered lattice with the same horizontal FOV as the full image.
    y, x = np.mgrid[0:36, 0:64]
    local = np.stack(
        [(x + 0.5 - 32) / (64 * focal), (y + 0.5 - 18) / (64 * focal), np.ones_like(x)], axis=-1
    )
    rays = (local.reshape(-1, 3) @ pose[:3, :3].T).astype("f")
    origins = np.broadcast_to(pose[:3, 3], rays.shape).astype("f", order="C")
    hits = acc.run(origins, rays, output=1)
    valid = (hits["primID"] >= 0) & (hits["tfar"] > 0.035) & (hits["tfar"] < 120)
    if not valid.any():
        return dict(mesh_fraction=0.0, unsupported=None)
    points = origins[valid] + rays[valid] * hits["tfar"][valid, None]
    normals = hits["Ng"][valid]
    normals *= np.where((normals * rays[valid]).sum(1) > 0, -1.0, 1.0)[:, None]
    covered = np.zeros(len(points), bool)
    centers = training[:, :3, 3]
    for j in np.argsort(np.linalg.norm(centers - pose[:3, 3], axis=1)):
        pending = np.flatnonzero(~covered)
        if not len(pending):
            break
        d = points[pending] - centers[j]
        cam = d @ training[j, :3, :3]
        mask = (cam[:, 2] > 0.035) & (cam[:, 2] < 120) & ((normals[pending] * d).sum(1) < 0)
        mask &= (np.abs(cam[:, :2]) * lenses[j] < cam[:, 2, None] * np.array([0.5, 9 / 32])).all(1)
        if not mask.any():
            continue
        direction = d[mask].astype("f")
        src = np.broadcast_to(centers[j], direction.shape).astype("f", order="C")
        projected = acc.run(src, direction, output=1)
        ok = (projected["primID"] >= 0) & (
            abs(projected["tfar"] - 1.0) * np.linalg.norm(direction, axis=1) < 0.01
        )
        covered[pending[mask][ok]] = True
    return dict(mesh_fraction=float(valid.mean()), unsupported=float(1 - covered.mean()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh")
    parser.add_argument("train")
    parser.add_argument("route")
    parser.add_argument("--extra-poses", action="append", default=[])
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    if args.stride < 1:
        raise ValueError("Positive stride required")
    acc = rtcore_scene.EmbreeScene()
    _mesh = TriangleMesh(acc, np.load(args.mesh)["triangles"])
    sets = [load(k) for k in [args.train, *args.extra_poses]]
    training, lenses = [np.concatenate(group) for group in zip(*sets)]
    poses, focal = load(args.route)
    rows = [
        dict(frame=i, **support(acc, poses[i], focal[i], training, lenses))
        for i in range(0, len(poses), args.stride)
    ]
    Path("coverage.json").write_text(json.dumps(rows, indent=2))
    print(
        "Largest unseen fractions",
        sorted(
            rows,
            key=lambda r: r["unsupported"] if r["unsupported"] is not None else 1,
            reverse=True,
        )[:5],
    )


if __name__ == "__main__":
    main()
