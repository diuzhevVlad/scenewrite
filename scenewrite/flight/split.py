"""Filter a camera pool against geometry and disjoint test trajectories, in meters."""

import argparse
import json
from pathlib import Path

import numpy as np
from embreex import rtcore_scene
from embreex.mesh_construction import TriangleMesh
from scipy.spatial import cKDTree

if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scenewrite.flight.optics import load


def main():
    parser = argparse.ArgumentParser()
    for k in ("mesh", "pool", "flight", "probe"):
        parser.add_argument(k)
    parser.add_argument("--gap", type=float, default=0.4)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--clearance", type=float, default=0.12)
    opts = parser.parse_args()
    if min(opts.stride, opts.gap, opts.clearance) <= 0:
        raise ValueError("Positive thresholds required")
    acc = rtcore_scene.EmbreeScene()
    _mesh = TriangleMesh(acc, np.load(opts.mesh)["triangles"])
    rng = np.random.default_rng(76310)
    u = rng.normal(size=(192, 3))
    u = np.r_[u / np.linalg.norm(u, axis=1)[:, None], np.eye(3), -np.eye(3)].astype("f")

    def clearance(p):
        hit = acc.run(np.repeat(np.float32(p), len(u), axis=0), np.tile(u, (len(p), 1)), output=1)
        return hit["tfar"].reshape(len(p), -1).min(1)

    flight = load(opts.flight)[0][:, :3, 3]
    probe = load(opts.probe)[0][:, :3, 3]
    steps = np.diff(flight, axis=0)
    lens = np.linalg.norm(steps, axis=1)
    moving = lens > 1e-7
    if moving.any():
        hit = acc.run(
            flight[:-1][moving].astype("f"),
            (steps[moving] / lens[moving, None]).astype("f"),
            output=1,
        )
        if (hit["tfar"] < lens[moving]).any():
            raise ValueError("Flight intersects mesh")
    reserved = np.r_[flight, probe]
    dist = clearance(reserved)
    if dist.min() < opts.clearance:
        raise ValueError("Check test camera clearance")
    poses, focal = load(opts.pool)
    centers = poses[:, :3, 3]
    gap = cKDTree(reserved).query(centers)[0]
    ids = np.where((gap >= opts.gap) & (clearance(centers) >= opts.clearance))[0][:: opts.stride]
    if not len(ids):
        raise ValueError("No valid training cameras")
    np.savez("train.npz", c2w=poses[ids], focal=focal[ids])
    tree = cKDTree(centers[ids])
    info = dict(
        length_m=float(lens.sum()),
        sampled_clearance_m=float(dist.min()),
        training_ids=ids.tolist(),
        count=len(ids),
        min_m={
            key: float(tree.query(p)[0].min()) for key, p in [("flight", flight), ("probe", probe)]
        },
    )
    Path("split.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    main()
