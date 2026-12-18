"""Score frozen estimates against two held-out BlenderProc class maps."""

import csv
import json
import sys
from pathlib import Path

import numpy as np


def labels(xys, sizes, pose, rays):
    # Ray/box intersection and nearest-hit occlusion, independent of the fit objective.
    origin = pose[:3, 3]
    direction = rays @ pose[:3, :3].T
    direction = np.where(abs(direction) < 1e-12, 1e-12, direction)
    depth = np.full(direction.shape[:2], np.inf)
    ids = np.zeros_like(depth, dtype=int)
    for i, (xy, size) in enumerate(zip(xys, sizes, strict=True)):
        offset = np.r_[xy, size[2] / 2] - origin
        a, b = (offset - size / 2) / direction, (offset + size / 2) / direction
        near = np.minimum(a, b).max(-1)
        far = np.maximum(a, b).min(-1)
        hits = (near <= far) & (near > 0) & (near < depth)
        depth[hits] = near[hits]
        ids[hits] = i + 1
    return ids


data = json.loads(Path(sys.argv[1]).read_text())
ref = np.load(sys.argv[2])
rows = data["rows"]
sizes = np.asarray(data["sizes"])
v, u = np.indices(ref["labels"].shape[1:])
rays = np.stack([u, v, np.ones_like(u)], axis=-1) @ np.linalg.inv(ref["K"]).T
summary = {}
cache = {}
for mode in ("partial", "full"):
    table = summary[mode] = {}
    for method in data["methods"]:
        group = [r for r in rows if r["mode"] == mode and r["method"] == method]
        for seed in sorted(set(r["seed"] for r in group)):
            trial = sorted((r for r in group if r["seed"] == seed), key=lambda r: r["object"])
            xy = np.array([r["xy"] for r in trial])
            key = xy.tobytes()
            if key not in cache:
                cache[key] = np.stack([labels(xy, sizes, p, rays) for p in ref["c2w"]])
            for i, r in enumerate(trial):
                r["error_mm"] = float(np.linalg.norm(xy[i] - ref["centres"][i]) * 1000)
                a, b = cache[key] == i + 1, ref["labels"] == i + 1
                overlap = (a & b).sum((1, 2)) / (a | b).sum((1, 2))
                r["iou"] = float(overlap.mean())
                r["left"], r["right"] = map(float, overlap)
        table[method] = dict(
            median_mm=float(np.median([r["error_mm"] for r in group])),
            p95_mm=float(np.percentile([r["error_mm"] for r in group], 95)),
            mean_iou=float(np.mean([r["iou"] for r in group])),
            median_ms=float(np.median([r["ms"] for r in group])),
            p95_ms=float(np.percentile([r["ms"] for r in group], 95)),
        )
        print(mode, method, *[round(x, 4) for x in table[method].values()])
    lookup = {
        (r["method"], r["object"], r["seed"]): r["error_mm"] for r in rows if r["mode"] == mode
    }
    print(
        "joint wins vs scan",
        sum(
            r["error_mm"] < lookup["scan", r["object"], r["seed"]]
            for r in rows
            if r["method"] == "joint" and r["mode"] == mode
        ),
    )
a, b = summary["partial"], summary["full"]
summary["checks"] = {
    "partial_xy": a["joint"]["median_mm"] <= 0.75 * a["scan"]["median_mm"],
    "partial_iou": a["joint"]["mean_iou"] > a["scan"]["mean_iou"],
    "full_xy": b["joint"]["median_mm"] <= b["scan"]["median_mm"] + 10,
    "solver_time": max(t["joint"]["p95_ms"] for t in (a, b)) < 50,
}
summary["sam_seconds"] = {k: data[k] for k in ("sam_load_s", "sam_predict_s")}
print(summary["checks"])
with open("summary.json", "x") as f:
    json.dump(summary, f, indent=2, allow_nan=False)
with open("trials.csv", "x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
