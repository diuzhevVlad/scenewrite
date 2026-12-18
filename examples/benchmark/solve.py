"""Generate frozen proposals from working observations only."""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scenewrite.fit import fit_xy  # noqa: E402

root = Path(sys.argv[1])
images = np.load(root / "images.npz")
seg = np.load(sys.argv[2])
masks = seg["masks"]
start, sizes = images["start"], images["sizes"]
K, poses = images["K"], images["c2w"]
methods = ["initial", "midpoint", "scan", "mask", "joint"]
rows = []
for mode in ("partial", "full"):
    clouds = np.load(root / f"{mode}.npy")
    for obj, (xy, size) in enumerate(zip(start, sizes, strict=True)):
        initial = np.r_[xy, size[2] / 2]
        visual = dict(masks=masks[:, obj], K=K, c2w=poses)
        for seed, points in enumerate(clouds[obj]):

            def midpoint():
                p = initial.copy()
                p[0] = (points[:, 0].min() + points[:, 0].max()) / 2
                return p

            jobs = {
                "initial": lambda: initial.copy(),
                "midpoint": midpoint,
                "scan": lambda: fit_xy(initial, size, points=points),
                "mask": lambda: fit_xy(initial, size, **visual),
                "joint": lambda: fit_xy(initial, size, points=points, **visual),
            }
            if not rows:
                for fn in jobs.values():
                    fn()
            for index in np.roll(np.arange(len(methods)), seed):
                key = methods[index]
                t = time.perf_counter_ns()
                result = jobs[key]()
                ms = (time.perf_counter_ns() - t) / 1e6
                rows.append(
                    dict(
                        mode=mode, object=obj, seed=seed, method=key, xy=result[:2].tolist(), ms=ms
                    )
                )
with open("frozen.json", "x") as f:
    json.dump(
        dict(
            sizes=sizes.tolist(),
            methods=methods,
            rows=rows,
            sam_load_s=float(seg["load_s"]),
            sam_predict_s=float(seg["inference_s"]),
        ),
        f,
    )
