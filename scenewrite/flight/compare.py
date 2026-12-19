"""Score retained raw frames against matching synthetic cameras, including a retrieval baseline."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scenewrite.flight.data import Sources, Views


def metrics(x, y, masks):
    x = x.astype("f")
    y = y.astype("f")

    def avg(a):
        return cv.GaussianBlur(a, (11, 11), 1.5)

    X, Y = avg(x), avg(y)
    m = (2 * X * Y + 2.55**2) / (X * X + Y * Y + 2.55**2)
    s = (2 * (avg(x * y) - X * Y) + 7.65**2) / (avg(x * x + y * y) - X * X - Y * Y + 7.65**2)
    d = np.abs(x - y)

    # Compare gradients directly to penalize both missing seams and spurious high frequencies.
    def edges(image):
        g = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
        return np.stack([cv.Sobel(g, -1, dx, 1 - dx, scale=0.125) for dx in (0, 1)])

    diff = np.abs(edges(x) - edges(y)).mean(axis=0)
    result = dict(
        mae=float(d.mean()),
        psnr=float(10 * np.log10(255**2 / max(1e-12, float((d * d).mean())))),
        ssim=float((m * s)[5:-5, 5:-5].mean()),
        edge_mae=float(diff.mean()),
        lower_edge_mae=float(diff[2 * len(diff) // 3 :].mean()),
    )

    for key, mask in masks.items():
        result[key + "_edge_mae"] = float(diff[::2, ::2][mask].mean()) if mask.any() else None
    return result


def main():
    cv.setNumThreads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra-views", action="append", default=[])
    parser.add_argument("reference")
    parser.add_argument("train")
    parser.add_argument("candidate", nargs="+")
    parser.add_argument("--surfaces")
    parser.add_argument("--floor-z", type=float, default=0.0)
    opts = parser.parse_args()
    ref = Views(opts.reference)
    train = Sources(opts.train, opts.extra_views)
    candidates = [Views(p) for p in opts.candidate]
    w, h = candidates[0].w, candidates[0].h
    for v in candidates:
        if (
            v.ids != ref.ids
            or (v.w, v.h) != (w, h)
            or not np.allclose(v.poses, ref.poses, atol=1.0e-6, rtol=0)
            or not np.allclose(v.focal, ref.focal, atol=1.0e-7, rtol=0)
        ):
            raise ValueError("Mismatched cameras or frame ids")

    def resized(im):
        return cv.resize(im, (w, h), interpolation=cv.INTER_AREA)

    regions = None
    if opts.surfaces:
        from scenewrite.flight.surfaces import Regions

        regions = Regions(opts.surfaces, w, h, opts.floor_z)
    rows = []
    for i, pose in enumerate(ref.poses):
        dist = np.linalg.norm(train.poses[:, :3, 3] - pose[:3, 3], axis=1)
        if dist.min() < 1.0e-5:
            raise ValueError("Evaluation center in training set")
        theta = np.arccos(np.clip(train.poses[:, :3, 2] @ pose[:3, 2], -1, 1))
        j = np.argmin(dist + theta)
        target = resized(ref.read(i))
        masks = regions.visible(pose, ref.focal[i]) if regions else {}
        scores = [metrics(target, resized(train.read(j)), masks)] + [
            metrics(target, v.read(i), masks) for v in candidates
        ]
        rows.append(
            dict(
                frame=ref.ids[i],
                nearest_m=float(dist.min()),
                retrieved=train.ids[j],
                angle_deg=float(np.degrees(theta[j])),
                samples={k: int(m.sum()) for k, m in masks.items()},
                scores=scores,
            )
        )
    summary = []
    for k, path in enumerate(["retrieval", *opts.candidate]):
        avg = {}
        for key in rows[0]["scores"][k]:
            valid = [r["scores"][k][key] for r in rows if r["scores"][k][key] is not None]
            avg[key] = float(np.mean(valid)) if valid else None
        worst = min(rows, key=lambda row: row["scores"][k]["ssim"])
        summary.append(dict(candidate=path, mean=avg, worst_ssim_frame=worst["frame"]))
    print(summary)
    Path("metrics.json").write_text(
        json.dumps(
            dict(
                width=w,
                height=h,
                summary=summary,
                frames=rows,
                floor_z=opts.floor_z,
                mesh=opts.surfaces,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
