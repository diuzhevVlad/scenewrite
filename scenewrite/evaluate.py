"""Evaluate a frozen .blend on reserved views, without invoking an agent."""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import numpy as np

from . import tools, workspace
from .capture import Capture, project, require


def selection(views, requested):
    reserved = {v["id"]: i for i, v in enumerate(views) if v["hold"] > 0}
    require(reserved, "No reserved views. Freeze a split before reconstruction.")
    ids = requested or list(reserved)
    require(
        len(set(ids)) == len(ids) and set(ids) <= reserved.keys(),
        "Use unique reserved frame IDs, not row numbers or working frames",
    )
    return [reserved[i] for i in ids]


def scores(reference, image):
    from skimage.metrics import structural_similarity

    require(reference.shape == image.shape, "Reference and rendered rasters differ")
    err = (image.astype(float) - reference) / 255
    mse = float(np.mean(err**2))
    return dict(
        mae=float(np.mean(abs(err))),
        mse=mse,
        psnr=None if mse == 0 else float(-10 * np.log10(mse)),
        ssim=float(
            structural_similarity(
                image,
                reference,
                channel_axis=-1,
                data_range=255,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
            )
        ),
    )


def evaluate(opts, out, blender):
    cap = Capture(opts.capture, evaluation=True)
    if opts.evidence:
        evidence = workspace.load(opts.evidence)
        if "cameras_sha256" in evidence:
            require(
                cap.camera_digest() == evidence["cameras_sha256"],
                "Camera calibration, poses or split changed after reconstruction",
            )
        require(
            [v["id"] for v in cap.views if v["hold"]] == evidence["held_out"],
            "Reserved IDs changed after reconstruction",
        )
    require(min(cap.w, cap.h) >= 11, "SSIM requires images at least 11 pixels on each side")
    indices = selection(cap.views, opts.frames)
    from PIL import Image

    scene = opts.scene
    require(scene.is_file() and scene.suffix.lower() == ".blend", "Expected a .blend file")
    digest = tools.digest(scene)
    jobs = []
    cloud = cap.cloud() if opts.depth else None
    for i in indices:
        view = cap.views[i]
        key = str(view["id"])
        cap.image(i).save(out / f"{key}-ref.png")
        if cloud is not None:
            _, _, xyz, _ = project(cloud, view["c2w"], cap.K, cap.w, cap.h, opts.near)
            np.save(out / f"{key}-scan.npy", xyz)
        jobs.append(dict(id=view["id"], hold=view["hold"], c2w=view["c2w"]))
    workspace.save(
        out / "cameras.json",
        dict(
            size=[cap.w, cap.h],
            K=cap.K.tolist(),
            views=jobs,
            samples=opts.samples,
            device=opts.device,
            depth=opts.depth,
        ),
    )
    subprocess.run(
        [
            blender,
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            str(scene),
            "-t",
            "6",
            "--python-exit-code",
            "1",
            "-P",
            str(Path(__file__).with_name("render.py")),
            "--",
            str(out),
        ],
        check=True,
    )
    require(digest == tools.digest(scene), "Scene changed during evaluation")
    rows = []
    page = [
        '<!doctype html><meta charset="utf-8"><title>SceneWrite · reserved views</title>',
        "<style>body{background:#171b20;color:#fff;font:16px system-ui;margin:3%}img{width:49%;height:auto}p{margin-top:2em}</style>",
        '<h1>Reserved views</h1><a style="color:#acf" href="metrics.json">Metrics</a> · Reference (left) and render (right)',
    ]
    for job in jobs:
        key = str(job["id"])

        def rgb(kind):
            with Image.open(out / f"{key}-{kind}.png") as im:
                return np.asarray(im.convert("RGB"))

        row = dict(frame=job["id"], group=job["hold"], **scores(rgb("ref"), rgb("render")))
        if opts.depth:
            diff = np.load(out / f"{key}-error.npy")
            valid = diff[np.isfinite(diff)]
            row.update(
                rays=len(diff),
                hits=len(valid),
                median_z_mm=float(np.median(valid)) if len(valid) else None,
            )
        rows.append(row)
        page.append(f"<p>Frame {key} · group {job['hold']} · SSIM {row['ssim']:.4f}</p>")
        page.extend(
            f'<a href="{key}-{k}.png"><img alt="{k}" src="{key}-{k}.png"></a>'
            for k in ("ref", "render")
        )
    with (out / "views.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        k: float(np.mean([r[k] for r in rows])) if all(r[k] is not None for r in rows) else None
        for k in ("psnr", "ssim", "mae", "mse")
    }
    if opts.depth:
        med = [r["median_z_mm"] for r in rows if r["hits"]]
        summary.update(
            median_z_mm=float(np.median(med)) if med else None,
            rays=sum(r["rays"] for r in rows),
            hits=sum(r["hits"] for r in rows),
        )
    workspace.save(
        out / "metrics.json",
        dict(
            scene_sha256=digest,
            mean=summary,
            views=rows,
            exact_matches=sum(r["mse"] == 0 for r in rows),
            device=opts.device,
            samples=opts.samples,
            note="PSNR is null for exact matches and their mean. Shared scan and poses do not establish XY accuracy.",
        ),
    )
    workspace.write(out / "index.html", "\n".join(page))
    print(summary)
