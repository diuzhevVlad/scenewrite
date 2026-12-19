"""Registered RGB and metric scan adapter. Optional dependencies live in the AHA profile."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import cameras, workspace
from .cameras import require


class Capture:
    def __init__(self, root: Path, *, evaluation=False):
        self.root = root
        if (root / "poses.npz").exists():
            self.model = cameras.prepare(root, evaluation=evaluation)
        else:
            self.model = workspace.load(root / "cameras.json")
            cameras.validate(self.model, evaluation=evaluation)
        self.w, self.h = self.model["size"]
        self.K = np.asarray(self.model["K"], dtype=float)
        self.views = self.model["views"]
        self.rgb = None
        if (root / "rgb.npy").is_file():
            self.rgb = np.load(root / "rgb.npy", mmap_mode="r")
            require(
                self.rgb.shape == (len(self.views), self.h, self.w, 3)
                and self.rgb.dtype == np.uint8,
                "Expected uint8 RGB aligned with the cameras",
            )
        else:
            require(
                all(v.get("image") for v in self.views),
                "Supply rgb.npy or an image path per camera",
            )

    def camera_digest(self):
        raw = json.dumps(self.model, sort_keys=True, allow_nan=False).encode()
        return hashlib.sha256(raw).hexdigest()

    def cloud(self):
        points = np.load(self.root / "xyz.npy", mmap_mode="r")
        require(
            points.ndim == 2
            and points.shape[1] == 3
            and len(points) > 0
            and points.dtype.kind in "fiu",
            "Expected nonempty metric xyz.npy with shape (N, 3)",
        )
        return points

    def image(self, i):
        from PIL import Image

        if self.rgb is not None:
            return Image.fromarray(self.rgb[i])
        with Image.open(workspace.child(self.root, self.views[i]["image"])) as im:
            require(im.size == (self.w, self.h), "Photograph resolution differs from calibration")
            return im.convert("RGB")


def working(views, stride, limit):
    require(stride > 0 and limit > 0, "Expected positive stride and view limit")
    rows = [i for i, v in enumerate(views) if v["hold"] == 0][::stride]
    if len(rows) > limit:
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, limit, dtype=int)]
    require(len(rows) >= 2, "Reconstruction requires at least two working views")
    return rows


def project(points, pose, K, width, height, near=0.12):
    """Nearest positive camera Z per pixel. Leave holes empty and reject depth-edge bleed."""
    from scipy.ndimage import minimum_filter

    pose = np.asarray(pose, dtype=float)
    depth = np.full(width * height, np.inf)
    owners = np.full(width * height, -1, dtype=np.int64)
    for begin in range(0, len(points), 500_000):
        chunk = points[begin : begin + 500_000]
        require(np.isfinite(chunk).all(), "Non-finite scan coordinate")
        xyz = (chunk - pose[:3, 3]) @ pose[:3, :3]
        ids = np.flatnonzero(xyz[:, 2] > near)
        uv = xyz[ids] @ K.T
        xy = uv[:, :2] / uv[:, 2:] + 0.5
        keep = ((xy >= 0) & (xy < [width, height])).all(axis=1)
        x, y = xy[keep].astype(np.int64).T
        ids = ids[keep]
        pix = y * width + x
        z = xyz[ids, 2]
        np.minimum.at(depth, pix, z)
        hit = z == depth[pix]
        owners[pix[hit]] = begin + ids[hit]
    z = depth.reshape(height, width)
    y, x = np.nonzero(np.isfinite(z) & (z <= minimum_filter(z, 5) * 1.045 + 0.035))
    world = points[owners[y * width + x]]
    return y, x, world, (world - pose[:3, 3]) @ pose[:3, :3]


def observations(path, frames, w, h):
    workspace.save(path, dict(source_kind="posed_rgb_sequence", size_wh=[w, h], frames=frames))


def resize_calibration(K, width, height, max_edge):
    if not max_edge or max(width, height) <= max_edge:
        return K, width, height
    scale = max_edge / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    sx, sy = w / width, h / height
    # Pixel centres stay at integer coordinates after resampling.
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]]) @ K, w, h


def bundle(capture: Capture, out: Path, stride: int, limit: int, near: float, max_edge=None):
    rows = working(capture.views, stride, limit)
    K, w, h = resize_calibration(capture.K, capture.w, capture.h, max_edge)
    require(
        len(rows) * h * w <= 48_000_000,
        "Bundle exceeds 48 MP. Reduce --max-views or use --max-edge.",
    )
    points = capture.cloud()
    out.mkdir()
    shape = (len(rows), h, w, 3)
    rgb = np.empty(shape, np.uint8)
    world = np.full(shape, np.nan, np.float32)
    local = np.full_like(world, np.nan)
    views = [capture.views[i] for i in rows]
    original = [v["id"] for v in views]
    ids = (
        original if original == sorted(original) and min(original) >= 0 else list(range(len(rows)))
    )
    times = [v.get("time") for v in views]
    poses = np.asarray([v["c2w"] for v in views])
    frames = []
    cameras_out = []
    mapping = []
    for slot, i in enumerate(rows):
        im = capture.image(i)
        if im.size != (w, h):
            from PIL import Image

            im = im.resize((w, h), Image.Resampling.LANCZOS)
        photo = out / f"{slot:06}.png"
        im.save(photo)
        rgb[slot] = np.asarray(im)
        y, x, p, q = project(points, poses[slot], K, w, h, near)
        world[slot, y, x] = p
        local[slot, y, x] = q
        frame = dict(
            slot=slot,
            source_frame=ids[slot],
            timeline_frame=slot + 1,
            timestamp_seconds=times[slot],
            path=str(photo),
        )
        frames.append(frame)
        cameras_out.append(dict(**frame, c2w=poses[slot].tolist(), intrinsics=K.tolist()))
        mapping.append(
            dict(
                slot=slot,
                row=i,
                id=original[slot],
                source_frame=ids[slot],
                samples=len(x),
                coverage=len(x) / (w * h),
            )
        )
    valid = np.isfinite(local[..., 2])
    require(
        valid.any(),
        "No scan points project into the working cameras. Check units, axes and pose direction.",
    )
    identity = np.eye(4)
    observations(out / "observations.json", frames, w, h)
    workspace.save(
        out / "cameras.json",
        dict(
            calibration_mode="per_frame",
            units="m",
            processed_size_wh=[w, h],
            world_transform=identity.tolist(),
            frames=cameras_out,
        ),
    )
    workspace.save(
        out / "inputs.json",
        dict(frame_indices=ids, processed_size_wh=[w, h], timestamps_seconds=times),
    )
    np.savez_compressed(
        out / "inputs.npz",
        rgb=rgb,
        frame_indices=ids,
        timestamps_seconds=np.asarray(times, dtype=float),
    )
    s, y, x = np.nonzero(valid)
    np.savez_compressed(
        out / "reference_samples.npz",
        vertices=world[valid],
        colors=rgb[valid],
        pixel_yx=np.column_stack((y, x)),
        frame_slot=s,
        frame_indices=ids,
        world_transform=identity,
    )
    np.savez_compressed(
        out / "predictions.npz",
        points=world,
        local_points=local,
        camera_poses=poses,
        intrinsics=np.tile(K, (len(rows), 1, 1)),
        conf=np.where(valid[..., None], 1.0, -1.0).astype("f"),
        non_edge=valid,
    )
    return dict(
        working=mapping,
        size=[w, h],
        cameras_sha256=capture.camera_digest(),
        held_out=[v["id"] for v in capture.views if v["hold"]],
        near_m=near,
        samples=len(x),
        coverage=float(valid.mean()),
    )
