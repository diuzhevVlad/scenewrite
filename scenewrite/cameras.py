"""Camera adapters. All outputs use OpenCV optical axes and integer pixel centres."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate(model: dict, *, evaluation: bool = False) -> None:
    w, h = model["size"]
    require(all(type(i) is int and i > 0 for i in (w, h)), "Invalid resolution")
    K = np.asarray(model["K"], dtype=float)
    require(
        K.shape == (3, 3)
        and np.isfinite(K).all()
        and min(K[0, 0], K[1, 1]) > 0
        and np.allclose(K[2], [0, 0, 1])
        and np.allclose([K[0, 1], K[1, 0]], 0),
        "Expected one rectified pinhole camera without skew",
    )
    views = model["views"]
    frames = [v["id"] for v in views]
    require(
        all(type(i) is int for i in frames) and len(set(frames)) == len(views),
        "Need unique integer frame IDs",
    )
    hold = [v["hold"] for v in views]
    require(
        all(type(g) is int and g >= 0 for g in hold) and (evaluation or 0 in hold), "Invalid split"
    )
    times = [v.get("time") for v in views]
    if any(t is not None for t in times):
        require(
            all(type(t) in (float, int) for t in times)
            and np.isfinite(times).all()
            and (np.diff(times) > 0).all(),
            "Timestamps must increase",
        )
    poses = np.asarray([v["c2w"] for v in views], dtype=float)
    require(
        poses.shape == (len(views), 4, 4)
        and np.isfinite(poses).all()
        and np.allclose(poses[:, 3], [0, 0, 0, 1]),
        "Invalid homogeneous pose",
    )
    R = poses[:, :3, :3]
    require(
        np.allclose(R.transpose(0, 2, 1) @ R, np.eye(3), atol=1e-5)
        and np.allclose(np.linalg.det(R), 1),
        "Invalid rotation or reflection",
    )


def prepare(root: Path, *, evaluation: bool = False) -> dict:
    w, h = json.loads((root / "config.json").read_text())["size"]
    with np.load(root / "poses.npz", allow_pickle=False) as data:
        K, poses, times, frames, hold = (data[k] for k in ("K", "c2w", "time", "frame", "hold"))
    n = len(times)
    require(
        times.shape == frames.shape == hold.shape == (n,) and len(poses) == n,
        "Inconsistent frame metadata",
    )
    require(
        frames.dtype.kind in "iu" and hold.dtype.kind in "iu",
        "Expected integer frame IDs and splits",
    )
    model = {
        "size": [w, h],
        "K": K.tolist(),
        "views": [
            {"id": int(f), "time": float(t), "hold": int(g), "c2w": pose.tolist()}
            for f, t, g, pose in zip(frames, times, hold, poses, strict=True)
        ],
    }
    validate(model, evaluation=evaluation)
    if (root / "rgb.npy").is_file():
        rgb = np.load(root / "rgb.npy", mmap_mode="r")
        require(rgb.shape == (n, h, w, 3) and rgb.dtype == np.uint8, "Unexpected RGB format")
    if (root / "xyz.npy").is_file():
        xyz = np.load(root / "xyz.npy", mmap_mode="r")
        require(
            xyz.ndim == 2
            and xyz.shape[1] == 3
            and len(xyz)
            and all(np.isfinite(xyz[i : i + 1000000]).all() for i in range(0, len(xyz), 1000000)),
            "Expected finite XYZ in metres",
        )
    return model


def colmap(root: Path) -> dict:
    rows = [
        s.split()
        for s in (root / "cameras.txt").read_text().splitlines()
        if s.strip() and not s.lstrip().startswith("#")
    ]
    require(len(rows) == 1, "Split by camera before exporting a fixed-intrinsics capture")
    cid, kind, w, h, *params = rows[0]
    require(kind in ("PINHOLE", "SIMPLE_PINHOLE"), "Export an undistorted COLMAP pinhole model")
    if kind == "SIMPLE_PINHOLE":
        params.insert(0, params[0])
    fx, fy, cx, cy = map(float, params)
    # COLMAP's top-left pixel centre is (.5, .5).
    K = [[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]]
    views = []
    with (root / "images.txt").open(encoding="utf-8") as lines:
        for line in lines:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.strip().split(maxsplit=9)
            require(len(fields) == 10 and fields[8] == cid, "Invalid COLMAP image or camera ID")
            require(next(lines, None) is not None, "Missing observations line in images.txt")
            q = np.array(fields[1:5], dtype=float)
            require(np.isclose(np.linalg.norm(q), 1, atol=1e-4), "Invalid COLMAP quaternion")
            a, x, y, z = q / np.linalg.norm(q)
            cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            R = np.eye(3) + 2 * (a * cross + cross @ cross)
            pose = np.eye(4)
            pose[:3, :3] = R.T
            pose[:3, 3] = -R.T @ np.array(fields[5:8], dtype=float)
            views.append(
                {"id": int(fields[0]), "image": fields[9], "hold": 0, "c2w": pose.tolist()}
            )
    return {"size": [int(w), int(h)], "K": K, "views": views}


def nerfstudio(path: Path) -> dict:
    data = json.loads(path.read_text())
    intrinsics = ("w", "h", "fl_x", "fl_y", "cx", "cy")
    w, h, fx, fy, cx, cy = (data[key] for key in intrinsics)
    views = []
    reserved = set(data.get("val_filenames", [])) | set(data.get("test_filenames", []))
    training = set(data.get("train_filenames", []))
    names = [frame["file_path"] for frame in data["frames"]]
    require(
        len(names) == len(set(names))
        and (training | reserved).issubset(names)
        and not training.intersection(reserved),
        "Inconsistent image names or splits",
    )
    for i, frame in enumerate(data["frames"]):
        require(
            all(frame.get(key, data[key]) == data[key] for key in intrinsics),
            "Per-frame camera changes require separate captures",
        )
        camera = data | frame
        require(
            camera.get("camera_model", "OPENCV") in ("OPENCV", "PINHOLE")
            and not any(
                camera.get(k, 0) for k in ("k1", "k2", "k3", "k4", "p1", "p2", "distortion_params")
            ),
            "Use rectified pinhole images and transforms",
        )
        pose = np.asarray(frame["transform_matrix"], dtype=float)
        require(pose.shape == (4, 4), "Expected a 4x4 Nerfstudio pose")
        name = frame["file_path"]
        hold = name in reserved or (bool(training) and name not in training)
        views.append(
            {
                "id": i,
                "image": name,
                "hold": int(hold),
                "c2w": (pose @ np.diag([1, -1, -1, 1])).tolist(),
            }
        )
    return {"size": [w, h], "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], "views": views}


def export(
    source: Path, output: Path, kind: str | None, reserve: list[int] | None, scale: float | None
) -> None:
    if not kind:
        if source.is_file():
            kind = "nerfstudio" if source.name == "transforms.json" else "json"
        else:
            kinds = [
                k
                for k, file in (
                    ("npz", "poses.npz"),
                    ("colmap", "cameras.txt"),
                    ("nerfstudio", "transforms.json"),
                )
                if (source / file).is_file()
            ]
            require(
                len(kinds) == 1, "No unique capture type. Specify --format and check input files."
            )
            kind = kinds[0]
    if kind == "npz":
        model = prepare(source)
    elif kind == "colmap":
        model = colmap(source)
    elif kind == "nerfstudio":
        model = nerfstudio(source / "transforms.json" if source.is_dir() else source)
    else:
        model = json.loads(source.read_text())
    validate(model)
    views = model["views"]
    reserved = set(reserve or [])
    require(reserved.issubset(v["id"] for v in views), "Unknown reserved frame ID")
    for view in views:
        if view["id"] in reserved and view["hold"] == 0:
            view["hold"] = 1
    if scale is not None:
        require(np.isfinite(scale) and scale > 0, "Scale must be positive")
        for view in views:
            for row in view["c2w"][:3]:
                row[3] *= scale
        model["metres_per_source_unit"] = scale
    elif kind in ("colmap", "nerfstudio"):
        raise ValueError(
            "Provide --scale in metres per source unit. Use 1 for an explicitly unscaled preview."
        )
    validate(model)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(model, stream, indent=2, allow_nan=False)
    print(len(views), "cameras,", sum(v["hold"] > 0 for v in views), "reserved")
