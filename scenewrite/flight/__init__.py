"""Tracked static scene assembly, synthetic views and mesh-guided Gaussian experiments."""

import sys
from pathlib import Path

from .. import tools, workspace

USAGE = {
    "extract": "@scene.blend",
    "coverage": "@mesh.npz @train.npz @route.npz [--extra-poses @poses.npz --stride N]",
    "video": "@views [--hz N]",
    "pool": "@cameras.json",
    "assemble": "@layout.json @path.npz @part.blend [@part.blend ...]",
    "split": "@mesh.npz @pool.npz @path.npz @probe.npz [--gap M --stride N --clearance M]",
    "views": "@scene.blend @poses.npz [--width W --samples N --stride N --device OPTIX --jpeg]",
    "train": "@mesh.npz @views [--extra-views @views --degree N --spacing M --stride N --epochs N --limit N]",
    "play": "@field.npz @poses.npz [--hybrid @mesh.npz @views --extra-views @views --neighbors N --width W --fps N --stride N]",
    "compare": "@reference @training @candidate [@candidate ...] [--extra-views @views --surfaces @mesh.npz --floor-z M]",
}

OUTPUTS = {
    "extract": ["mesh.npz", "path.npz", "scene.json"],
    "coverage": ["coverage.json"],
    "video": ["flight.mp4"],
    "pool": ["pool.npz", "probe.npz", "camera_ids.json"],
    "assemble": ["scene.blend", "mesh.npz", "assembly.json"],
    "split": ["train.npz", "split.json"],
    "views": ["views.json", "poses.npz", "frames"],
    "train": ["field.npz", "training.json"],
    "play": ["flight.mp4", "timing.json", "views.json", "poses.npz", "frames"],
    "compare": ["metrics.json"],
}


def run(root, stage, args):
    from ..worker import blender

    usage = f"scenewrite flight {stage} {USAGE[stage]}"
    n_inputs = {
        "extract": 1,
        "coverage": 3,
        "pool": 1,
        "assemble": 3,
        "split": 4,
        "views": 2,
        "train": 2,
        "video": 1,
        "play": 2,
        "compare": 3,
    }[stage]
    if len(args) < n_inputs or any(
        not item.startswith("@") or item.startswith("@@") for item in args[:n_inputs]
    ):
        raise ValueError(usage)
    if stage == "compare" and "--surfaces" in args:
        idx = args.index("--surfaces")
        if (
            len(args) <= idx + 1
            or not args[idx + 1].startswith("@")
            or args[idx + 1].startswith("@@")
        ):
            raise ValueError(usage)
    if stage == "assemble" and any(
        not item.startswith("@") or item.startswith("@@") for item in args
    ):
        raise ValueError(usage)
    if stage == "play" and "--hybrid" in args:
        idx = args.index("--hybrid")
        if len(args) < idx + 3 or not all(
            a.startswith("@") and not a.startswith("@@") for a in args[idx + 1 : idx + 3]
        ):
            raise ValueError(usage)
    for i, token in enumerate(args):
        if token in ("--extra-views", "--extra-poses") and (
            i + 1 >= len(args) or not args[i + 1].startswith("@") or args[i + 1].startswith("@@")
        ):
            raise ValueError(usage)
    if stage in ("pool", "extract") and len(args) != 1:
        raise ValueError(usage)
    script = str(Path(__file__).with_name(stage + ".py"))
    if stage in ("assemble", "views", "extract"):
        cmd = [blender(), "--factory-startup", "--disable-autoexec", "-b"]
        if stage in ("views", "extract"):
            cmd.append(args[0])
            args = args[1:]
        cmd.extend(["--python-exit-code", "1", "-P", script, "--"])
    elif stage in ("pool", "video"):
        cmd = [sys.executable, script]
    else:
        cmd = [tools.program("gsplat"), "-u", script]
        if not Path(cmd[0]).is_file():
            raise ValueError("Run scenewrite setup gsplat first")
    return workspace.run(
        root,
        stage,
        [*cmd, *args],
        OUTPUTS[stage],
        "world, m",
        "Static scene flight. See docs/flight.md.",
    )
