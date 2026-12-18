"""Reproduce the cabinet correction as a documented SceneWrite project."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from fixture import generate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenewrite import workspace as ws  # noqa: E402


def run(args):
    out = args.output.resolve()
    blender = shutil.which(args.blender)
    if not blender:
        raise SystemExit("Set --blender to the Blender executable")
    blender = str(Path(blender).absolute())
    ws.init(out)
    frame = "room (m)"
    capture = out / "data" / "capture"
    generate(capture)
    original = out / "data" / "original.json"
    shutil.copyfile(ROOT / "examples" / "room.json", original)
    ws.add(out, "capture", capture, "npz", frame, "Synthetic, no noise")
    ws.add(out, "original", original, "parts", frame, "Initial cabinet position")
    ws.add(out, "scripts", ROOT / "scripts", "tools", "n/a", "Blender and camera scripts")

    def step(stage, note, expected, *cmd):
        code = ws.run(out, stage, list(cmd), [expected], frame, note)
        if code:
            raise SystemExit(code)

    step(
        "poses",
        "Export calibrated cameras",
        "cameras.json",
        sys.executable,
        "@scripts/prepare.py",
        "@capture",
        "cameras.json",
    )
    cameras = "@poses-001/cameras.json"

    def build(parts):
        step(
            "build",
            f"Render {parts}",
            "model/scene.blend",
            blender,
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "-P",
            "@scripts/build.py",
            "--",
            parts,
            cameras,
            "model",
            "--render",
        )

    def score(scene, split, number):
        step(
            "audit",
            f"Check {split} masks",
            "report.json",
            blender,
            "-b",
            scene,
            "--python-exit-code",
            "1",
            "-P",
            "@scripts/audit.py",
            "--",
            "@capture",
            cameras,
            "report.json",
            "--split",
            split,
        )
        path = ws.resolve(out, f"@audit-{number:03}/report.json")
        report = ws.load(path)
        frames = [r["frame"] for r in report["masks"]]
        if frames != ([10, 11] if split == "working" else [12]):
            raise RuntimeError(f"Unexpected {split} frames {frames}")
        distance = report["scan_to_mesh_m"]["p50"]
        iou = np.mean([r["iou"] for r in report["masks"]])
        message = f"{scene} {split} | median {distance:.4f} m | mean IoU {iou:.4f}"
        with (out / "NOTES.md").open("a", encoding="utf-8") as notes:
            notes.write(f"\n- {message}\n")
        print(message, flush=True)
        return distance, iou

    ws.write(
        out / "NOTES.md",
        "# Cabinet correction\n\nSynthetic room in metres. Only the two cabinet sides were scanned. Frames 10 and 11 guide the edit. Frame 12 is reserved. The scan is shared.\n",
    )
    build("@original")
    d1, s1 = score("@build-001/model/scene.blend", "working", 1)
    # This fixture contains only returns from the two cabinet sides.
    parts = json.loads(original.read_text())
    x = np.load(capture / "xyz.npy")[:, 0]
    cabinet = next(p for p in parts if p["id"] == 3)
    cabinet["center"][0] = float((x.min() + x.max()) / 2)
    candidate = out / "data" / "candidate.json"
    candidate.write_text(json.dumps(parts, indent=2))
    ws.add(
        out,
        "candidate",
        candidate,
        "parts",
        frame,
        "@original with centre inferred from @capture side panels",
    )
    build("@candidate")
    final_scene = "@build-002/model/scene.blend"
    d2, s2 = score(final_scene, "working", 2)
    if not (abs(d1 - 0.12) < 1e-5 and d2 < 1e-5 and s1 < 0.9 and s2 == 1):
        raise RuntimeError("Unexpected working metrics")
    _, final = score(final_scene, "reserved", 3)
    if final != 1:
        raise RuntimeError("Unexpected reserved IoU")
    print("Open", out / "INDEX.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blender", default=os.getenv("SCENEWRITE_BLENDER", "blender"))
    run(parser.parse_args())
