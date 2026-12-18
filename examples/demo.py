"""Reproduce the cabinet correction in a new local directory."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from fixture import generate


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def run(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    capture = out / "capture"
    cameras = out / "cameras.json"
    generate(capture)
    subprocess.run([sys.executable, SCRIPTS / "prepare.py", capture, cameras], check=True)

    def blender(script, *params, scene=None):
        cmd = [args.blender, "-b", scene or "--factory-startup", "--python-exit-code", "1",
               "-P", SCRIPTS / script, "--", *params]
        subprocess.run(cmd, check=True)

    def score(folder, split):
        path = folder / f"{split}.json"
        blender("audit.py", capture, cameras, path, "--split", split, scene=folder / "scene.blend")
        report = json.loads(path.read_text())
        frames = [r["frame"] for r in report["masks"]]
        if frames != ([10, 11] if split == "working" else [12]):
            raise RuntimeError(f"Unexpected {split} frames {frames}")
        distance = report["scan_to_mesh_m"]["p50"]
        iou = np.mean([r["iou"] for r in report["masks"]])
        print(f"{folder.name} {split} | median {distance:.4f} m | mean IoU {iou:.4f}", flush=True)
        return distance, iou

    original = ROOT / "examples" / "room.json"
    first, second = out / "v1", out / "v2"
    blender("build.py", original, cameras, first, "--render")
    d1, s1 = score(first, "working")

    # This fixture contains only returns from the two cabinet sides.
    parts = json.loads(original.read_text())
    x = np.load(capture / "xyz.npy")[:, 0]
    cabinet = next(p for p in parts if p["id"] == 3)
    cabinet["center"][0] = float((x.min() + x.max()) / 2)
    candidate = out / "candidate.json"
    candidate.write_text(json.dumps(parts, indent=2))
    blender("build.py", candidate, cameras, second, "--render")
    d2, s2 = score(second, "working")
    if not (abs(d1 - .12) < 1e-5 and d2 < 1e-5 and s1 < .9 and s2 == 1):
        raise RuntimeError("Unexpected working metrics")
    _, final = score(second, "reserved")
    if final != 1:
        raise RuntimeError("Unexpected reserved IoU")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blender", default="blender")
    run(parser.parse_args())
