"""Small CUDA and EGL integration test on the corrected cabinet from demo.py."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scenewrite import flight, workspace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cabinet", type=Path, help="Successful examples/demo.py workspace")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.cabinet.resolve()
    out = args.output.resolve()
    scene = workspace.resolve(source, "@build-002/model/scene.blend")
    cameras = workspace.resolve(source, "@poses-001/cameras.json")
    workspace.init(out)
    workspace.add(out, "scene", scene, "blend", "room (m)", "Corrected cabinet")
    workspace.add(out, "camera-set", cameras, "cameras", "room (m)", "Keep hold groups")
    layout = out / "layout.json"
    layout.write_text(json.dumps({"fps": 12, "parts": [{"id": "cabinet-demo"}]}))
    workspace.add(out, "layout", layout, "layout", "room (m)", "One static part")
    model = json.loads(cameras.read_text())
    first = next(v for v in model["views"] if not v["hold"])
    camera = np.repeat(np.array(first["c2w"], dtype=float)[None], 12, axis=0)
    camera[:, 0, 3] = np.linspace(-0.4, 0.4, len(camera))
    camera[:, 1, 3] += 0.25
    path = out / "path.npz"
    np.savez(path, c2w=camera, focal=np.full(len(camera), 0.75))
    workspace.add(out, "path", path, "path", "room (m)", "Synthetic lateral translation")

    def step(stage, *inputs):
        if flight.run(out, stage, list(inputs)):
            raise SystemExit(f"Inspect the {stage} log under {out}/runs")

    step("pool", "@camera-set")
    step("assemble", "@layout", "@path", "@scene")
    mesh = "@assemble-001/mesh.npz"
    blend = "@assemble-001/scene.blend"
    step("extract", blend)
    with np.load(workspace.resolve(out, "@extract-001/path.npz")) as recovered:
        np.testing.assert_allclose(recovered["c2w"], camera, atol=1e-6)
        np.testing.assert_allclose(recovered["focal"], 0.75, atol=1e-6)
    step("split", mesh, "@pool-001/pool.npz", "@path", "@pool-001/probe.npz", "--gap", "0.20")
    step("coverage", mesh, "@split-001/train.npz", "@path")
    step("views", blend, "@split-001/train.npz", "--width", "320", "--samples", "3")
    step(
        "train",
        mesh,
        "@views-001",
        "--epochs",
        "6",
        "--limit",
        "25000",
        "--stride",
        "2",
        "--degree",
        "1",
    )
    step("views", blend, "@path", "--width", "320", "--samples", "4", "--stride", "4")
    step("video", "@views-002", "--hz", "3")
    opts = ["@train-001/field.npz", "@path", "--width", "320", "--fps", "12", "--stride", "4"]
    step("play", *opts)
    step("play", *opts, "--hybrid", mesh, "@views-001")
    step("compare", "@views-002", "@views-001", "@play-001", "@play-002", "--surfaces", mesh)
    print(out / "INDEX.md")


if __name__ == "__main__":
    main()
