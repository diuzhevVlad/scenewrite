![SceneWrite — From observations to editable scenes](docs/assets/scenewrite.svg)

**Build an editable Blender scene from registered photos or robot scans.** Check where the geometry disagrees with the evidence, change one object and compare both versions from the same cameras.

[Quickstart](docs/guide.md) · [Optional tools](docs/tools.md) · [Camera formats](docs/cameras.md) · [Pipeline recipes](docs/pipelines.md) · [Agent skills](docs/guide.md#project-skills) · [Contribute](CONTRIBUTING.md)

### Try it on a cabinet

The cabinet starts **12 cm too far to the right**. The demo uses a synthetic scan to move it back, then checks the result from a camera held out of the edit.

From a checkout with [uv](https://docs.astral.sh/uv/) and Blender on PATH, run

```bash
uv run --locked python examples/demo.py work/first
```

Open **`work/first/INDEX.md`** for the editable scenes, renders and scores. The demo runs on CPU. [Using pip instead?](docs/guide.md#try-the-offline-demo)

### Bring your own data

Start with a [robot recording, photo reconstruction or existing map](docs/pipelines.md). Each run keeps its own inputs, outputs, log and notes. You can trace a result back to its source without copying the original recordings.

```bash
uv run --locked scenewrite doctor
uv run --locked scenewrite setup rosbags colmap
```

[Reconstruct with AHA-3D](docs/reconstruction.md) from calibrated photos and a scan, or a prepared Pi3X bundle. Preview the inputs locally with `reconstruct --dry-run`. Live runs use Codex. [Evaluate a saved scene](docs/reconstruction.md#verify-a-revision) against reserved views without starting an agent. [See the validation results](docs/validation.md).

[Compare Cycles, 3DGS and mesh-guided playback](docs/flight.md) on a held-out camera path.

[BlenderProc, SAM, GLIM and gsplat](docs/tools.md) are optional. [See how geometry and appearance are checked](docs/fitting.md).

### Contribute

Found a difficult scene or a tool that fails on your machine? [Report it](https://github.com/diuzhevVlad/scenewrite/issues/new) or [start with a small test or adapter](CONTRIBUTING.md). See the [box fitting benchmark](docs/benchmark.md) for a worked example.

[MIT](LICENSE) · [Agent instructions](AGENTS.md) · [Credits](docs/guide.md#scope-and-credits)
