# SceneWrite

Build editable Blender scenes from registered cameras and scans, then measure which changes improve the reconstruction.

SceneWrite is a small workspace for coding agents and humans. It combines a robotics camera convention with an object-by-object review loop. Each revision leaves behind a Blender file, calibrated views and a JSON report.

## Try it in one command

Use Python 3.10+ with NumPy and Blender on PATH. The example runs offline on CPU. It was tested with Blender 4.2 and 5.3.

```bash
python3 examples/demo.py work/first
```

If needed, install NumPy in your Python environment with `python3 -m pip install numpy`. Pass `--blender /path/to/blender` to choose another executable. Use a fresh output directory for each run.

The example generates an artificial scan and three camera views of a cabinet. The starting model is 12 cm too far to the right. Two working views guide the comparison. The script estimates the centre from the two scanned sides, rebuilds the scene and checks a third view after the edit.

| Revision | Median scan-to-mesh distance | Mean cabinet silhouette IoU |
|---|---:|---:|
| Initial, two working views | 0.120 m | 0.815 |
| Corrected, same views | 0.000 m | 1.000 |
| Corrected, reserved view | Same scan | 1.000 |

Open `work/first/v2/scene.blend`, compare the `view-10.png` renders under `v1/` and `v2/`, and inspect `v2/reserved.json`. This exact result comes from a noise-free fixture with known correspondences. The correction assumes both observed side panels belong to a single cabinet.

## Project skills

Open the repository as a workspace. The skills live in [`.agents/skills/`](.agents/skills) and can also be read as standalone procedures.

| Skill | When to use it |
|---|---|
| [`$prepare-capture`](.agents/skills/prepare-capture/SKILL.md) | Align sensor clocks, camera frames and metric evidence |
| [`$reconstruct-scene`](.agents/skills/reconstruct-scene/SKILL.md) | Block out rooms, model parts and refine appearance |
| [`$verify-scene`](.agents/skills/verify-scene/SKILL.md) | Check projections, part silhouettes and geometric residuals |
| [`$train-splats`](.agents/skills/train-splats/SKILL.md) | Plan and evaluate an optional 3D Gaussian reference with an external trainer |

A useful first request is *Use $verify-scene to compare the two revisions in work/first. Identify the changed object and explain what the reserved result establishes.*

## Capture contract

Start after registration. Use your existing SLAM or SfM system to supply camera poses. Keep your original recordings local. For each fixed, rectified pinhole camera, put the following files under a capture directory.

| File | Contents |
|---|---|
| `config.json` | `{"size": [width, height]}` in pixels |
| `poses.npz` | `K` (3×3), `c2w` (N×4×4), `time` (increasing seconds), `frame` (unique integer IDs), `hold` (0 working, positive reserved group) |
| `xyz.npy` | Optional M×3 metric points in the same world frame as the cameras |
| `rgb.npy` | Optional N×H×W×3 uint8 reference RGB. The exporter checks its shape and leaves images local. |
| `<frame>-<part>.npy` | Optional H×W boolean mask of one visible part per frame. Use the original frame ID and positive part ID. |

Use OpenCV optical axes, X right, Y down, Z forward. The top-left pixel centre is (0, 0). The Blender camera matrix is `c2w @ diag(1, -1, -1, 1)`. The builder tests projected rays against Blender's own camera model. Real-world scale still needs independent verification.

## Compare revisions

Run from the repository root. Start with [room.json](examples/room.json) and adapt its parts to your scene. Each box has a stable integer ID, a name, centre and full dimensions in metres, and linear RGB colour. Extend the geometry in Blender or Python while preserving the `part_id` custom property. For an existing scene, retain the calibrated `view-<frame>` cameras.

```bash
mkdir -p work
python3 scripts/prepare.py data/capture work/cameras.json
blender -b --factory-startup --python-exit-code 1 -P scripts/build.py -- \
  examples/room.json work/cameras.json work/v1 --render
blender -b work/v1/scene.blend --python-exit-code 1 -P scripts/audit.py -- \
  data/capture work/cameras.json work/v1/working.json
```

Omit `--render` to skip preview images. Use another output directory for each candidate. Once the model is frozen, run the audit with a fresh output filename and `--split reserved`.

- The scan score measures one-way distance to the nearest evaluated mesh. It can miss extra surfaces. The same scan is used in both splits.
- The mask score measures intersection over union (IoU) with the first opaque mesh hit at each pixel. Empty unions produce JSON null. Unlabeled meshes occlude labeled parts. Glass, instances, curves, render visibility overrides and animated geometry require separate handling.
- Mask evaluation uses CPU ray casting. Start with a few relevant views. The default audit reads working masks only. Missing masks produce no per-part scores.
- Independent accuracy claims require control data excluded from fitting. Image agreement and this synthetic example cannot establish real localization accuracy.

## Scope and credits

The included scripts handle camera export, editable box geometry, matched renders and geometric audits. ROS decoding, SLAM, splat training and BlenderProc dataset generation remain external workflows.

Inspired by [Mistral-Yu's Blender reconstruction workflow](https://github.com/Mistral-Yu/llm-assisted-3d-reconstruction-in-blender), particularly its part-level review and separation of working and reserved views. The example and implementation here are self-contained.

[MIT license](LICENSE)
