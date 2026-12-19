# Cameras and scene geometry

## Capture contract

The runner can track arbitrary formats. The Blender camera bridge and registered reconstruction each need one fixed, rectified pinhole camera per export. It produces JSON with `size`, `K` and `views`. Each view has a unique integer `id`, a 4×4 `c2w` matrix and `hold` (0 working, positive reserved group). Image names and timestamps are retained where supported.

| Source | Input to `scenewrite cameras` | Details |
|---|---|---|
| Robot capture | Directory with `config.json` and `poses.npz` | Metric world frame, timestamped poses and split |
| [COLMAP text](https://colmap.github.io/format.html) | Directory with `cameras.txt` and `images.txt` | Single PINHOLE or SIMPLE_PINHOLE. Image IDs preserved, world-to-camera inverted, [pixel centres](https://colmap.github.io/tutorial.html) shifted by −0.5 |
| [Nerfstudio](https://docs.nerf.studio/quickstart/data_conventions.html) | `transforms.json` with global w, h, fl_x, fl_y, cx, cy | Rectified OPENCV or PINHOLE. Flip camera Y and Z. IDs follow zero-based frame order. Explicit train, validation and test filename lists are respected |
| SceneWrite | Camera JSON file | Validate or reserve additional views without changing existing hold groups |

Use `--format npz|colmap|nerfstudio|json` for ambiguous inputs. COLMAP and Nerfstudio require `--scale` in metres per source unit. This scales camera translations only. Apply the same transform to all geometry separately. Unknown scale supports a visual preview only. Use `--reserve 7 11` to hold out extra frame IDs. No timestamps are invented for photo collections.

**NumPy capture files**

| File | Contents |
|---|---|
| `config.json` | `{"size": [width, height]}` in pixels |
| `poses.npz` | `K` (3×3), `c2w` (N×4×4), `time` (increasing seconds), `frame` (integer IDs), `hold` (integer groups) |
| `xyz.npy` | Optional M×3 scan points in metres in the camera world frame |
| `rgb.npy` | Optional N×H×W×3 uint8 reference RGB. Only the array shape and type are checked |
| `<frame>-<part>.npy` | Optional H×W boolean visible mask for one positive part ID and original frame ID |

Use OpenCV optical axes, X right, Y down, Z forward. The top-left pixel centre is (0, 0). Blender receives `c2w @ diag(1, -1, -1, 1)`. The builder checks projection against Blender.

## Compare revisions

[Build and audit commands](pipelines.md#editable-mesh-and-audit) use [room.json](../examples/room.json) as a starting point. Each box has a stable numeric ID, a name, centre and full dimensions in metres, and linear RGB colour. Preserve `part_id` and `view-<frame>` cameras when editing a copy.

- One-way scan distance can miss extra surfaces. The same scan is used in both splits.
- Visible-mask IoU compares first opaque mesh hits at pixel centres. Unlabeled geometry occludes labeled parts. Both masks empty yields null. Missing masks yield no score. Glass, instances, curves, render visibility overrides and animation require separate handling.
- Use working masks during development. Evaluate reserved masks after freezing a candidate. If the registration used scans from the reserved interval, document the dependency.
