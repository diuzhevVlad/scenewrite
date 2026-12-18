# SceneWrite

A local workspace for reconstructing editable Blender scenes and checking them against camera views and scans.

Start with a bag, registered photographs, a SLAM map or a trained Gaussian scene. Keep each tool's native files. Give a run named inputs and known outputs, then follow its links back to the data and decisions behind it. [Pipeline recipes](docs/pipelines.md) · [Agent instructions](AGENTS.md)

## Try the offline demo

From a checkout, use Python 3.10+ and Blender on PATH. With [uv](https://docs.astral.sh/uv/) installed, run

```bash
uv run --locked python examples/demo.py work/first
uv run --locked scenewrite -p work/first status
```

Alternatively use a standard virtual environment. The project needs only NumPy. Blender uses its own Python.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/demo.py work/first
```

Choose one setup and a new destination. Installation may download packages. The demo itself runs on CPU with synthetic data. Use `--blender /path/to/blender` to choose another executable. On Windows activate with `.venv\Scripts\Activate.ps1`. The command examples below assume the environment is active. The Python tests cover 3.10–3.14 on Linux. The demo has run with Blender 4.2 and 5.3.

Open **`work/first/INDEX.md`** for the run history, **`NOTES.md`** for the findings and **`runs/build-002/output/model/scene.blend`** for the corrected scene.

The initial cabinet is 12 cm too far right. The demo estimates its centre from simulated returns on its two sides, renders the revised geometry, compares two working views and checks a third reserved view.

| Revision | Median scan-to-mesh distance | Mean cabinet silhouette IoU |
|---|---:|---:|
| Initial, working | 0.120 m | 0.815 |
| Corrected, working | 0.000 m | 1.000 |
| Corrected, reserved | Same scan | 1.000 |

The exact match depends on noise-free observations and known correspondences. Real accuracy needs independent controls.

## Organize a project

```bash
scenewrite init work/hall
scenewrite -p work/hall add capture /absolute/path/to/registered --kind npz --frame "floor A, m"
scenewrite -p work/hall run poses --expect cameras.json --frame "floor A, m" \
  -- scenewrite cameras @capture cameras.json
scenewrite -p work/hall path @poses-001/cameras.json
scenewrite -p work/hall status
```

The example accepts the demo's `work/first/data/capture` in place of the absolute path. Inside the project folder omit `-p work/hall`. Registering a directory creates a local reference with no copy. Repeating the command creates `poses-002`. Point downstream stages at the exact revision you verified.

```text
work/hall/
  project.json          workspace schema and creation time
  INDEX.md              regenerated links, states and declared artifacts
  NOTES.md              human and agent decisions, preserved across commands
  inputs/capture.json   source path, kind, frame and fingerprint
  data/                 optional local source files
  runs/poses-001/
    run.json            command, inputs, UTC times, exit status, output inventory
    run.log             combined stdout and stderr
    NOTES.md            assumptions, findings, decision and follow-up
    output/             command working directory, native artifacts
    scratch/            disposable files when requested by the tool
```

The runner passes arguments directly without a shell. Arguments beginning with `@` resolve to real paths. Use `@@` for a literal leading at sign. Use absolute paths or register scripts and configuration files. See [running external tools](docs/pipelines.md#running-external-tools) for how to branch, retry and keep large runs manageable.

## Capture contract

The runner can track arbitrary formats. Only the Blender camera bridge needs one fixed, rectified pinhole camera per export. It produces JSON with `size`, `K` and `views`. Each view has a unique integer `id`, a 4×4 `c2w` matrix and `hold` (0 working, positive reserved group). Image names and timestamps are retained where supported.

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

[Build and audit commands](docs/pipelines.md#editable-mesh-and-audit) use [room.json](examples/room.json) as a starting point. Each box has a stable numeric ID, a name, centre and full dimensions in metres, and linear RGB colour. Preserve `part_id` and `view-<frame>` cameras when editing a copy.

- One-way scan distance can miss extra surfaces. The same scan is used in both splits.
- Visible-mask IoU compares first opaque mesh hits at pixel centres. Unlabeled geometry occludes labeled parts. Both masks empty yields null. Missing masks yield no score. Glass, instances, curves, render visibility overrides and animation require separate handling.
- Use working masks during development. Evaluate reserved masks after freezing a candidate. If the registration used scans from the reserved interval, document the dependency.

## Project skills

| Skill | Purpose |
|---|---|
| [`$prepare-capture`](.agents/skills/prepare-capture/SKILL.md) | Align sensor clocks, camera frames and metric evidence |
| [`$reconstruct-scene`](.agents/skills/reconstruct-scene/SKILL.md) | Block out rooms, model parts and refine appearance |
| [`$verify-scene`](.agents/skills/verify-scene/SKILL.md) | Check projections, part silhouettes and geometric residuals |
| [`$train-splats`](.agents/skills/train-splats/SKILL.md) | Plan and evaluate a Gaussian reference with an external trainer |

ROS decoding, SLAM, splat training and BlenderProc remain external. The wheel contains the CLI and camera adapters. Use the repository checkout for the Blender scripts, demo and agent skills. Run tests with `python -m unittest discover -s tests`.

Inspired by [Mistral-Yu's Blender reconstruction workflow](https://github.com/Mistral-Yu/llm-assisted-3d-reconstruction-in-blender), particularly its part-level review and separation of working and reserved views. [MIT license](LICENSE)
