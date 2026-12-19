# Working with SceneWrite

[Home](../README.md) · [Install optional tools](tools.md) · [Camera formats](cameras.md) · [Reconstruction pipelines](pipelines.md)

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

The runner passes arguments directly without a shell. Arguments beginning with `@` resolve to real paths. Use `@@` for a literal leading at sign. Use absolute paths or register scripts and configuration files. See [running external tools](pipelines.md#running-external-tools) for how to branch, retry and keep large runs manageable.

## Project skills

| Skill | Purpose |
|---|---|
| [`$prepare-capture`](../.agents/skills/prepare-capture/SKILL.md) | Align sensor clocks, camera frames and metric evidence |
| [`$reconstruct-scene`](../.agents/skills/reconstruct-scene/SKILL.md) | Block out rooms, model parts and refine appearance |
| [`$verify-scene`](../.agents/skills/verify-scene/SKILL.md) | Check projections, part silhouettes and geometric residuals |
| [`$train-splats`](../.agents/skills/train-splats/SKILL.md) | Plan and evaluate a Gaussian reference with an external trainer |

## Scope and credits

See [optional environments](tools.md) for ROS decoding, SLAM, splat rasterization, masking and BlenderProc. Training requires a trainer. The wheel contains the CLI, camera adapters and [AHA integration and evaluation scripts](reconstruction.md). Use the repository checkout for the separate blockout and audit scripts, demos and agent skills. Run tests with `python -m unittest discover -s tests`.

Inspired by [Mistral-Yu's Blender reconstruction workflow](https://github.com/Mistral-Yu/llm-assisted-3d-reconstruction-in-blender), particularly its part-level review and separation of working and reserved views. [MIT license](../LICENSE)
