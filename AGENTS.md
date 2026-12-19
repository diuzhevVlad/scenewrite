# SceneWrite

Use the relevant [project skill](.agents/skills/) for captures, modeling, splats and verification. See the [camera contract](docs/cameras.md#capture-contract) and [pipeline recipes](docs/pipelines.md).

## Choose tools

- Read [optional environments](docs/tools.md). Run `scenewrite doctor TOOL --json` for the relevant profile. Use `setup TOOL --dry-run` to see the isolated installation plan. Keep external packages out of the core environment. Download checkpoints only when needed.
- Confirm real capabilities with a small run. The BlenderProc version check tests its launcher, the SAM check tests the runtime, and the GLIM check tests the container. For fitting, distinguish generated labels from measured evidence. See [fitting](docs/fitting.md).
- For a nested step use `scenewrite -p PROJECT run STAGE --expect FILE -- scenewrite tool PROFILE -- ...`. Register the script and its inputs before the run. Record tool versions and model identifiers in the notes.

## Start or resume

- For an existing target read its INDEX.md and NOTES.md, then the relevant run manifests and notes. Refresh with `scenewrite -p PROJECT status`. Confirm the verified baseline, coordinate frame, units and reserved views before continuing.
- Prefer one local project per target. Use `scenewrite init work/NAME` for a new target. Register sources with `add`. Existing bags, maps, calibrated views and Gaussian models can enter at different stages. Keep originals untouched and avoid copying large files.
- Keep reusable code in the repository. Keep project-specific adapters, configs and private assets inside the ignored project, with registered names. Keep external tools in their own environments.

## Run and document

- For [AHA-3D or calibrated evaluation](docs/reconstruction.md), use the built-in tracked commands directly. Plan locally first. Live reconstruction uses an external model service and executes tools. Respect the project's data permissions and compute budget. Keep scene-specific instructions in a registered brief. Never include withheld answers.
- For other commands producing intermediate artifacts use `scenewrite -p PROJECT run STAGE --expect FILE -- COMMAND ...`. Refer to exact inputs and successful revisions as separate arguments such as `@capture` or `@slam-001/map`. Preserve the previous output. Record manual edits as new inputs with their parent and purpose.
- Direct native outputs into the run working directory. Limit scratch to disposable data. Keep logs, effective configuration, transforms, splits, checkpoints and metrics with their stage. Avoid arbitrary files in the repository root.
- Put interpretation in the run's NOTES.md. Include assumptions, tool versions or environment, observations, acceptance decision, uncertainty and next action. Summarize the selected baseline and outstanding issues in project NOTES.md. INDEX.md is generated.
- Freeze a candidate before opening reserved views. Document shared evidence and any validation view used to revise the candidate. Keep recordings, scans, weights, credentials, derived images and private paths out of commits.

## Test code changes

Run `python -m unittest discover -s tests` for the CLI and capture adapters. For Blender changes run `python examples/demo.py work/check-01` with a fresh destination.
