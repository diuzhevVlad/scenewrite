# From calibrated views to an editable scene

[Quickstart](../README.md) · [Capture contract](cameras.md) · [Optional tools](tools.md) · [Validation](validation.md)

Use `reconstruct` for one static space or a coherent group of objects. Start with aligned observations. Use `evaluate` independently on any trusted Blender scene in the same frame. The workspace CLI can also run other tools through [registered stages](pipelines.md).

## Try a complete project

The source checkout includes a [small synthetic display](../examples/exhibit.py) with ten calibrated views, nonconsecutive image IDs and laser-like returns from just the eight working views. It requires no private data. Use Linux x86_64 with Python 3.10–3.14 for the CLI, Git, uv and Blender on PATH. The backend runs in its own Python 3.12 environment. The commands below assume an activated CLI environment.

```bash
uv sync --locked
source .venv/bin/activate
scenewrite setup aha3d
scenewrite doctor blender aha3d --json
scenewrite init work/display
python examples/exhibit.py work/display/data/capture
scenewrite -p work/display add capture work/display/data/capture --kind capture --frame "Z up, metres"
scenewrite -p work/display reconstruct --workers 1 --dry-run
```

The plan writes real working images, a sparse reference, a camera manifest, settings and the native AHA plan under `runs/plan-001/output/`. Check the image orientations, coverage per view in `evidence.json` and warnings in `check.log`. No agents start during planning.

**Before a live run** install and authenticate the Codex CLI, check access to the configured model, and provide Xvfb, a Vulkan-capable Blender 5.x and a working graphics driver. The tested host used an NVIDIA GPU. Set `SCENEWRITE_BLENDER` to an absolute executable if needed. Live AHA agents inspect images, can execute tools and send evidence to the configured model service. Only use authorized data and environments. A run can consume significant model quota, time and scratch space. Parallel workers increase usage. Keep credentials outside project files, instructions and CLI arguments.

```bash
scenewrite -p work/display reconstruct --workers 1
scenewrite -p work/display evaluate --depth
scenewrite -p work/display status
```

Open `runs/reconstruct-001/output/scene.blend` and `runs/evaluate-001/output/index.html`. The latter pairs each reserved photograph with its render. A live run builds fresh inputs from the registered source. Repeat your plan options and keep that source unchanged. The commands create tracked stages themselves.

## Choose the input

| Starting point | Register as `@capture` | How to run |
|---|---|---|
| Robot or RGB-D sequence | One [capture directory](cameras.md#capture-contract) with config.json, poses.npz, rgb.npy and xyz.npy | `reconstruct --geometry glim` for a GLIM map or the default `registered` for other metric maps |
| Registered photographs | A directory with SceneWrite cameras.json, rectified image files under their relative paths, and aligned xyz.npy | `reconstruct` |
| Prepared [AHA-3D](https://github.com/KevinXu02/aha-3d) / Pi3X results | Working-only cameras.json and observations.json plus reference_samples.npz or predictions.npz and the associated native metadata. Without observations.json AHA extracts frames from the original media referenced by inputs.json | `reconstruct --geometry pi3x` |
| Existing .blend | Register the scene separately, along with a capture containing reserved views. RGB comparison can omit xyz.npy | `evaluate --scene @baseline` |

For registered photographs, place the rectified photographs under a dedicated folder such as `data/site`. The image names in the camera model must resolve inside that folder. Export cameras there, then supply the scan in **the same metric world frame**. Rotate or scale the scan separately when necessary. Use a known metric scale. The example assumes the source is already metric.

```bash
scenewrite cameras sparse/0 data/site/cameras.json --format colmap --scale 1 --reserve 17 42
scenewrite init work/site
scenewrite -p work/site add capture data/site --kind capture --frame "survey frame, metres"
scenewrite -p work/site reconstruct --max-views 24 --max-edge 960 --dry-run
```

For Nerfstudio replace the source with transforms.json and use `--format nerfstudio`. Preserve file extensions and relative names. Images are read as stored. Apply rotation and lens correction before registration. With NumPy inputs, row order binds photos, camera poses and times. With JSON, keep unique source IDs even for unordered collections. AHA needs increasing IDs, so the adapter maps them to sequential IDs when necessary and records the original IDs in evidence.json. Missing timestamps remain unspecified.

**GLIM and Pi3X describe input provenance.** The GLIM option consumes exported poses and an aligned XYZ array. [Run SLAM separately](tools.md#glim-mapping) and apply sensor calibration and time alignment first. Pi3X mode consumes a prepared bundle. You are responsible for its working split and scale. The adapter does not estimate camera poses, train splats, run Pi3X inference or fuse learned depths with LiDAR. For Pi3X evaluation supply a separate `--capture @validation` with reserved cameras in the same coordinate system.

## Choose the reconstruction strategy

- Start with one region in a single static state. For a route across several spaces, give overlapping regions distinct input IDs, keep the same world frame and check the seams. For a freestanding object or incomplete exterior, leave room shell fitting off. AHA targets mostly indoor scenes. Generalization to outdoor sites is unverified.
- Use `--capture @name` to select another registered input or successful run artifact. The default is `@capture`. Use `--stride N` to subsample **after** excluding all positive hold groups. The adapter then takes up to `--max-views` evenly spaced views (default 48). It needs at least two. The 48 megapixel total budget limits memory for dense interchange arrays. `--max-edge` shrinks only working views, updating K including the half-pixel offset. Subsampling and resizing apply before bundle creation, never to prepared Pi3X results.
- Each working camera projects metric XYZ into its rectified raster. The nearest point beyond `--near` (0.12 m by default) wins. Points behind a local depth edge are suppressed using a 5 × 5 minimum and a tolerance of 4.5% plus 35 mm. Gaps remain unknown. Check thin surfaces, vegetation, mirrors and glass manually.
- Geometry defaults to one controller and one refinement round. Use `--workers 2` for experimental parallel geometry at higher cost. Set `--model` to a model available to your Codex CLI. The default comes from the pinned upstream preset. Appearance uses a separate session and selective fitting on up to six working views. Model output can differ between runs.
- Register an optional short text file with `add brief ... --kind instructions` and pass `--brief @brief`. Include measured constraints, changing elements to omit, ambiguous surfaces to preserve and intended viewing distances. Keep hidden references and acceptance answers out of the brief. See [agent guidance](../.agents/skills/reconstruct-scene/SKILL.md).
- Inspect `output/config.json`, `runtime.json`, `evidence.json`, `plan.json`, `native/` and `result.json`. Partial geometry, failed checks or missing scene files do not produce a successful reconstruction. AHA diagnostics can contain private paths and photographs. Keep the whole project private. An interrupted attempt stays in its own directory. Retry in a fresh run or inspect AHA's native recovery state first. SceneWrite does not automatically unlock or retry billed decisions.

## Enable SAM3 for indoor structure

`--sam3` adds a separate floor, wall and ceiling fit before detailed modeling. Use it when the room enclosure is visible and measured. Compare with a run without it. Mask boundaries and inferred wall extensions can be wrong.

```bash
scenewrite setup sam3
.tools/sam3/bin/hf auth login
scenewrite setup sam3 --weights
scenewrite doctor sam3 --json
scenewrite -p work/site reconstruct --sam3 --max-views 24 --max-edge 960 --dry-run
```

Request access to [facebook/sam3](https://huggingface.co/facebook/sam3) first. Use the local Hub prompt. The example uses the default source checkout tool directory. The explicit weights option downloads the pinned checkpoint (3.45 GB) and verifies SHA-256. A fresh CUDA PyTorch installation needs several additional gigabytes. The runtime probe checks CUDA, imports and vocabulary and reports checkpoint presence. The older `sam` profile is for box prompts.

To reuse installations, set absolute paths in `SCENEWRITE_AHA3D_PYTHON`, `SCENEWRITE_SAM3_PYTHON` and `SCENEWRITE_SAM3_CHECKPOINT` as applicable. Setup skips package installation for overridden interpreters. AHA requires an editable source checkout with its tools, pipeline extras, PyYAML and scikit-image. See [pins](../scenewrite/backends.py) and the respective upstream licenses. For native commands use `scenewrite tool aha3d -- --help` or `scenewrite tool sam3 -- script.py`.

## Verify a revision

```bash
scenewrite -p work/display evaluate --scene @reconstruct-001/scene.blend --frames 56 91 --depth
```

An omitted scene selects the most recent successful reconstruction, ignoring plans and failed attempts. A SceneWrite reconstruction carries its original capture reference. For other scenes provide `@capture` or choose `--capture @name`. Select **source IDs** from positive hold groups. The default uses all reserved views. For a separate validation pass, `evaluate` accepts a capture with every hold group positive. Keep the validation cameras in the same world frame. Record shared SLAM, scan or alignment evidence.

Cycles renders a fixed scene state using calibrated cameras, 16 samples, CPU and each scene's own global color settings. Use `--samples` and `--device OPTIX` or another supported Cycles device as appropriate. The generated index, views.csv and metrics.json report RGB MAE, PSNR and SSIM. Exact matches have infinite PSNR, stored as JSON null including the mean. Depth compares visible scan samples to the first evaluated Blender geometry hit along each sample ray. It reports hit counts and the median of per-view median absolute Z differences in millimetres. Misses are excluded and views with no hit have null depth. Viewport visibility, transparent surfaces and hidden render helpers can change ray intersections. Always inspect coverage. This check uses reserved cameras, unlike a fit score on working views. It cannot certify XY localization accuracy or human perception of realism.
