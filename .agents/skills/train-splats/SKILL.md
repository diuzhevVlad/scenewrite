---
name: train-splats
description: Plan or run a Gaussian splatting reference with an existing trainer and calibrated observations. Use for novel-view checks, camera coverage diagnosis and comparisons with editable geometry.
---

# Train a visual reference

Work with a locally available trainer and record its version, configuration, seed and output coordinate transform. SceneWrite provides the [camera contract](../../../docs/cameras.md#capture-contract). Use the built-in flight trainer for synthetic pinhole views. Use a compatible external trainer for raw captures.

- Use separate models for recordings with changed lighting, open doors or moved furniture. Start with one overlapping segment. Preserve metres and the same world frame as the mesh. Invert c2w for a renderer expecting world-to-camera matrices.
- Initialize from a cropped and downsampled cloud. Check real visibility before projecting training colours. Use working frames for colour, depth supervision and pose optimization. Keep unmodified poses for matched comparisons.
- Evaluate the exported scene after reloading it. Render working and reserved views separately, with the original camera intrinsics and pixel convention. Report raw poses and any pose-adjusted results separately. Compare against a nearest training image and an editable-scene render. Inspect the worst segment as well as mean PSNR and SSIM.
- Test a smooth path near the capture, then change height or lateral offset one variable at a time. Record distance and viewing direction to training cameras. Check missing surfaces and floating detail. Without a photograph on the novel route this is a visual stress test.
- Use splats to guide appearance. Keep calibrated geometry as the source for collision surfaces and simulated landmark coordinates.

For a static Blender teacher, use the [flight recipe](../../../docs/flight.md). Run `flight coverage` on a development path before rendering training views. Keep the training run fixed across pure and hybrid playback. Report timing with resolution, whole-frame and region errors, held-out camera separation and the worst visible failure. Keep the source mesh with inferred closures documented.

## Local handoff

Use a distinct splats run for each training attempt. Reference the exact registered capture. Record the trainer version, seed, split, world normalization and checkpoints. Render evaluation views in a separate run so the selected model stays frozen. See [pipeline recipes](../../../docs/pipelines.md).
