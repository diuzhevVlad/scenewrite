---
name: verify-scene
description: Test SceneWrite Blender revisions against registered point clouds and visible object masks. Use to localize geometric discrepancies, compare candidates, and report limits of held-out results.
---

# Verify a scene

For a frozen scene with calibrated RGB, use [evaluate](../../../docs/reconstruction.md#verify-a-revision) with an explicit scene revision. Match camera IDs, device, render settings and color management across candidates. Add `--depth` for an aligned metric scan. Inspect image pairs, ray hit counts and errors per view and hold group. Flag low coverage, correlated views and visible failures. A low error on a handful of hits cannot establish completeness. For prepared Pi3X input, check alignment with a separately registered validation capture first.

For part-level diagnostics use [the audit command](../../../docs/pipelines.md#editable-mesh-and-audit) with the same cameras, part IDs, mask definitions and scan crop across revisions. Preserve the baseline. Compare working views first.

- Review projected static landmarks. Similar displacements on unrelated objects suggest registration, lens or timing errors. Fix those before deforming meshes.
- Rank parts by missed and extra pixels and inspect their visible boundaries in two useful views. A missing object can lower overlap for a different object through occlusion. Mark unobservable parts as unresolved.
- Check median and upper-tail point-to-mesh errors. A one-way distance ignores invented surfaces without nearby returns. Check additional geometry against free space, visibility or independent survey data where available.
- Change one supported parameter at a time. Compare the same frames, including a wider view. Retain the previous version if a gain in appearance breaks a measured constraint.
- Freeze a candidate before opening reserved masks. Any reserved view used to revise a model becomes development evidence. Report whether registration, scan, textures or hyperparameters used the same recordings.

For a real XY tolerance claim use independent check coordinates excluded from fitting, state alignment uncertainty and report horizontal residuals by region. Synthetic self-consistency, scan fit and image similarity answer different questions.

For synthetic flights, [compare raw frames](../../../docs/flight.md) with matching poses and source indices. Keep a second set of cameras unopened until the model and projection inputs are frozen. Report the worst view and label any path used for coverage tuning as development data.

## Local handoff

Use a new audit run per mesh revision and split. Link the exact camera export, reviewed evidence and mesh. Put acceptance decisions and exclusions in the run notes and update the project baseline only after review. See [pipeline recipes](../../../docs/pipelines.md).
