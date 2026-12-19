---
name: prepare-capture
description: Prepare registered cameras and scan evidence for SceneWrite from ROS bags, SfM, RGB-D or an existing trajectory. Use for synchronization, frame conversion, coverage planning and capture validation.
---

# Prepare a capture

Use the repository's [capture contract](../../../docs/cameras.md#capture-contract). Preserve the source timestamps and frame IDs alongside each export.

- Split the data before registration if an independent test is needed. If a SLAM graph or scan spans the split, disclose that dependence. Prefer continuous intervals or a separate pass over scattered adjacent frames.
- Pick a metric world frame. Verify scale against a known distance, or mark the model scale as provisional. Transform both cloud and poses by the same world alignment. Check seams in overlaps, at loop closures and across transitions. Test scale along every weakly constrained axis.
- Use exposure time when available. Interpolate translation and rotation (SLERP) within the valid time range. Check several moving views in both directions for delay. On a moving head interpolate each dynamic link. For world_from_camera compose world_from_lidar × inverse(base_from_lidar) × base_from_camera.
- Rectify once, accounting for cropping or resizing in K. Project static landmarks onto the actual pixels before modeling. A small timestamp gap alone says little about calibration.
- Inspect coverage from multiple viewpoints for each important surface. Close camera centres can still see different objects. Record gaps, time offsets and calibration assumptions with the run.

## Plan the working set

For [AHA-3D](../../../docs/reconstruction.md), use a registered capture for metric XYZ and calibrated views. Use Pi3X mode only with a prepared working bundle. Exclude evaluation frames before preparing it. Run `scenewrite -p PROJECT reconstruct --capture @name --dry-run` with the intended geometry and sampling options. Inspect evidence.json and sampled images. Check coverage by region, direction and object, including occluded sides. Change the selection if sparse coverage, repetition or motion leaves a gap. Keep separate states when the environment changes.

## Local handoff

Register each session and calibration separately. Export cameras as a new poses run. Keep timing diagnostics, transforms, clock domains and rejected frames with their source stage. See [pipeline recipes](../../../docs/pipelines.md).
