---
name: reconstruct-scene
description: Construct or refine editable Blender geometry from aligned scans and photographs in SceneWrite. Use for measured room layouts, object placement, materials, lights and calibrated synthetic views.
---

# Reconstruct a scene

## Choose a path

- For aligned observations, follow the [AHA-3D recipe](../../../docs/reconstruction.md). Inspect the dry run before spending model quota. Use the same options for the live run. Keep source IDs and world coordinates stable. Give each coherent region a short registered `--brief` with measured constraints, priority surfaces, dynamic exclusions and unresolved questions. Check overlap before merging regions.
- For partial scans, standalone objects and open sites, leave shell fitting off. For enclosed spaces with clear multi-view support, compare an optional `--sam3` candidate with the default on working views. Never infer a floor or enclosure solely from the capture device.
- Check `result.json` and native reports. Inspect unresolved findings, missing coverage, texture dependencies and editability. Treat generated geometry as a candidate. Record remaining uncertainty even if the native review passes.
- For a small controlled revision, start from [the blockout example](../../../examples/room.json) or a saved editable scene.

Use [flight assemble or extract](../../../docs/flight.md) for registered static parts or an animated Blender camera. Verify the reloaded camera path and record inferred connections, linked assets and geometry limitations.

## Modeling checks

Keep one stable numeric part_id per object or logical assembly. Track each part's supporting frames, measured dimensions, inferred dimensions and uncertainties in a local table.

1. Identify fixed anchors and test their dimensions against several viewpoints. For interiors estimate floor, ceiling, long walls and openings from several height slices. Check wall thickness and door clearance from both sides. Preserve disagreement between sessions as alternate states when furniture moved.
2. Build large objects before detailing them. The repository builder creates axis-aligned boxes. For rotated or curved parts, edit a copy in Blender or extend the generator. Preserve part_id and the calibrated cameras.
3. Render working views with identical projection and compare contacts and silhouettes before adjusting textures. Check an oblique view for depth errors invisible head-on. Preserve dimensions supported by the scan.
4. For materials, project only unobstructed patches onto UVs. Inspect a second angle for baked reflections or shadows. Record light placement separately from material colour.
5. For synthetic datasets export the exact K, OpenCV camera-to-world pose, units, frame ID and depth convention. Distinguish camera Z from ray length. Treat first-surface depth through glass separately. Check known 3D corners against rendered pixels.

Keep the reference scan out of the production mesh. Reopen the saved file and verify that it renders with reference layers removed.

## Local handoff

Reference registered cameras and versioned parts by ID. Use a new build run for each revision. For manual Blender edits, save a copy and register it with a note linking the parent scene. See [pipeline recipes](../../../docs/pipelines.md).
