# Choosing a pipeline

Create a project for one reconstruction target. Name each recording, calibration and reference frame. Keep the original data format wherever the next tool already accepts it. Only convert at a boundary that requires a different representation.

| Starting point | Local inputs | Useful path |
|---|---|---|
| Robot recording | ROS bag directory, MCAP, IMU, camera stream, timestamps, TF and calibration | SLAM → registration → image poses → mesh and/or splats |
| Existing map | GLIM directory, trajectory, PLY or PCD, world transform | Register existing results directly. Add calibrated views for image comparisons |
| Photographs | Image directory, COLMAP sparse model or Nerfstudio transforms | Camera import → blockout or visual reference. Check scale first |
| RGB-D | Rectified images, depth units and depth-to-colour transform | Back-project selected depth frames into a separate cloud, compare with the baseline |
| Existing Gaussian scene | Gaussian PLY, checkpoint, configuration, coordinate transform | Render matched cameras → compare images or stress-test a path |
| Editable mesh | Blender file, object IDs, cameras and reviewed masks | Audit → revise a copy → recheck the same views |

A Gaussian PLY and an XYZ scan can have the same extension. Set `--kind` and record their distinct meanings. For TUM describe the child frame, time origin and quaternion order. For depth record ray length versus camera Z, units, invalid values and alignment. The `--frame` field documents coordinates. It does not transform them.

## Agent reconstruction and evaluation

Use the [AHA-3D recipe](reconstruction.md) for registered images with a metric point cloud, a prepared Pi3X bundle or an existing Blender scene to evaluate. The built-in commands record `plan`, `reconstruct` and `evaluate` runs directly. Use an explicit revision like `@reconstruct-001/scene.blend` for comparisons. Keep independent regions, states and calibration changes in separate registered inputs.

## Synthetic flights

[Assemble registered scenes and compare three renderers](flight.md) with a disjoint training pool, a test trajectory and separate probe cameras.

## Running external tools

Use an activated SceneWrite environment from the repository root. Start a project with `scenewrite init work/site`. For the bundled GLIM runner see [GLIM mapping](tools.md#glim-mapping). The following examples show the **interface to your own tools**. Replace paths and commands with the ones your installed packages support. For synthetic Gaussian training, use the dedicated flight commands above.

```bash
scenewrite -p work/site add bag /archive/pass-01 --kind rosbag2 --note "First pass"
scenewrite -p work/site add rig /archive/calibration.yaml --kind calibration
scenewrite -p work/site add tools /absolute/path/to/your/adapters --kind scripts
scenewrite -p work/site run slam --frame "lidar map, m" --expect map/trajectory.tum \
  -- /opt/ros-env/bin/python @tools/map.py @bag @rig map
scenewrite -p work/site run register --frame "site, m" --expect registered/poses.npz \
  -- /opt/ros-env/bin/python @tools/register.py @bag @rig @slam-001/map registered
scenewrite -p work/site run poses --frame "site, m" --expect cameras.json \
  -- scenewrite cameras @register-001/registered cameras.json
scenewrite -p work/site run splats --frame "site, m" --expect model/scene.ply \
  -- /opt/gs-env/bin/python @tools/train.py @register-001/registered model
```

With a precomputed map, use `add existing /archive/map --kind GLIM` and pass `@existing` in place of `@slam-001/map`. A separate mapping or training environment avoids conflicts between ROS, CUDA, Blender and the lightweight CLI. Keep the trainer's native checkpoints, exports, config and metrics together. If training normalizes the world, save the inverse transform with the model.

- Work inside an empty `output/` per run. A relative path is interpreted there. Tools that write beside their executable or inputs need explicit output flags or a local adapter. The runner does not sandbox commands or make originals read-only.
- Pass each `@reference` as a separate argument. The runner records and resolves those arguments. Use `--input @bag` rather than embedding the reference into a longer string. A literal `@@name` reaches the command as `@name`. Outer shells may require quotes.
- Use `--expect` for each important file. Exit zero and the presence of declared outputs establish process success. Inspect results before accepting a reconstruction. A new attempt gets another ID. Failed attempts retain their logs and cannot supply downstream references.
- Use the environment variables `SCENEWRITE_OUTPUT` and `SCENEWRITE_SCRATCH` inside adapters. Keep recoverable caches in scratch. Keep unique results and resumable checkpoints in output. Shared tool caches keep their own defaults. Nothing is automatically deleted.
- Use `scenewrite -p work/site path @splats-001/model/scene.ply` to open an artifact in another tool. `status` refreshes the generated index. Record revisions and decisions in the persistent notes. If a runner was forcibly killed, check its process and files before retrying. An unfinished record can remain marked running.

## Photographs

For a single rectified camera, use either branch below. The scale of 1 assumes a metric reconstruction. Replace it with the conversion established from an independent measurement. Use source image IDs for COLMAP and zero-based frame indices for Nerfstudio. The sample reserved IDs must exist in the chosen model.

```bash
scenewrite -p work/site add sparse /archive/sparse-text --kind colmap
scenewrite -p work/site run poses --expect cameras.json --frame "sparse model, m" \
  -- scenewrite cameras @sparse cameras.json --scale 1 --reserve 7 11

scenewrite -p work/site add photos /archive/transforms.json --kind nerfstudio
scenewrite -p work/site run poses --expect cameras.json --frame "photo rig, m" \
  -- scenewrite cameras @photos cameras.json --scale 1
```

Use a text export for binary COLMAP models. Undistort consistently before using the pinhole bridge. Verify the principal point against known pixels, especially for files converted between libraries. The CLI imports camera poses. Original photos, track observations and sparse points stay with their source. It does not convert arbitrary NeRF JSON dialects. If no split is specified, all imported photos may be working views.

## Editable mesh and audit

This runnable example uses the synthetic capture generated by the [quickstart](guide.md#try-the-offline-demo). Run the commands from the checkout using a fresh project name. Use your own registered capture and parts description for a real scene.

```bash
scenewrite init work/room
scenewrite -p work/room add capture work/first/data/capture --kind npz --frame "room, m"
scenewrite -p work/room add parts examples/room.json --kind parts --frame "room, m"
scenewrite -p work/room add tools scripts --kind scripts
scenewrite -p work/room run poses --expect cameras.json --frame "room, m" \
  -- scenewrite cameras @capture cameras.json
scenewrite -p work/room run build --expect model/scene.blend --frame "room, m" \
  -- blender -b --factory-startup --python-exit-code 1 -P @tools/build.py -- \
  @parts @poses-001/cameras.json model --render
scenewrite -p work/room run audit --expect report.json --frame "room, m" \
  -- blender -b @build-001/model/scene.blend --python-exit-code 1 -P @tools/audit.py -- \
  @capture @poses-001/cameras.json report.json
```

The audit reads only optional XYZ and mask files from its first directory. With imported photo cameras, register a directory of reviewed masks named by image and part IDs. Omit `--render` for a geometry-only build. To check a frozen candidate, run a new audit with `--split reserved` after the report filename.

## What the local record can establish

The index is derived from local manifests. Edit NOTES.md files for decisions, known issues, versions, seeds, quality thresholds and evidence. Keep credentials out of arguments and logs. Inspect metadata before sharing. All project data is Git-ignored by default.

Small source files and declared output files up to 1 MiB get SHA-256 fingerprints. Larger files use size and modification time. Directories are registered by path without recursive scanning. For a stronger record, register a checksum manifest or a read-only dataset snapshot separately. External paths stay absolute, while project-local sources move with the project. Original command logs preserve their historical paths.

The runner records the launcher's Python version, executable path, resolved arguments and source references. It does not freeze external environments or infer dependencies hidden in a config file. Record tool versions, container digests and complete effective configs when those affect reproducibility.
