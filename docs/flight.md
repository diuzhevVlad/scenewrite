# From static Blender scenes to a measured flight

Use `scenewrite flight` to test how closely a fast renderer reproduces a static Cycles scene at new viewpoints. Keep the editable scene for geometry, lighting changes and sensor simulation. This experiment measures synthetic image fidelity. Real photographs and independent geometry checks are still needed to evaluate a reconstruction.

## Quick integration test

With the prerequisites below, run the cabinet example followed by a short GPU flight from the repository root.

```bash
python examples/demo.py work/cabinet
python examples/flight_demo.py work/cabinet work/cabinet-flight
```

Open `work/cabinet-flight/INDEX.md` to find two videos, the Cycles reference and matched metrics. The tiny training set exercises the full pipeline. Use a larger pool for visual quality.

## Prepare a project

Install Blender with Cycles, FFmpeg with libx264 and the [gsplat profile](tools.md). The optional hybrid pass needs OpenGL 4.3 via EGL. Confirm the GL renderer printed in the run log is a GPU. Training keeps the current views and model on the GPU. Start with a small dataset and a low `--limit` on memory-constrained machines.

```bash
scenewrite setup gsplat
scenewrite doctor blender gsplat
scenewrite init work/flight
cd work/flight
scenewrite add scene /data/site.blend
scenewrite add layout /data/layout.json
scenewrite add path /data/route.npz
scenewrite add cameras /data/cameras.json
scenewrite flight pool @cameras
```

The **route** is an ordered NumPy archive with `c2w` of shape (N,4,4) in metres and `focal` of shape (N,), one horizontal focal length divided by image width per pose. Use OpenCV axes and a uniform time interval. The virtual lens is centered, square-pixel, pinhole and 16:9. A 90° horizontal field of view has `focal=0.5`.

**Pool** imports a [SceneWrite camera export](cameras.md). It preserves source IDs in `camera_ids.json` and separates working poses from all positive hold groups. A fresh virtual camera uses the source horizontal field of view. The original sensor's offsets, distortion and aspect ratio are not reproduced. Alternatively, register two independent archives with the route schema for `pool` and `probe`. Cover the volume with overlapping views at varied heights and directions. Keep a second path or reverse-looking views as probes. Only the centers are used for exclusion.

A minimal **layout** contains one static part and a playback rate.

```json
{"fps":24,"parts":[{"id":"building"}]}
```

For multiple parts, pass one .blend per part in array order. Each part can specify exact source `objects`, a row-major 4×4 world `transform` (identity by default), and a light energy multiplier `gain`. Include required parents. Geometry must already share a frame or have a known transform. The assembler flattens object transforms and creates a new world, AgX look and camera. Set `ambient`, `exposure`, `look` and `samples` in the layout. Optional `boxes` take `id`, `bounds` as low and high XYZ corners and `material` as a pair of source part ID and material name. These closures are tagged `inferred` in Blender. Inspect transitions from working views. Use static meshes, apply instances and bake procedural motion first. Glass, alpha cutouts, displacement and volume effects can disagree with the opaque triangle proxy.

## Recover a flight from one Blender file

An animated, self-contained Blender scene can replace the layout and route inputs. In a project with a registered scene, run

```bash
scenewrite flight extract @scene
scenewrite flight views @scene @extract-001/path.npz --stride 24 --samples 20
scenewrite flight video @views-001 --hz 1
```

This example assumes 24 fps. Check `scene.json` for the actual rate, frame range, linked libraries, unpacked images and paths recorded by Blender. Paths can include the provenance of appended local objects. Verify missing assets in Blender before moving or discarding inputs. Use `@extract-001/mesh.npz` and `@extract-001/path.npz` in the subsequent split and coverage commands. Keep training and probe views separate.

Extraction samples the active, centered perspective camera at every integer frame and exports the static mesh at the first frame. Use a metre world, a full 16:9 frame and square pixels. Use a single continuous shot for path collision checks. Playback uses a virtual pinhole lens, so depth of field, distortion and motion blur are excluded.

## Run and compare

Each command creates a new run. Substitute the actual revision numbers printed locally. This example uses a 24 Hz route and renders one reference image each second.

```bash
scenewrite flight assemble @layout @path @scene
scenewrite flight split @assemble-001/mesh.npz @pool-001/pool.npz @path @pool-001/probe.npz --gap 0.4
scenewrite flight coverage @assemble-001/mesh.npz @split-001/train.npz @path --stride 24
scenewrite flight views @assemble-001/scene.blend @split-001/train.npz --device OPTIX --samples 8 --jpeg
scenewrite flight train @assemble-001/mesh.npz @views-001 --degree 3 --epochs 18 --limit 2000000
scenewrite flight views @assemble-001/scene.blend @path --device OPTIX --stride 24 --samples 24
scenewrite flight video @views-002 --hz 1
scenewrite flight play @train-001/field.npz @path --width 1920
scenewrite flight play @train-001/field.npz @path --width 1920 --hybrid @assemble-001/mesh.npz @views-001
scenewrite flight compare @views-002 @views-001 @play-001 @play-002 --surfaces @assemble-001/mesh.npz
```

- **Split** rejects route segments crossing the mesh. It samples clearance using rays and excludes training centers too close to any route or probe pose. Review `split.json`. This discrete diagnostic offers no continuous safety guarantee.
- **Coverage** tests a 64×36 lattice of visible mesh points per view against every training frustum and casts visibility rays with a 1 cm tolerance. Inspect `unsupported` in `coverage.json` for blind spots, especially across partitions. This is an optimistic geometric estimate. Specularity, transparent surfaces, grazing angles and the playback shortlist can reduce actual support. Use a development path for tuning.
- **Views** defaults to Full HD PNG on CPU. JPEG quality 99 reduces training storage. The stride selects source indices starting with zero. **Video** encodes exactly the retained frames at the specified rate.
- **Train** reads only the training run and triangle file. It casts jittered rays, keeps the most detailed observation per surface cell and initializes thin Gaussian disks. Indexed updates stay near the hit points. Multiscale optimization uses half-resolution images and native-resolution crops. The first three refinements split large residuals seen from several views. Degree 3 starts on epoch 10. The checkpoint stores float32 XYZ, followed by float16 quaternion (wxyz), log scales, opacity logit and RGB spherical harmonics in `params`.
- **Play** reloads the field. The default renders pure splats. Hybrid also loads the exact training images and mesh, rasterizes depth maps once and projects up to 32 neighboring images with visibility and viewing-angle weights. Weak support falls back to splats. Expect changing reflections, occlusion-edge artifacts and texture swimming where observations disagree. New lighting or moving objects need fresh evidence. GPU storage for RGB and depth scales with training pixels.
- **Timing** covers render to host RGB after warmup. Hybrid includes host transfers and EGL work. Setup, PNG writes, encoding and display are excluded. Compare mean FPS and p95 frame time against the actual frame budget.
- **Compare** checks IDs, poses and virtual focal lengths and rejects reused centers. It scores retained RGB before video compression. Use matching `--stride` on views and play, then repeat both on the probes. The retrieval baseline minimizes distance in metres plus optical-axis angle in radians. Scores include per-frame RGB PSNR, SSIM, and error of grayscale Sobel derivatives. Optional `--surfaces` assumes Z up. It samples every second pixel, erodes first-hit masks and reports frame-mean gradient errors for nearly horizontal triangles within 8 cm of `--floor-z` (default 0) and large vertical triangles spanning over 1.5 m, including doors. Lower error indicates closer gradients. Review the worst frames and the moving clip as well.

Record any views seen during tuning as development examples. Reserve fresh cameras for the next acceptance test. Do not feed the reference run to training or hybrid projection.


## Add coverage without duplicating frames

Sample a sweep of new training centers in under-observed volumes. Validate each sweep with `split` against all reserved cameras first. Run `coverage` with `--extra-poses @split-002/train.npz` to check the change before paying for Cycles. Render the new views into their own run. Pass `--extra-views @views-003` to `train` for a new fit, or to `play --hybrid` to extend only the projective texture set. Repeat the flag for additional runs at the same resolution. Include the same extra views in `compare` for the retrieval and overlap checks. Record which variant used which evidence.
