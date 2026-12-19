# What we checked for v0.3.0

[Run the example](reconstruction.md) · [Contribute another case](../CONTRIBUTING.md)

## A new reconstruction

The [exhibit generator](../examples/exhibit.py) creates a static alcove with three plinths. Run the example with one geometry controller, without SAM3. The working bundle contains eight images and a metric scan sampled from working views. The generator's dimensions and the two reserved images are excluded from the bundle. This is a simple test of camera conventions, geometry, material authoring and handoff to Blender. It has exact poses and flat surfaces.

One development run with the pinned AHA-3D source and its default model took about 9 min 24 s for reconstruction. The Blender 5.3.1 file reopened successfully. CPU Cycles at 16 samples gave the following results.

| Reserved frame | PSNR (dB) | SSIM | Scan rays hitting geometry |
| --- | ---: | ---: | ---: |
| 56 | 35.01 | 0.9860 | 21,653 / 21,653 |
| 91 | 35.15 | 0.9861 | 21,732 / 21,732 |

Inspect the paired images and per-view statistics under `runs/evaluate-001/output/`. The agent can make different modeling decisions on another run. These figures are observations from one run, so avoid treating them as acceptance thresholds. The synthetic scan and images share a generator.

## Existing indoor reconstructions

Two private registered captures tested compatibility with an earlier workflow. For each, the adapter reproduced all six arrays of the working reference exactly, including pixel indices, point coordinates and RGB. The first used stride 2 (41 views, 909,182 samples), the second stride 4 (44 views, 1,447,217 samples).

We evaluated four previously authored scenes without rebuilding them. For each scene, eight reserved camera views from four blocks were rendered again with OptiX. Mean SSIM differed from the previous reports by less than 0.00008 and mean PSNR by less than 0.0011 dB. The new depth check uses reserved camera rays, so a previous working-view scan score is a different measurement.

| Scene | SAM3 shell | PSNR (dB) | SSIM |
| --- | --- | ---: | ---: |
| Passage | off | 19.03 | 0.7224 |
| Passage | on | 18.73 | 0.7100 |
| Furnished lab | off | 16.71 | 0.5943 |
| Furnished lab | on | 16.81 | 0.6034 |

The change has opposite signs across the two spaces. These few correlated views, shared registration and stochastic authoring limit any conclusion about SAM3. Compare candidates on development views before freezing a revision. The recordings and Blender files stay private. The public synthetic example exercises the workflow independently.

## Scope of verification

- Run `uv run --locked python -m unittest discover -s tests` for the core suite. With the optional backend installed, run `.tools/aha3d/bin/python -m unittest discover -s tests` to include projection and image scoring.
- An unordered collection of individual photos with nonconsecutive IDs exercises the alternate input path. Its reserved photo is intentionally absent during preparation. A prepared native bundle was also passed through planning. Pi3X inference is outside the adapter.
- The optional SAM3 check covered loading a local verified checkpoint and producing a mask on CUDA. It reused the existing GPU dependencies. The regular example needs no SAM3.
- Image similarity and depth along rays leave blind spots. Check thin objects, transparent materials, unsupported surfaces, motion and occlusion explicitly. Testing localization to a horizontal tolerance requires separate survey evidence. Exterior reconstruction and complex dynamic scenes remain unverified.
