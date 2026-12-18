# When do masks improve box placement?

**Try masks when a scan covers only one face and the object is easy to identify.** A scan of a flat front panel constrains depth but leaves room to slide sideways. In this synthetic scene, adding SAM reduced median XY error from 63.5 to 3.2 mm. With two perpendicular faces the median stayed at 2.2 mm. On two lab recordings the masks failed an association check. The [fitter](fitting.md#try-a-proposal) remains optional.

[Trial data](results/trials.csv) · [Summary](results/box-fit.json) · [Stage timings](results/timings.json) · [Source](../examples/benchmark/)

## Reproduce the synthetic run

From a checkout on Linux x86_64 with [uv and the optional tools](tools.md), use a fresh destination. Setup downloads packages and SAM ViT-B weights. The first BlenderProc render also needs network access.

```bash
uv run --locked scenewrite setup blenderproc sam --weights
uv run --locked scenewrite doctor blenderproc sam
uv run --locked python examples/benchmark/run.py work/box-benchmark
```

Open `work/box-benchmark/INDEX.md` for the stage inputs and logs. The runner writes `timings.json` in the project and the table and individual scores under `runs/score-001/output/`. It exits nonzero if any target fails. Hardware, rendering and model outputs can change the results.

## Accuracy and cost

Each row covers 30 trials. XY error is the Euclidean distance to the true centre in the floor plane. IoU measures visible silhouette overlap from zero to one, averaged over two reserved views and then over trials. Times include one warm solver call per trial with masks available.

| Scan | Method | Median XY (mm) | p95 XY (mm) | Mean IoU | Median (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| Partial | Original | 163.42 | 168.59 | 0.8031 | <0.01 | <0.01 |
| Partial | X midpoint | 112.53 | 156.59 | 0.8742 | 0.006 | 0.010 |
| Partial | Scan | 63.51 | 232.21 | 0.8614 | 3.72 | 3.82 |
| Partial | SAM | 19.92 | 25.02 | 0.9838 | 2.45 | 2.62 |
| Partial | **Scan + SAM** | **3.16** | **4.66** | **0.9952** | 6.17 | 6.33 |
| Two faces | Original | 163.42 | 168.59 | 0.8031 | <0.01 | <0.01 |
| Two faces | X midpoint | 113.03 | 131.77 | 0.8867 | 0.006 | 0.007 |
| Two faces | **Scan** | **2.24** | **3.61** | 0.9966 | 3.69 | 3.95 |
| Two faces | SAM | 19.92 | 25.02 | 0.9838 | 2.45 | 2.58 |
| Two faces | Scan + SAM | 2.24 | 3.89 | 0.9967 | 6.06 | 6.46 |

Adding masks reduced error in **29 of 30** paired partial scans. With two faces it helped 3 times, tied 23 times and hurt 4 times. The main baseline uses the same scan loss and search as the combined method. The demo's X midpoint assumes points on opposite side panels and leaves Y unchanged. It is included for context.

**SAM dominated the cost.** One local run spent 5.16 s rendering, 20.81 s generating nine masks, 0.90 s solving all 300 method trials and 4.50 s scoring. These stage times include process startup and exclude installation. SAM took 0.70 s to load and 17.88 s for prediction on three images. Cache the masks when comparing edits. The millisecond figures above cannot predict live camera throughput.

Test host used Linux, Ryzen 9 5900HX, RTX 3080 Laptop GPU for rendering, Python 3.12.3, NumPy 2.5.5, BlenderProc 2.8 with Blender 4.2.1 and CPU SAM ViT-B with up to eight threads. Solver calls used a warm-up and rotating method order.

## What was held fixed

1. [Render](../examples/benchmark/render.py) three colored boxes in one room from five calibrated cameras at 448 × 256. Fix dimensions, orientation and height. Start each box 157–169 mm away in XY. Only three RGB views go to SAM.
2. Simulate 100 points per box with 9 mm Gaussian noise per coordinate and replace eight points with clutter. Use a central strip of the front face or the front and right faces (`full` in the CSV). Ten seeds vary the samples for each object and scan type. **All trials share the same scene, poses and starting errors.** These are 60 scan cases from three objects.
3. [Prompt SAM](../examples/benchmark/segment.py) with the projected initial box plus five pixels of padding, encoding each working view once. Reuse its unedited masks across seeds. [Freeze estimates](../examples/benchmark/solve.py) before loading true centres or reserved class maps.
4. [Score](../examples/benchmark/score.py) visible object pixels using nearest ray–box intersections against the two BlenderProc class maps. This tests a different quantity from the rectangle edges used during fitting.

The exploratory targets chosen before scoring were at least 25% lower median XY error and higher mean IoU on partial scans, at most 10 mm median regression with two faces, and joint p95 under 50 ms for each regime. All passed. After adding the association check below, we reran the same synthetic split. That repeat checks for regressions and provides no new independent scenes.

## What happened on the robots

We also tried the same green lab tabletop in two private recordings. We represented it as a 1.30 × 0.89 × 0.25 m box in its local frame, used a coarse scan crop and projected prompts in three working images. Three other images per robot provided a rough visual check against a green-pixel threshold in a fixed region. Only aggregate observations are public.

| Recording | Crop points | Median fraction projecting inside SAM masks | Original IoU | Scan IoU | Joint result |
|---|---:|---:|---:|---:|---|
| Robotera Q5 | 175 | 5.7% | 0.1365 | 0.1382 | 0.1334 before screening |
| Inchbot L1-W | 463 | 4.9% | 0.4420 | 0.4325 | Rejected before fitting |

On Q5, SAM missed almost all green pixels. **After seeing that failure** we added a rule requiring ten in-frame points per working view and at least 50% median mask support. It rejects Q5 retrospectively and also rejected Inchbot on the next test. Both scenes kept their original placements. Two rejections tell us little about how often good proposals would be lost.

The crop can include clutter, and camera poses share the upstream reconstruction. Colour overlap is sensitive to occlusion and illumination. Neither recording supplies independent XY truth. A real 2 cm claim would require separately measured positions, verified object identities and fresh evaluation scenes.
