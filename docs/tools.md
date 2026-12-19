# Optional reconstruction tools

[Home](../README.md) · [Pipelines](pipelines.md) · [Fitting](fitting.md)

Choose the smallest set for the job. The core demo needs NumPy and an existing Blender executable. All other profiles are optional.

From the checkout use [uv](https://docs.astral.sh/uv/getting-started/installation/) to run the CLI. The Python profile installer uses uv even when the core was installed with pip. Docker profiles use Docker directly. Example commands below use the activated CLI after the first two lines.

```bash
uv sync --locked
source .venv/bin/activate
scenewrite doctor
scenewrite setup rosbags colmap --dry-run
scenewrite setup rosbags colmap
scenewrite doctor rosbags colmap --json
```

Without activation, prefix each command with `uv run --locked`. The CLI chooses isolated Python versions per profile and puts packages under `.tools/` in an editable checkout. A wheel installation defaults to `~/.scenewrite/tools`. To place environments on another disk set **SCENEWRITE_TOOLS** to an absolute directory before installation and keep it set for later commands. Use a new directory to test a clean installation. The setup command can download interpreters, packages or Docker images. It never installs GPU drivers.

## Choose a profile

| Need | Install | What the check actually runs |
|---|---|---|
| Core demo | [Blender](https://www.blender.org/download/) on PATH, or set `SCENEWRITE_BLENDER` | `blender --version`. Run the [demo](guide.md#try-the-offline-demo) to check rendering |
| Read bags | `scenewrite setup rosbags` | Import [rosbags](https://ternaris.gitlab.io/rosbags/) 0.11.11 and its high-level reader |
| Work with SfM models | `scenewrite setup colmap` | Create an empty [PyCOLMAP](https://colmap.github.io/pycolmap/) 3.13 reconstruction. The standalone COLMAP GUI is separate. Plain text imports need only the core |
| CPU SLAM | `scenewrite setup glim` | Start the pinned ROS 2 Humble container offline and locate the GLIM bag executable |
| GPU SLAM | `scenewrite setup glim-gpu` | Also check NVIDIA device visibility inside the container |
| [AHA-3D reconstruction and evaluation](reconstruction.md) | `scenewrite setup aha3d` | Check the pinned editable installation and dependencies. Report Codex CLI and Xvfb availability for live runs |
| [SAM3 indoor structure](reconstruction.md#enable-sam3-for-indoor-structure) | `scenewrite setup sam3` | Check imports, vocabulary and CUDA. Add `--weights` after obtaining access |
| Object masks | `scenewrite setup sam --weights` | Load [SAM](https://github.com/facebookresearch/segment-anything) and test the Torchvision operator. Checkpoint presence is reported separately |
| Synthetic passes | `scenewrite setup blenderproc` | Check the [BlenderProc](https://github.com/DLR-RM/BlenderProc) 2.8 launcher. The first render installs a dedicated Blender 4.2.1 runtime and Python packages |
| Gaussian rendering | `scenewrite setup gsplat` | Render one Gaussian on CUDA and differentiate its image with [gsplat](https://github.com/nerfstudio-project/gsplat) 1.5.3 |

Run `scenewrite doctor TOOL ... --json` before a long job. A failed runtime probe returns a nonzero exit code. The check never downloads weights or pulls a container. Verify task outputs with `run --expect` and inspect the resulting files. The [profile definitions](../scenewrite/tools.py) pin the key versions and GLIM image digests. The core lockfile covers the core environment only. For an exact experiment record the external package list, input revisions and hardware in the run notes.

### Platform and space

The tested host is Linux x86_64 with an NVIDIA RTX 3080 Laptop GPU. Automated GLIM, AHA-3D, SAM, SAM3 and gsplat installs target Linux x86_64. The core Python tests are separate from optional GPU tests. Other hosts can call an external program through `scenewrite run` or import its results. The examples below use a POSIX shell.

- The SAM profile uses Python 3.12 and CPU PyTorch 2.8. The optional official ViT-B checkpoint is about 358 MiB. Setup verifies its SHA-256. A custom file can be selected with `SCENEWRITE_SAM_CHECKPOINT` or the script's `--checkpoint`.
- gsplat uses the upstream Python 3.10 wheel for PyTorch 2.4.1 and CUDA 12.1. Allow roughly 5 GiB plus download cache. Use a compatible NVIDIA driver. If your device requires a newer CUDA stack, run its own isolated trainer and register the outputs. The profile includes Embree, OpenCV, SciPy and ModernGL for the [static flight recipe](flight.md). Hybrid playback needs a system EGL driver. Video export needs FFmpeg with libx264.
- GLIM requires Docker. For GPU mode configure NVIDIA support in Docker. The local CPU and GPU images are roughly 2.4 and 9.6 GB. Choose one to match your configuration.
- BlenderProc's dedicated runtime and packages used about 2 GiB here. The launcher constrains packages that interact with Blender's NumPy. An existing `PIP_CONSTRAINT` takes precedence. To reuse a compatible **dedicated** 4.2 installation set `SCENEWRITE_BPROC_RUNTIME` to its directory. BlenderProc may install packages in that directory.

## Smoke tests with real outputs

Run [the demo](guide.md#try-the-offline-demo) once first. It creates `work/first`. Register the examples directory once, then use either example independently after its profile is installed.

```bash
scenewrite -p work/first add examples examples --kind scripts
```

### BlenderProc passes

```bash
scenewrite -p work/first run passes --expect passes.npz \
  -- scenewrite tool blenderproc -- run @examples/blenderproc_passes.py
```

The [test scene](../examples/blenderproc_passes.py) checks a cube at 2.5 m, an object label of 7, background 0 and finite normals. The archive contains depth, normals, class labels, K and the OpenCV camera pose. It is an independent render test. [How to use the passes for fitting](fitting.md).

### SAM mask proposal

```bash
scenewrite -p work/first run segment --expect 10-3.npy \
  -- scenewrite tool sam -- @examples/sam_mask.py \
  @build-001/model/view-10.png 10 3 --box 80 13 145 116
```

The [box-prompt example](../examples/sam_mask.py) writes a boolean mask for frame 10, part 3. Here the source is synthetic, so this tests segmentation plumbing only. For reconstruction use a real rectified photograph, check occlusions, review the mask and keep accepted masks separate from proposals. SAM's predicted IoU expresses confidence. It is not a measured match to the real object.

### GLIM mapping

Prepare a ROS 2 bag directory with `metadata.yaml`, supported point-cloud and IMU topics, plus a separate [GLIM](https://github.com/koide3/glim_ros2) configuration directory containing `config.json` and its referenced files. Match topic names, time units, LiDAR-to-IMU calibration and CPU/GPU modules. Disable interactive viewers. Raw vendor packets, including Livox custom messages, may need conversion to PointCloud2 first.

```bash
scenewrite init work/site
scenewrite -p work/site add bag /archive/prepared-rosbag --kind rosbag2
scenewrite -p work/site add config /archive/glim-config --kind calibration
scenewrite -p work/site run slam --expect map/traj_lidar.txt --frame "local map, m" \
  -- scenewrite tool glim-gpu -- @bag @config
```

Use `glim` with a CPU configuration. The runner mounts the two directories read-only at /bag and /config, disables container networking and writes to a new map directory. Use a local Docker daemon and paths without commas. Review trajectory continuity, loop closure and sensor alignment before accepting the map.

## Troubleshooting

- **Missing dependency** — rerun the selected setup command. If an environment already holds unrelated packages, choose a fresh tools root. To use an existing trainer directly, supply its absolute Python path and the trainer script as arguments to `run`.
- **Launcher passes, task fails** — inspect the run log. BlenderProc may need network access on first use. Check model paths for SAM, driver compatibility for gsplat and the selected sensor configuration for GLIM.
- **No raw-data adapter** — preserve the native format. Use a local adapter to write the [camera contract](cameras.md) and register the source and converted dataset separately.
