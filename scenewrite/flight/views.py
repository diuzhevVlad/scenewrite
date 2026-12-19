"""Render independent pinhole views from a static Blender scene using Cycles."""

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scenewrite.flight.optics import load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("poses")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--jpeg", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    if args.device != "CPU":
        s.cycles.device = "GPU"
        p = bpy.context.preferences.addons["cycles"].preferences
        p.compute_device_type = args.device
        p.get_devices()
        for gpu in p.devices:
            gpu.use = gpu.type == args.device
        if not any(gpu.use for gpu in p.devices):
            raise ValueError(args.device)
    s.render.use_persistent_data = True
    s.render.use_motion_blur = False
    s.render.use_compositing = False
    s.render.use_sequencer = False
    s.render.use_border = False
    s.render.pixel_aspect_x = s.render.pixel_aspect_y = 1
    s.cycles.use_adaptive_sampling = False
    s.cycles.use_animated_seed = False
    s.cycles.use_denoising = True
    s.cycles.denoiser = "OPENIMAGEDENOISE"
    s.cycles.denoising_use_gpu = args.device != "CPU"
    s.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "JPEG" if args.jpeg else "PNG"
    s.render.image_settings.color_mode = "RGB"
    s.render.image_settings.quality = 99
    s.render.image_settings.compression = 15
    cam = bpy.data.objects.new("Frozen optics", bpy.data.cameras.new("Flight camera"))
    s.collection.objects.link(cam)
    s.camera = cam
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36
    cam.data.clip_start = 0.035
    cam.data.clip_end = 120
    cam.data.dof.use_dof = False
    s.render.resolution_x = args.width
    s.render.resolution_y = args.width * 9 // 16
    s.cycles.samples = args.samples
    poses, focal_lengths = load(args.poses)
    if min(args.width, args.stride, args.samples) <= 0 or args.width % 16:
        raise ValueError("Use positive parameters and a width divisible by 16")
    ids = list(range(0, len(poses), args.stride))
    ext = "jpg" if args.jpeg else "png"
    Path("frames").mkdir()
    for i in ids:
        cam.matrix_world = Matrix(poses[i] @ np.diag([1, -1, -1, 1]))
        cam.data.lens = float(focal_lengths[i]) * 36
        bpy.context.view_layer.update()
        if not np.allclose(
            np.asarray(cam.matrix_world) @ np.diag([1, -1, -1, 1]), poses[i], atol=5e-6
        ):
            raise ValueError(i)
        s.render.filepath = str(Path.cwd() / "frames" / f"{i:05d}.{ext}")
        bpy.ops.render.render(write_still=True)
    np.savez("poses.npz", c2w=poses[ids], focal=focal_lengths[ids])
    Path("views.json").write_text(
        json.dumps(
            dict(
                width=args.width,
                height=s.render.resolution_y,
                samples=args.samples,
                extension=ext,
                indices=ids,
                blender=bpy.app.version_string,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
