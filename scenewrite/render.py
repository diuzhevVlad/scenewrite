"""Blender-only evaluator. Keep the source file untouched and use one fixed scene state."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


def setup(device):
    if device == "CPU":
        return
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = device
    prefs.get_devices()
    for gpu in prefs.devices:
        gpu.use = gpu.type == device
    if not any(g.use for g in prefs.devices):
        raise RuntimeError(f"No {device} device available")


def distances(scene, pose, points):
    graph = bpy.context.evaluated_depsgraph_get()
    errors = np.full(len(points), np.nan)
    origin = Vector(pose[:3, 3])
    forward = Vector(pose[:3, 2])
    for i, point in enumerate(points):
        direction = Vector(point) - origin
        ok, hit, *_ = scene.ray_cast(graph, origin, direction.normalized())
        if ok:
            errors[i] = abs((hit - Vector(point)).dot(forward)) * 1000
    return errors


def main(folder):
    config = json.loads((folder / "cameras.json").read_text())
    scene = bpy.context.scene
    w, h = config["size"]
    K = np.array(config["K"])
    fx, fy = K[0, 0], K[1, 1]
    ratio = fx / fy
    setup(config["device"])
    render = scene.render
    render.engine = "CYCLES"
    scene.cycles.device = "CPU" if config["device"] == "CPU" else "GPU"
    scene.cycles.samples = config["samples"]
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    render.use_persistent_data = True
    render.use_compositing = False
    render.use_sequencer = False
    render.use_motion_blur = False
    render.use_border = False
    render.use_multiview = False
    render.resolution_percentage = 100
    render.resolution_x = w
    render.resolution_y = h
    render.pixel_aspect_x = max(1.0, 1 / ratio)
    render.pixel_aspect_y = max(1.0, ratio)
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGB"
    render.image_settings.color_depth = "8"
    cam = bpy.data.objects.new("Reserved camera", bpy.data.cameras.new("Reserved camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.sensor_width = 36
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.lens = fx * 36 / w
    cam.data.shift_x = -(K[0, 2] - (w - 1) / 2) / w
    cam.data.shift_y = (K[1, 2] - (h - 1) / 2) / w * ratio
    for view in config["views"]:
        key = str(view["id"])
        pose = np.array(view["c2w"])
        cam.matrix_world = Matrix(pose @ np.diag([1, -1, -1, 1]))
        bpy.context.view_layer.update()
        render.filepath = str(folder / f"{key}-render.png")
        bpy.ops.render.render(write_still=True)
        if config["depth"]:
            pts = np.load(folder / f"{key}-scan.npy")
            np.save(folder / f"{key}-error.npy", distances(scene, pose, pts))


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]))
