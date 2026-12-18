"""Run inside Blender to build editable boxes and calibrated cameras."""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector


def add_camera(scene, K, view):
    w, h = scene.render.resolution_x, scene.render.resolution_y
    fx, fy = K[0, 0], K[1, 1]
    ratio = fx / fy
    scene.render.pixel_aspect_x = max(1., 1 / ratio)
    scene.render.pixel_aspect_y = max(1., ratio)
    lens = bpy.data.cameras.new(str(view["id"]))
    lens.sensor_fit = "HORIZONTAL"
    lens.sensor_width = 36
    lens.lens = 36 * fx / w
    lens.shift_x = -(K[0, 2] - (w - 1) / 2) / w
    lens.shift_y = (K[1, 2] - (h - 1) / 2) * ratio / w
    cam = bpy.data.objects.new(f"view-{view['id']}", lens)
    cam["frame_id"] = view["id"]
    cam["hold"] = view["hold"]
    scene.collection.objects.link(cam)
    cam.matrix_world = Matrix(np.array(view["c2w"]) @ np.diag([1, -1, -1, 1]))
    bpy.context.view_layer.update()
    # Check the optical axis and off-axis rays against Blender's actual projection.
    for x, y in [(0, 0), (.3, -.2), (-.2, .3)]:
        world = cam.matrix_world @ Vector((x, -y, -1))
        uv = world_to_camera_view(scene, cam, world)
        pixel = [uv.x * w - .5, (1 - uv.y) * h - .5]
        if not np.allclose(pixel, (K @ [x, y, 1])[:2], atol=.02, rtol=0):
            raise ValueError(f"Projection mismatch in {cam.name}")
    return cam


def build(args):
    capture = json.loads(args.cameras.read_text())
    parts = json.loads(args.parts.read_text())
    ids = [p["id"] for p in parts]
    if not ids or len(ids) != len(set(ids)) or any(type(i) is not int or i <= 0 for i in ids):
        raise ValueError("Expected unique positive integer part IDs")
    args.output.mkdir(parents=True, exist_ok=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = capture["size"]
    scene.render.resolution_percentage = 100
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 8
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.color = (.5, .5, .5)
    bpy.ops.object.light_add(type="AREA", location=(0, 1, 3.1))
    bpy.context.object.data.energy = 150
    bpy.context.object.data.size = 3
    for part in parts:
        if len(part["size"]) != 3 or min(part["size"]) <= 0:
            raise ValueError(f"Invalid size of part {part['id']}")
        bpy.ops.mesh.primitive_cube_add(size=1, location=part["center"])
        obj = bpy.context.object
        obj.name = part["name"]
        obj["part_id"] = part["id"]
        obj.scale = part["size"]
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        mat = bpy.data.materials.new(part["name"])
        mat.diffuse_color = (*part["color"], 1.)
        mat.use_nodes = True
        shader = next(node for node in mat.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
        shader.inputs["Base Color"].default_value = mat.diffuse_color
        obj.data.materials.append(mat)
    cameras = [add_camera(scene, np.array(capture["K"]), v) for v in capture["views"]]
    scene.camera = next(c for c in cameras if c["hold"] == 0)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output.resolve() / "scene.blend"))
    if args.render:
        for cam in cameras:
            if cam["hold"] == 0:
                scene.camera = cam
                scene.render.filepath = str(args.output.resolve() / f"{cam.name}.png")
                bpy.ops.render.render(write_still=True)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("parts", type=Path)
parser.add_argument("cameras", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--render", action="store_true", help="Render working views on CPU")
build(parser.parse_args(sys.argv[sys.argv.index("--") + 1:]))
