"""Append named static objects from registered Blender scenes in a common metric frame."""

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
    recipe, path, *files = sys.argv[sys.argv.index("--") + 1 :]
    config = json.loads(Path(recipe).read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    materials = {}
    counts = {}
    for layer, file in zip(config["parts"], files, strict=True):
        name = layer["id"]
        if not name or name in counts:
            raise ValueError("Part IDs must be nonempty and unique")
        collection = bpy.data.collections.new(name)
        s.collection.children.link(collection)
        with bpy.data.libraries.load(file, link=False) as (src, dst):
            names = layer.get("objects", list(src.objects))
            missing = set(names) - set(src.objects)
            if missing:
                raise ValueError(f"{name} missing objects {missing}")
            mat_names = list(src.materials)
            dst.materials = list(mat_names)
            dst.objects = list(names)
        for key, mat in zip(mat_names, dst.materials):
            materials[name, key] = mat
        for obj in dst.objects:
            collection.objects.link(obj)
        bpy.context.view_layer.update()
        world = [ob.matrix_world.copy() for ob in dst.objects]
        transform = Matrix(layer.get("transform", np.eye(4)))
        for key, obj, matrix in zip(names, dst.objects, world):
            obj["source_object"] = key
            obj["source_part"] = name
            obj.parent = None
            obj.animation_data_clear()
            obj.constraints.clear()
            obj.matrix_world = transform @ matrix
            if obj.type == "LIGHT":
                obj.data = obj.data.copy()
                obj.data.energy *= layer.get("gain", 1)
        counts[name] = len(names)
    for box in config.get("boxes", []):
        low, high = np.array(box["bounds"])
        if not (high > low).all():
            raise ValueError(box)
        bpy.ops.mesh.primitive_cube_add(size=1, location=(low + high) * 0.5)
        obj = bpy.context.object
        obj.name = box["id"]
        obj.scale = high - low
        obj.data.materials.append(materials[tuple(box["material"])])
        obj["inferred"] = True
    s.render.engine = "CYCLES"
    s.cycles.samples = config.get("samples", 32)
    s.cycles.max_bounces = 6
    s.cycles.diffuse_bounces = 3
    s.cycles.use_denoising = True
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = config.get("look", "AgX - Medium High Contrast")
    s.view_settings.exposure = config.get("exposure", 0.0)
    s.world = bpy.data.worlds.new("Environment")
    s.world.color = (config.get("ambient", 0.2),) * 3
    s.render.resolution_x = 1920
    s.render.resolution_y = 1080
    s.render.resolution_percentage = 100
    s.render.fps = config["fps"]
    cam = bpy.data.objects.new("Path", bpy.data.cameras.new("Pinhole"))
    s.collection.objects.link(cam)
    s.camera = cam
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36
    cam.data.clip_start = 0.035
    cam.data.clip_end = 120
    cam.rotation_mode = "QUATERNION"
    poses, focal_lengths = load(path)
    prev = None
    for i, (mat, focal) in enumerate(zip(poses, focal_lengths, strict=True), start=1):
        cam.matrix_world = Matrix(mat @ np.diag([1, -1, -1, 1]))
        q = cam.rotation_quaternion
        if prev is not None and q.dot(prev) < 0:
            q.negate()
        prev = q.copy()
        cam.data.lens = float(focal) * 36
        cam.keyframe_insert("location", frame=i)
        cam.keyframe_insert("rotation_quaternion", frame=i)
        cam.data.keyframe_insert("lens", frame=i)
    s.frame_end = i
    s.frame_set(1)
    bpy.data.orphans_purge(do_recursive=True)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(Path.cwd() / "scene.blend"), compress=True)
    Path("assembly.json").write_text(json.dumps(dict(objects=counts, layout=config), indent=2))
    export_mesh()


def export_mesh():
    """Export the first visible surface proxy in world coordinates."""
    w = Path.cwd()
    dg = bpy.context.evaluated_depsgraph_get()
    tri = []
    for ob in bpy.context.scene.objects:
        if (
            ob.hide_render
            or not ob.visible_camera
            or ob.type not in ("MESH", "CURVE", "FONT", "SURFACE")
        ):
            continue
        obj = ob.evaluated_get(dg)
        m = obj.to_mesh()
        if not m:
            continue
        m.calc_loop_triangles()
        a = np.empty(3 * len(m.vertices), "f")
        m.vertices.foreach_get("co", a)
        i = np.empty(3 * len(m.loop_triangles), "i")
        m.loop_triangles.foreach_get("vertices", i)
        T = np.array(obj.matrix_world)
        tri.append((a.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3])[i].reshape(-1, 3, 3).astype("f"))
        obj.to_mesh_clear()
    if not tri or not any(len(t) for t in tri):
        raise ValueError("No visible mesh triangles")
    a = np.concatenate(tri)
    print("triangles", a.shape, a.min((0, 1)), a.max((0, 1)), w)
    np.savez_compressed(w / "mesh.npz", triangles=a)


if __name__ == "__main__":
    main()
