"""Audit a saved Blender scene against optional XYZ points and reviewed part masks."""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def geometry(scene):
    vertices, faces, labels = [], [], []
    graph = bpy.context.evaluated_depsgraph_get()
    for obj in scene.objects:
        if obj.type != "MESH" or obj.hide_render or not obj.visible_camera:
            continue
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh()
        offset = len(vertices)
        vertices.extend(ev.matrix_world @ v.co for v in mesh.vertices)
        faces.extend([offset + k for k in f.vertices] for f in mesh.polygons)
        labels.extend([obj.get("part_id", 0)] * len(mesh.polygons))
        ev.to_mesh_clear()
    if not faces:
        raise ValueError("No visible mesh geometry")
    return BVHTree.FromPolygons(vertices, faces), labels


def visible_parts(scene, camera, tree, labels, size):
    w, h = size
    # Blender returns top right, bottom right, bottom left, top left.
    tr, br, bl, tl = camera.data.view_frame(scene=scene)
    pose = camera.matrix_world
    start = pose.translation
    corner = pose.to_3x3() @ tl
    dx = pose.to_3x3() @ (tr - tl) / w
    dy = pose.to_3x3() @ (bl - tl) / h
    result = np.zeros((h, w), dtype=np.int32)
    for y in range(h):
        row = corner + (y + .5) * dy
        for x in range(w):
            hit = tree.ray_cast(start, row + (x + .5) * dx)[2]
            if hit is not None:
                result[y, x] = labels[hit]
    return result


def audit(args):
    capture = json.loads(args.cameras.read_text())
    scene = bpy.context.scene
    tree, labels = geometry(scene)
    report = {"split": args.split, "masks": []}
    points = args.capture / "xyz.npy"
    if points.is_file():
        xyz = np.load(points, mmap_mode="r")
        distances = [tree.find_nearest(Vector(p))[3] for p in xyz]
        report["scan_to_mesh_m"] = dict(count=len(distances),
                                        p50=float(np.median(distances)),
                                        p90=float(np.percentile(distances, 90)))
    w, h = capture["size"]
    if (scene.render.resolution_x, scene.render.resolution_y) != (w, h) or scene.render.resolution_percentage != 100:
        raise ValueError("Render size changed since calibration")
    K = np.asarray(capture["K"])
    for view in capture["views"]:
        if bool(view["hold"]) != (args.split == "reserved"):
            continue
        frame = view["id"]
        masks = sorted(args.capture.glob(f"{frame}-*.npy"))
        if not masks:
            continue
        cam = scene.objects[f"view-{frame}"]
        expected = np.array(view["c2w"]) @ np.diag([1, -1, -1, 1])
        if not np.allclose(cam.matrix_world, expected, rtol=0, atol=1e-5):
            raise ValueError(f"Camera pose changed for frame {frame}")
        corners = np.array(cam.data.view_frame(scene=scene))
        projected = (corners * [1, -1, -1]) @ K.T
        bounds = projected[:, :2] / projected[:, 2:]
        limits = np.array([[w, 0], [w, h], [0, h], [0, 0]]) - .5
        if cam.data.type != "PERSP" or not np.allclose(bounds, limits, atol=.02, rtol=0):
            raise ValueError(f"Camera projection changed for frame {frame}")
        ids = visible_parts(scene, cam, tree, labels, (w, h))
        for path in masks:
            part = int(path.stem.rsplit("-", 1)[1])
            mask = np.load(path)
            if part <= 0 or mask.shape != (h, w) or mask.dtype != bool:
                raise ValueError(f"Invalid mask {path}")
            pred = ids == part
            union = int((mask | pred).sum())
            iou = int((mask & pred).sum()) / union if union else None
            report["masks"].append(dict(frame=frame, part=part, iou=iou,
                                        extra_px=int((pred & ~mask).sum()),
                                        missed_px=int((mask & ~pred).sum())))
    if not report["masks"] and not points.is_file():
        raise ValueError("No XYZ or masks for the selected split")
    return report


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("capture", type=Path)
parser.add_argument("cameras", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--split", choices=["working", "reserved"], default="working")
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
result = audit(args)
with args.output.open("x") as stream:
    json.dump(result, stream, indent=2, allow_nan=False)
print(json.dumps(result))
