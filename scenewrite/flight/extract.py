"""Recover a static metric mesh and the animated pinhole trajectory from a saved Blender file."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scenewrite.flight.assemble import export_mesh
from scenewrite.flight.optics import load


def main():
    if sys.argv[sys.argv.index("--") + 1 :]:
        raise ValueError("Expected one registered .blend")
    scene = bpy.context.scene
    render = scene.render
    if (
        render.resolution_x * 9 != render.resolution_y * 16
        or render.pixel_aspect_x != render.pixel_aspect_y
        or render.use_border
        or scene.unit_settings.scale_length != 1
    ):
        raise ValueError("Use a full 16:9 frame with square pixels and a metre world scale")
    frames = range(scene.frame_start, scene.frame_end + 1)
    poses = []
    focal = []
    for frame in frames:
        scene.frame_set(frame)
        if scene.camera is None:
            raise ValueError(f"No active camera at frame {frame}")
        obj = scene.camera.evaluated_get(bpy.context.evaluated_depsgraph_get())
        lens = obj.data
        if lens.type != "PERSP" or lens.shift_x or lens.shift_y:
            raise ValueError(f"Expected a centered perspective camera at frame {frame}")
        sensor = lens.sensor_height * 16 / 9 if lens.sensor_fit == "VERTICAL" else lens.sensor_width
        focal.append(lens.lens / sensor)
        poses.append(np.array(obj.matrix_world.normalized()) @ np.diag([1, -1, -1, 1]))
    np.savez("path.npz", c2w=poses, focal=focal)
    load("path.npz")
    scene.frame_set(scene.frame_start)
    export_mesh()
    info = dict(
        start=frames.start,
        end=frames.stop - 1,
        count=len(poses),
        fps=render.fps / render.fps_base,
        blender=bpy.app.version_string,
        linked_libraries=sorted(lib.filepath for lib in bpy.data.libraries),
        unpacked_images=sorted(
            im.name for im in bpy.data.images if im.source == "FILE" and not im.packed_file
        ),
        referenced_paths=sorted(set(bpy.utils.blend_paths(absolute=True, packed=False))),
    )
    Path("scene.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    main()
