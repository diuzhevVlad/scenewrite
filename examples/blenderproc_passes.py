import blenderproc as bproc  # isort: skip

from pathlib import Path

import numpy as np

# One cube viewed along -Z. The front face is 2.5 m from the camera.
if Path("passes.npz").exists():
    raise FileExistsError("Use a new run directory")
bproc.init()
cube = bproc.object.create_primitive("CUBE", scale=[0.5, 0.5, 0.5])
cube.set_cp("category_id", 7)
camera = np.eye(4)
camera[2, 3] = 3
K = np.array([[80.0, 0, 47.5], [0, 80.0, 31.5], [0, 0, 1]])
bproc.camera.set_intrinsics_from_K_matrix(K, 96, 64)
bproc.camera.add_camera_pose(camera)
bproc.renderer.set_max_amount_of_samples(2)
bproc.renderer.enable_depth_output(activate_antialiasing=False)
bproc.renderer.enable_normals_output()
bproc.renderer.enable_segmentation_output(map_by=["category_id"], default_values={"category_id": 0})
result = bproc.renderer.render()
z = result["depth"][0]
normals = result["normals"][0]
labels = result["category_id_segmaps"][0]
if not (
    np.isclose(z[32, 48], 2.5, atol=1e-3)
    and labels[32, 48] == 7
    and labels[0, 0] == 0
    and np.isfinite(normals[32, 48]).all()
):
    raise ValueError("Unexpected depth, class mask or normal")
np.savez(
    "passes.npz",
    depth_m=z,
    normals=normals,
    labels=labels,
    K=K,
    c2w=camera @ np.diag([1, -1, -1, 1]),
)
print("Verified 2.5 m centre depth and class 7. Saved passes.npz")
