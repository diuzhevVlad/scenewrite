import blenderproc as bproc  # isort: skip

from pathlib import Path

import numpy as np

# Dimensions and starting XY are known to the estimator. Only this fixture knows the truth.
sizes = np.array([[0.91, 0.73, 1.82], [1.06, 0.77, 0.88], [0.77, 0.68, 1.31]])
centres = np.array([[-1.60, 0.14], [0.04, -0.16], [1.54, 0.18]])
start = centres + np.array([[0.127, -0.093], [-0.145, 0.086], [0.112, 0.119]])
colors = [[0.025, 0.30, 0.34], [0.78, 0.23, 0.05], [0.16, 0.22, 0.59]]
K = np.array([[384.0, 0, 223.5], [0, 384.0, 127.5], [0, 0, 1.0]])
bproc.init()


def box(location, size, color, label):
    part = bproc.object.create_primitive("CUBE", location=location, scale=np.array(size) / 2)
    part.set_cp("category_id", label)
    mat = bproc.material.create(f"Paint {label}")
    mat.set_principled_shader_value("Base Color", [*color, 1.0])
    part.replace_materials(mat)


box([0, 0, -0.05], [16, 18, 0.1], [0.34, 0.32, 0.28], 0)
box([0, 2, 2], [16, 0.1, 4], [0.59, 0.66, 0.68], 0)
for i, (xy, size, color) in enumerate(zip(centres, sizes, colors)):
    box([*xy, size[2] / 2], size, color, i + 1)
light = bproc.types.Light()
light.set_type("AREA")
light.set_location([-1, -2, 4.2])
light.set_energy(430)
bproc.camera.set_intrinsics_from_K_matrix(K, 448, 256)
poses = []
for x, y, z in [
    (-1.85, -5, 1.25),
    (0, -4.95, 1.68),
    (1.60, -5, 1.12),
    (-2.40, -4.55, 1.95),
    (2.12, -4.5, 1.58),
]:
    eye = np.array([x, y, z])
    rot = bproc.camera.rotation_from_forward_vec(np.array([0, 0, 0.91]) - eye)
    camera = bproc.math.build_transformation_mat(eye, rot)
    bproc.camera.add_camera_pose(camera)
    poses.append(camera @ np.diag([1, -1, -1, 1]))
bproc.renderer.set_max_amount_of_samples(8)
bproc.renderer.enable_segmentation_output(map_by=["category_id"], default_values={"category_id": 0})
data = bproc.renderer.render()
labels = np.asarray(data["category_id_segmaps"], dtype=np.int16)
if labels.shape != (5, 256, 448) or not all(
    (frame == p).any() for frame in labels for p in (1, 2, 3)
):
    raise RuntimeError("Unexpected class maps")
Path("working").mkdir()
Path("reserved").mkdir()
np.savez(
    "working/images.npz",
    rgb=np.asarray(data["colors"][:3]),
    c2w=poses[:3],
    K=K,
    start=start,
    sizes=sizes,
)
np.savez("reserved/check.npz", centres=centres, labels=labels[3:], c2w=poses[3:], K=K)


# Independent simulated returns. Range noise and clutter are shared across methods.
def sample(xy, size, mode, seed):
    rng = np.random.default_rng(seed)
    q = rng.uniform(-0.42, 0.42, (100, 3))
    q[:, 1] = -0.5
    if mode == "partial":
        q[:, 0] = rng.uniform(-0.24, 0.12, len(q))
    else:
        q[50:, 1] = rng.uniform(-0.42, 0.42, 50)
        q[50:, 0] = 0.5
    q = q * size + rng.normal(0, 0.009, q.shape)
    q[-8:] = rng.uniform(-0.64, 0.64, (8, 3)) * size
    return q + [*xy, size[2] / 2]


for mode in ("partial", "full"):
    clouds = [
        [sample(xy, size, mode, 100 * i + s) for s in range(10)]
        for i, (xy, size) in enumerate(zip(centres, sizes))
    ]
    np.save(f"working/{mode}.npy", clouds)
