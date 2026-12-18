"""Create independent analytic observations of a centred cabinet."""
import json
from pathlib import Path
import sys

import numpy as np


def generate(root):
    root.mkdir(exist_ok=False, parents=True)
    w, h = 192, 128
    K = np.array([[152., 0, 94.2], [0, 148., 65.1], [0, 0, 1]])
    C = np.tile(np.eye(4), (3, 1, 1))
    # Cameras look along world +Y from the same height as the cabinet centre.
    C[:, :3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    C[:, :3, 3] = [[-0.45, -1, 1], [0, -1, 1], [0.45, -1, 1]]
    (root / "config.json").write_text(json.dumps({"size": [w, h]}))
    np.savez(root / "poses.npz", K=K, c2w=C, time=[0., 1., 2.], frame=[10, 11, 12], hold=[0, 0, 1])
    # Laser returns on the two side panels of the true cabinet.
    points = [[x, y, z] for x in (-0.6, 0.6) for y in np.linspace(2.25, 2.55, 20)
              for z in np.linspace(0.25, 1.75, 30)]
    np.save(root / "xyz.npy", np.array(points))
    # Every eye lies within the horizontal extent of the front face.
    v, u = np.indices((h, w))
    for frame, camera in zip([10, 11, 12], C):
        x = camera[0, 3] + (u - K[0, 2]) * 3.1 / K[0, 0]
        z = 1 - (v - K[1, 2]) * 3.1 / K[1, 1]
        np.save(root / f"{frame}-3.npy", (abs(x) < .6) & (z > 0) & (z < 2))


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
