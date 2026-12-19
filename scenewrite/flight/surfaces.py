"""Interior, Z-up diagnostic regions defined by the visible triangles, before RGB scoring."""

import cv2
import numpy as np
from embreex import rtcore_scene
from embreex.mesh_construction import TriangleMesh


class Regions:
    def __init__(self, path, w, h, floor_z):
        tri = np.load(path)["triangles"]
        self.acc = rtcore_scene.EmbreeScene()
        self.mesh = TriangleMesh(self.acc, tri)
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(normal, axis=1)
        nz = np.abs(normal[:, 2]) / np.maximum(area, 1e-10)
        self.classes = np.zeros(len(tri) + 1, dtype=np.uint8)
        self.classes[
            np.flatnonzero((nz > 0.985) & (np.max(np.abs(tri[:, :, 2] - floor_z), axis=1) < 0.08))
        ] = 1
        self.classes[
            np.flatnonzero((nz < 0.05) & (np.ptp(tri[:, :, 2], axis=1) > 1.5) & (area > 0.5))
        ] = 2
        y, x = np.mgrid[0:h:2, 0:w:2]
        self.shape = y.shape
        self.ray = (
            np.stack(((x + 0.5 - w / 2) / w, (y + 0.5 - h / 2) / w, np.ones_like(x)), axis=-1)
            .reshape(-1, 3)
            .astype("f")
        )

    def visible(self, pose, focal):
        ray = self.ray.copy()
        ray[:, :2] /= focal
        world = (ray @ pose[:3, :3].T).astype("f")
        origin = np.broadcast_to(pose[:3, 3], world.shape).astype("f", order="C")
        hits = self.acc.run(origin, world)
        labels = self.classes[hits].reshape(self.shape)
        return {
            key: cv2.erode((labels == i).astype("uint8"), np.ones((3, 3), np.uint8)).astype(bool)
            for i, key in enumerate(("floor", "vertical"), start=1)
        }
