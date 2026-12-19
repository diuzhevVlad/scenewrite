"""A set of actual views, indexed by source frame number."""

import json
from pathlib import Path

import cv2
import numpy as np


class Views:
    def __init__(self, path):
        self.path = Path(path)
        spec = json.loads((self.path / "views.json").read_text())
        self.w, self.h = spec["width"], spec["height"]
        self.ids = spec["indices"]
        self.ext = spec["extension"]
        from .optics import load

        self.poses, self.focal = load(self.path / "poses.npz")
        if (
            self.ext not in ("jpg", "png")
            or any(type(i) is not int or i < 0 for i in self.ids)
            or len(set(self.ids)) != len(self.ids)
        ):
            raise ValueError("Check frame IDs and format")
        if not (len(self.poses) == len(self.focal) == len(self.ids) > 0):
            raise ValueError("Camera count does not match view count")

    def read(self, index):
        file = self.path / "frames" / f"{self.ids[index]:05d}.{self.ext}"
        image = cv2.imread(str(file))
        if image is None or image.shape != (self.h, self.w, 3):
            raise ValueError(file)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def calibration(focal, width, height):
    k = np.tile(np.eye(3), (len(focal), 1, 1))
    k[:, 0, 0] = k[:, 1, 1] = focal * width
    k[:, 0, 2] = width * 0.5
    k[:, 1, 2] = height * 0.5
    return k


class Sources:
    """Combine independent training runs in memory, preserving source and frame IDs."""

    def __init__(self, primary, extra=()):
        sources = [Views(p) for p in (primary, *extra)]
        self.w, self.h = sources[0].w, sources[0].h
        if any((v.w, v.h) != (self.w, self.h) for v in sources):
            raise ValueError("Training images must have matching dimensions")
        self.poses = np.concatenate([v.poses for v in sources])
        self.focal = np.concatenate([v.focal for v in sources])
        self.lookup = [(v, i) for v in sources for i in range(len(v.ids))]
        self.ids = [(str(v.path), v.ids[i]) for v, i in self.lookup]

    def read(self, index):
        source, i = self.lookup[index]
        return source.read(i)
