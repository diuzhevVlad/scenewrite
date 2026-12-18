import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scenewrite.cameras import export


class CameraImports(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "cameras.json"

    def test_colmap_convention_and_scale(self):
        (self.root / "cameras.txt").write_text("# cameras\n7 PINHOLE 200 100 180 170 100 50\n")
        (self.root / "images.txt").write_text(
            "# two lines per view\n43 1 0 0 0 0 0 0 7 first photo.jpg\n\n"
            "91 0.70710678 0 0 0.70710678 2 0 0 7 next.jpg\n1 1 -1\n"
        )
        with self.assertRaisesRegex(ValueError, "scale"):
            export(self.root, self.dest, None, None, None)
        export(self.root, self.dest, None, [91], 0.5)
        model = json.loads(self.dest.read_text())
        self.assertEqual(model["K"][0][2], 99.5)
        a, b = model["views"]
        self.assertEqual(a["image"], "first photo.jpg")
        self.assertEqual((b["id"], b["hold"]), (91, 1))
        np.testing.assert_allclose(
            b["c2w"], [[0, 1, 0, 0], [-1, 0, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], atol=1e-6
        )

    def test_nerfstudio_splits_and_axes(self):
        data = dict(
            w=640,
            h=480,
            fl_x=300,
            fl_y=300,
            cx=320,
            cy=240,
            test_filenames=["b"],
            frames=[dict(file_path=f, transform_matrix=np.eye(4).tolist()) for f in "ab"],
        )
        source = self.root / "transforms.json"
        source.write_text(json.dumps(data))
        export(source, self.dest, None, None, 1)
        views = json.loads(self.dest.read_text())["views"]
        np.testing.assert_array_equal(views[0]["c2w"], np.diag([1, -1, -1, 1]))
        self.assertEqual([v["hold"] for v in views], [0, 1])
        for options in ({"k1": 0.04}, {"fl_x": 400}, {"camera_model": "OPENCV_FISHEYE"}):
            data["frames"][0] = data["frames"][1] | options | {"file_path": "a"}
            source.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                export(source, self.dest, None, None, 1)

    def test_json_roundtrip_rejects_unknown_hold(self):
        path = self.root / "input.json"
        model = dict(
            size=[2, 2], K=np.eye(3).tolist(), views=[dict(id=13, hold=0, c2w=np.eye(4).tolist())]
        )
        path.write_text(json.dumps(model))
        with self.assertRaisesRegex(ValueError, "Unknown"):
            export(path, self.dest, None, [9], None)
        export(path, self.dest, None, None, None)
        self.assertEqual(json.loads(self.dest.read_text()), model)
        with self.assertRaises(FileExistsError):
            export(path, self.dest, None, None, None)
