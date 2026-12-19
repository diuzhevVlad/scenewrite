"""Public flight contracts, plus optional small geometric and RGB fixtures."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scenewrite import flight, workspace
from scenewrite.cli import main
from scenewrite.flight.optics import load
from scenewrite.flight.pool import convert

WORKERS = Path(flight.__file__).parent


def cameras(coords):
    poses = np.repeat(np.eye(4)[None], len(coords), axis=0)
    poses[:, :3, 3] = coords
    return dict(c2w=poses, focal=np.full(len(poses), 0.55))


class Flight(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "scene with spaces"
        workspace.init(self.root)
        self.model = dict(
            size=[640, 480],
            K=[[320, 0, 319.5], [0, 320, 239.5], [0, 0, 1]],
            views=[dict(id=i, hold=h, c2w=np.eye(4).tolist()) for i, h in [(4, 1), (2, 0), (7, 3)]],
        )

    def test_pool_tracks_source_ids_without_merging_holds(self):
        path = self.root / "camera file.json"
        path.write_text(json.dumps(self.model))
        workspace.add(self.root, "source", path, "camera", "m", "fixture")
        self.assertEqual(main(["-p", str(self.root), "flight", "pool", "@source"]), 0)
        out = workspace.resolve(self.root, "@pool-001")
        self.assertEqual(
            json.loads((out / "camera_ids.json").read_text()), dict(pool=[2], probe=[4, 7])
        )
        with np.load(out / "pool.npz") as data:
            np.testing.assert_allclose(data["focal"], [0.5])
            self.assertEqual(data["c2w"].shape, (1, 4, 4))

    def test_invalid_focal_and_reflected_pose(self):
        src = self.root / "bad.npz"
        data = cameras([[0, 0, 0]])
        data["focal"][0] = -1
        np.savez(src, **data)
        with self.assertRaises(ValueError):
            load(src)
        data["focal"][0] = 0.5
        data["c2w"][0, 0, 0] = -1
        np.savez(src, **data)
        with self.assertRaises(ValueError):
            load(src)

    def test_empty_hold(self):
        self.model["views"] = self.model["views"][1:2]
        with self.assertRaises(ValueError):
            convert(self.model, self.root)

    def test_blender_command_uses_tracked_scene_and_external_path(self):
        with (
            patch("scenewrite.worker.blender", return_value="/bin/blender"),
            patch.object(workspace, "run", return_value=0) as run,
        ):
            self.assertEqual(
                main(
                    ["-p", str(self.root), "flight", "views", "@scene", "@path", "--stride", "24"]
                ),
                0,
            )
            cmd = run.call_args.args[2]
            self.assertEqual(cmd[cmd.index("-b") + 1], "@scene")
            self.assertEqual(cmd[-4:], ["--", "@path", "--stride", "24"])
            self.assertIn("--disable-autoexec", cmd)

    def test_paths_must_be_named_inputs(self):
        for stage, args in [
            ("train", ["mesh", "@views"]),
            ("play", ["@f", "@p", "--hybrid", "@mesh", "views"]),
            ("views", []),
        ]:
            with self.assertRaises(ValueError):
                flight.run(self.root, stage, args)

    def invoke(self, name, *args):
        return subprocess.run(
            [sys.executable, str(WORKERS / f"{name}.py"), *args],
            cwd=self.root,
            capture_output=True,
            text=True,
        )

    @unittest.skipUnless(
        importlib.util.find_spec("embreex") and importlib.util.find_spec("scipy"), "gsplat profile"
    )
    def test_split_rejects_crossing_and_removes_nearby_training_centers(self):
        np.savez(
            self.root / "mesh",
            triangles=np.array([[[-3, -3, 0], [3, -3, 0], [0, 4, 0]]], dtype="f"),
        )
        for label, coords in [
            ("pool", [[0, 0, 1], [0, 0, 2], [0, 0, 3], [0, 0, 0.03]]),
            ("path", [[0, 0, 1], [0, 0, -1]]),
            ("probe", [[0, 0, 2.1]]),
        ]:
            np.savez(self.root / label, **cameras(coords))
        args = ["mesh.npz", "pool.npz", "path.npz", "probe.npz"]
        self.assertIn("intersects", self.invoke("split", *args).stderr)
        np.savez(self.root / "path", **cameras([[0, 0, 1], [0, 0, 1]]))
        r = self.invoke("split", *args)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads((self.root / "split.json").read_text())["training_ids"], [2])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "gsplat profile")
    def test_rejects_pose_mismatch_and_test_reuse(self):
        import cv2

        for name, z in [("train", 0), ("ref", 0), ("candidate", 0.2)]:
            folder = self.root / name
            (folder / "frames").mkdir(parents=True)
            np.savez(folder / "poses", **cameras([[0, 0, z]]))
            (folder / "views.json").write_text(
                json.dumps(dict(width=32, height=18, indices=[6], extension="png"))
            )
            cv2.imwrite(str(folder / "frames/00006.png"), np.zeros((18, 32, 3), np.uint8))
        args = ["ref", "train", "candidate"]
        self.assertIn("Mismatched", self.invoke("compare", *args).stderr)
        np.savez(self.root / "candidate/poses", **cameras([[0, 0, 0]]))
        self.assertIn("in training set", self.invoke("compare", *args).stderr)
        np.savez(self.root / "train/poses", **cameras([[0, 0, 2]]))
        result = self.invoke("compare", *args)
        self.assertEqual(result.returncode, 0, result.stderr)
        scores = json.loads((self.root / "metrics.json").read_text())
        self.assertAlmostEqual(scores["summary"][1]["mean"]["ssim"], 1.0)
        overlap = self.invoke("compare", *args, "--extra-views", "ref")
        self.assertIn("in training set", overlap.stderr)
