"""Contract tests with no model requests, cameras, or network access."""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scenewrite import backends, capture, evaluate, tools, worker, workspace
from scenewrite.cli import main

OPTIONAL = all(importlib.util.find_spec(m) for m in ("PIL", "skimage", "scipy"))


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "test workspace"
        workspace.init(self.root)
        self.views = [dict(id=k, hold=int(k == 8)) for k in (22, 8, 7, 90, 110)]

    def test_subsample_after_split(self):
        self.assertEqual(capture.working(self.views, 2, 20), [0, 3])
        self.assertEqual(capture.working(self.views, 1, 2), [0, 4])
        with self.assertRaises(ValueError):
            capture.working(self.views, 1, 1)

    def test_selection_rejects_working_and_duplicates(self):
        self.assertEqual(evaluate.selection(self.views, None), [1])
        for bad in ([22], [0], [8, 8], [9]):
            with self.assertRaises(ValueError):
                evaluate.selection(self.views, bad)
        with self.assertRaises(ValueError):
            evaluate.selection([self.views[0]], None)

    def test_independent_validation_pass(self):
        root = self.root / "data"
        view = dict(image="v.png", id=7, hold=2, c2w=np.eye(4).tolist())
        model = dict(size=[16, 16], K=np.eye(3).tolist(), views=[view])
        workspace.save(root / "cameras.json", model)
        cap = capture.Capture(root, evaluation=True)
        self.assertEqual(evaluate.selection(cap.views, None), [0])
        with self.assertRaisesRegex(ValueError, "Invalid split"):
            capture.Capture(root)

    def test_changed_calibration_rejected_before_render(self):
        from types import SimpleNamespace

        root = self.root / "data"
        views = [dict(id=i, hold=i, image="v.png", c2w=np.eye(4).tolist()) for i in [0, 1]]
        model = dict(size=[16, 16], K=np.eye(3).tolist(), views=views)
        workspace.save(root / "cameras.json", model)
        original = capture.Capture(root).camera_digest()
        evidence = self.root / "evidence.json"
        workspace.save(evidence, dict(cameras_sha256=original, held_out=[1]))
        model["K"][1][1] = 18
        workspace.save(root / "cameras.json", model)
        opts = SimpleNamespace(capture=root, evidence=evidence)
        with self.assertRaisesRegex(ValueError, "calibration"):
            evaluate.evaluate(opts, self.root, "no-blender")

    def test_resize_pixel_centres(self):
        k = np.array([[80, 0, 50.5], [0, 71, 26.5], [0, 0, 1]])
        resized, w, h = capture.resize_calibration(k, 100, 60, 50)
        self.assertEqual((w, h), (50, 30))
        np.testing.assert_allclose(resized, [[40, 0, 25], [0, 35.5, 13], [0, 0, 1]])

    def test_download_plan_uses_no_token(self):
        with patch.dict(os.environ, {"HF_TOKEN": "not-for-argv"}):
            plan = backends.weights_command("python", self.root)
        self.assertNotIn("not-for-argv", str(plan))
        self.assertIn(backends.WEIGHTS_REV, plan)
        self.assertIn(backends.WEIGHTS_SHA, plan)

    def test_checkout_and_external_profile(self):
        self.assertIn(backends.AHA_REV, str(backends.aha_plan(self.root, "python")))
        with patch.dict(os.environ, {"SCENEWRITE_SAM3_PYTHON": str(self.root / "bin/python")}):
            self.assertEqual(tools.install_plan("sam3"), [])
            self.assertEqual(tools.probe("sam3")[0], str(self.root / "bin/python"))

    def test_tracked_plan_and_latest_success(self):
        args = ["-p", str(self.root)]
        with (
            patch("scenewrite.pipeline.tools.program", return_value=__file__),
            patch("scenewrite.pipeline.workspace.run", return_value=0) as run,
        ):
            main(
                args
                + ["reconstruct", "--dry-run", "--sam3", "--capture", "@site", "--brief", "@brief"]
            )
            _, stage, command, expected, *_ = run.call_args.args
            self.assertEqual(stage, "plan")
            self.assertIn("@brief", command)
            self.assertIn("--sam3", command)
            self.assertNotIn("scene.blend", expected)
            command.remove("--dry-run")
            workspace.add(self.root, "site", self.root / "data", "capture", "m", "")
            for i, status in enumerate(("success", "failed"), 1):
                parent = self.root / "runs" / f"reconstruct-{i:03}"
                (parent / "output").mkdir(parents=True)
                (parent / "output/scene.blend").write_bytes(b"fixture")
                workspace.save(
                    parent / "run.json",
                    dict(
                        status=status,
                        command=command,
                        id=parent.name,
                        started=str(i),
                        artifacts={"scene.blend": {}},
                    ),
                )
            main(args + ["evaluate"])
            evaluated = run.call_args.args[2]
            self.assertIn("@reconstruct-001/scene.blend", evaluated)
            self.assertIn("@reconstruct-001/evidence.json", evaluated)
            self.assertIn("@site", evaluated)

    def test_partial_and_outside_artifacts_never_published(self):
        run = self.root / "native"
        run.mkdir()
        geom = dict(status="partial_G", review_complete=True, handoff=dict(integrity="valid"))
        for candidate in (self.root / "elsewhere.blend", run / "selected.blend"):
            candidate.write_bytes(b"scene")
            result = dict(
                geometry=geom,
                appearance=dict(scene=str(candidate), scene_file=dict(size=5), review={}),
            )
            workspace.save(run / "all_result.json", result)
            with self.assertRaises(ValueError):
                worker.publish(run, self.root)
            self.assertFalse((self.root / "scene.blend").exists())
        geom["status"] = "completed_G"
        result["appearance"]["scene"] = str(self.root / "elsewhere.blend")
        workspace.save(run / "all_result.json", result)
        with self.assertRaises(ValueError):
            worker.publish(run, self.root)

    @unittest.skipUnless(OPTIONAL, "run with the aha3d interpreter")
    def test_registered_folder_projection_without_reading_holdout(self):
        from PIL import Image

        root = self.root / "data"
        views = []
        for i, k in enumerate([99, 101, 70]):
            name = f"photo {i}.png"
            if i != 1:
                Image.new("RGB", (32, 24), (i + 1, 2, 3)).save(root / name)
            views.append(dict(image=name, id=k, hold=int(i == 1), c2w=np.eye(4).tolist()))
        model = dict(size=[32, 24], K=[[20, 0, 15], [0, 20, 11], [0, 0, 1]], views=views)
        workspace.save(root / "cameras.json", model)
        np.save(
            root / "xyz.npy",
            np.array([[0, 0, -1], [0, 0, 0.01], [0, 0, 2], [0, 0, 1], [0.2, 0, 3]]),
        )
        cap = capture.Capture(root)
        dest = self.root / "bundle"
        report = capture.bundle(cap, dest, 1, 5, 0.12, 16)
        self.assertEqual(report["held_out"], [101])
        self.assertEqual([x["id"] for x in report["working"]], [99, 70])
        with np.load(dest / "reference_samples.npz") as samples:
            np.testing.assert_array_equal(samples["frame_indices"], [0, 1])
            np.testing.assert_allclose(samples["vertices"], [[0, 0, 1], [0, 0, 1]])
            np.testing.assert_array_equal(samples["colors"], [[1, 2, 3], [3, 2, 3]])
        with np.load(dest / "predictions.npz") as predictions:
            self.assertEqual(predictions["points"].shape, (2, 12, 16, 3))
            self.assertTrue(np.isnan(predictions["points"][0, 0, 0]).all())
        if importlib.util.find_spec("aha3d"):
            from aha3d.reference_inputs import load_reference_bundle

            self.assertEqual(load_reference_bundle(dest).valid.sum(), 2)
        self.assertIsNone(
            json.loads((dest / "observations.json").read_text())["frames"][0]["timestamp_seconds"]
        )

    @unittest.skipUnless(OPTIONAL, "run with the aha3d interpreter")
    def test_metric_and_exact_match(self):
        ref = np.zeros((16, 16, 3), np.uint8)
        m = evaluate.scores(ref, ref)
        self.assertEqual(m["ssim"], 1.0)
        self.assertIsNone(m["psnr"])
        self.assertEqual(evaluate.scores(ref, ref + 255)["mae"], 1.0)
