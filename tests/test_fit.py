import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.fixture import generate
from scenewrite.cameras import prepare
from scenewrite.fit import fit_xy
from scripts.propose import propose


class FitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "capture"
        generate(self.root)
        self.cameras = prepare(self.root)
        self.parts = [dict(id=3, center=[0.12, 2.4, 1], size=[1.2, 0.6, 2]), dict(id=9)]
        self.points = np.load(self.root / "xyz.npy")

    def fit(self):
        return propose(self.parts, self.cameras, 3, self.points, self.root)

    def test_only_working_views_and_requested_part(self):
        original = copy.deepcopy(self.parts)
        (self.root / "12-3.npy").write_bytes(b"reserved, never load")
        revised = self.fit()
        self.assertEqual(self.parts, original)
        self.assertEqual(revised[1], original[1])
        np.testing.assert_allclose(revised[0]["center"], [0, 2.4, 1], atol=0.012)

    def test_reject_inconsistent_masks(self):
        bad = np.zeros((128, 192), bool)
        bad[:5, :5] = True
        for i in (10, 11):
            np.save(self.root / f"{i}-3.npy", bad)
        with self.assertRaisesRegex(ValueError, "Mask support"):
            self.fit()

    def test_never_fill_missing_mask_from_reserved(self):
        (self.root / "10-3.npy").unlink()
        with self.assertRaisesRegex(ValueError, "two working"):
            self.fit()

    def test_sparse_scan_fusion(self):
        # Front panel alone leaves horizontal sliding unconstrained.
        points = np.array(
            [[x, 2.1, z] for x in np.linspace(-0.2, 0.2, 10) for z in np.linspace(0.4, 1.6, 8)]
        )
        self.points = points
        self.parts[0]["center"] = [0.14, 2.31, 1]
        scan = fit_xy(self.parts[0]["center"], self.parts[0]["size"], points=points)
        self.assertGreater(abs(scan[0]), 0.1)
        np.testing.assert_allclose(self.fit()[0]["center"], [0, 2.4, 1], atol=0.01)

    def test_capped_search_and_validation(self):
        p = fit_xy([0, 2.4, 1], [1.2, 0.6, 2], points=self.points + [2, 0, 0])
        self.assertLessEqual(np.max(abs(p - [0, 2.4, 1])), 0.25)
        for kwargs in [{}, {"points": np.array([[np.nan, 1, 1]])}, {"points": []}]:
            with self.assertRaises(ValueError):
                fit_xy([0, 0, 1], [1, 1, 2], **kwargs)
