import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.fixture import generate
from scripts.prepare import prepare


class CaptureTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "fixture"
        generate(self.root)
        self.path = self.root / "poses.npz"
        with np.load(self.path) as data:
            self.data = dict(data)

    def test_round_trip(self):
        result = prepare(self.root)
        self.assertEqual([v["hold"] for v in result["views"]], [0, 0, 1])
        self.assertEqual([v["id"] for v in result["views"]], [10, 11, 12])
        np.testing.assert_array_equal(result["views"][1]["c2w"], self.data["c2w"][1])
        np.testing.assert_array_equal(result["K"], self.data["K"])

    def test_reject_bad_observations(self):
        for key, invalid in [("time", [0., 0., 1.]), ("time", [1., 0., 2.]),
                             ("frame", [10, 11, 10]), ("hold", [1, 1, 1]),
                             ("K", np.zeros((3, 3)))]:
            with self.subTest(key=key):
                np.savez(self.path, **{**self.data, key: invalid})
                with self.assertRaises(ValueError):
                    prepare(self.root)

    def test_reject_improper_pose(self):
        self.data["c2w"][0, :3, 0] *= -1
        np.savez(self.path, **self.data)
        with self.assertRaisesRegex(ValueError, "reflection"):
            prepare(self.root)

    def test_reject_bad_cloud(self):
        np.save(self.root / "xyz.npy", [[0, 1, np.nan]])
        with self.assertRaisesRegex(ValueError, "XYZ"):
            prepare(self.root)


if __name__ == "__main__":
    unittest.main()
