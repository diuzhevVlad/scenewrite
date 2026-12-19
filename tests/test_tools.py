import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scenewrite import tools
from scenewrite.cli import main


class ToolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "my tools"
        env = patch.dict(os.environ, {"SCENEWRITE_TOOLS": str(self.root)})
        env.start()
        self.addCleanup(env.stop)
        # A developer may already be reusing external model environments.
        for profile in ("AHA3D", "SAM3"):
            os.environ.pop(f"SCENEWRITE_{profile}_PYTHON", None)
        os.environ.pop("SCENEWRITE_SAM3_CHECKPOINT", None)

    def test_preview_has_no_side_effects(self):
        with patch("subprocess.run") as run, redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["setup", *tools.PROFILES, "--weights", "--dry-run"]), 0)
            run.assert_not_called()
        self.assertIn("cp310", out.getvalue())
        self.assertIn("docker pull", out.getvalue())
        self.assertFalse(self.root.exists())

    def test_missing_tool_reports_json(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["doctor", "rosbags", "--json"]), 1)
        row = json.loads(out.getvalue())[0]
        self.assertFalse(row["ok"])
        self.assertIn("setup rosbags", row["detail"])

    def test_isolated_installation(self):
        for name in tools.PACKAGES:
            create, install = tools.install_plan(name)
            self.assertEqual(Path(create[-1]), self.root / name)
            self.assertEqual(install[install.index("--python") + 1], tools.program(name))
        (self.root / "sam").mkdir(parents=True)
        with self.assertRaises(ValueError):
            tools.install_plan("sam")

    def test_checkpoint_verification(self):
        with patch("urllib.request.urlopen", return_value=io.BytesIO(b"bad")):
            with self.assertRaisesRegex(ValueError, "checksum"):
                tools.fetch_weights()
        target = self.root / "weights" / tools.SAM_FILE
        self.assertFalse(target.exists())
        with (
            patch.object(tools, "SAM_SHA256", hashlib.sha256(b"test").hexdigest()),
            patch("urllib.request.urlopen", return_value=io.BytesIO(b"test")) as download,
        ):
            tools.fetch_weights()
            tools.fetch_weights()
            download.assert_called_once()
            self.assertEqual(target.read_bytes(), b"test")

    def test_launcher_preserves_arguments(self):
        path = Path(tools.program("sam"))
        path.parent.mkdir(parents=True)
        path.touch()
        with patch("subprocess.run") as run:
            run.return_value.returncode = 7
            code = main(["tool", "sam", "--", "mask.py", "--box", "1", "2", "3", "4"])
            self.assertEqual(code, 7)
            self.assertEqual(
                run.call_args.args[0], [str(path), "mask.py", "--box", "1", "2", "3", "4"]
            )

    def test_blenderproc_isolated_runtime(self):
        path = Path(tools.program("blenderproc", "blenderproc"))
        path.parent.mkdir(parents=True)
        path.touch()

        def verify(command, env, check):
            self.assertEqual(command[1:3], ["run", "--blender-install-path"])
            self.assertIn("numpy==1.24.3", Path(env["PIP_CONSTRAINT"]).read_text())
            self.assertEqual(command[-1], "scene.py")
            return tools.subprocess.CompletedProcess(command, 0)

        with patch.dict(os.environ, {}, clear=True), patch("subprocess.run", side_effect=verify):
            os.environ["SCENEWRITE_TOOLS"] = str(self.root)
            self.assertEqual(main(["tool", "blenderproc", "--", "run", "scene.py"]), 0)

    def test_glim_probes_are_offline(self):
        for name in tools.IMAGES:
            probe = tools.probe(name)
            self.assertEqual(probe[probe.index("--pull") + 1], "never")
            self.assertEqual(probe[probe.index("--network") + 1], "none")
            self.assertEqual("--gpus" in probe, name == "glim-gpu")
