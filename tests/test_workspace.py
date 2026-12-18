import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "with spaces"
        self.cli("init", self.root)

    def cli(self, *args, success=True):
        p = subprocess.run(
            [sys.executable, "-m", "scenewrite", "-p", self.root, *args],
            capture_output=True,
            text=True,
        )
        self.assertEqual(p.returncode == 0, success, p.stdout + p.stderr)
        return p

    def run_step(self, stage, script, *args, success=True, expect="result"):
        return self.cli(
            "run",
            stage,
            "--expect",
            expect,
            "--",
            sys.executable,
            "-c",
            script,
            *args,
            success=success,
        )

    def test_branch_and_relocate(self):
        source = self.root / "data" / "raw file"
        source.write_text("unchanged")
        self.cli("add", "bag", source, "--kind", "rosbag")
        self.cli("add", "bag", source, success=False)
        copy = "import sys,pathlib as p; print('ok'); p.Path('result').write_bytes(p.Path(sys.argv[1]).read_bytes())"
        self.run_step("slam", copy, "@bag")
        self.root = self.root.rename(self.root.with_name("moved"))
        notes = self.root / "runs" / "slam-001" / "NOTES.md"
        notes.write_text("reviewed")
        for stage in ("splats", "scene", "scene"):
            self.run_step(stage, copy, "@slam-001/result")
        job = self.root / "runs" / "scene-002"
        self.assertEqual((job / "output" / "result").read_text(), "unchanged")
        self.assertEqual((job / "run.log").read_text().strip(), "ok")
        self.assertEqual(json.loads((job / "run.json").read_text())["status"], "success")
        self.assertIn("@splats-001", self.cli("status").stdout)
        self.assertEqual(notes.read_text(), "reviewed")

    def test_scratch_and_mutation(self):
        script = "import os,pathlib as p; p.Path(os.environ['SCENEWRITE_SCRATCH'],'tmp').touch(); p.Path('result').write_text('final')"
        self.run_step("map", script)
        path = Path(self.cli("path", "@map-001/result").stdout.strip())
        self.assertTrue((path.parent.parent / "scratch" / "tmp").exists())
        path.write_text("changed")
        self.cli("path", "@map-001/result", success=False)
        self.assertIn("changed", self.cli("status").stdout)

    def test_incomplete_outputs_and_failed_parents(self):
        self.run_step("slam", "print('no map')", success=False)
        self.run_step("slam", "raise SystemExit(7)", success=False)
        for ref in ("@slam-001", "@slam-002", "@missing"):
            self.run_step("next", "open('result','w').close()", ref, success=False)
        self.assertFalse((self.root / "runs" / "next-001").exists())
        self.assertIn("Missing declared output", self.cli("status").stdout)
        self.assertIn("exited with 7", self.cli("status").stdout)

    def test_changed_source_and_escape(self):
        source = self.root / "data" / "config"
        source.write_text("v1")
        self.cli("add", "cfg", source)
        self.cli("add", "scans", source.parent)
        source.write_text("v2")
        self.assertIn("changed", self.cli("status").stdout)
        for ref in ("@cfg", "@scans/../project.json"):
            self.run_step("next", "open('result','w').close()", ref, success=False)
        self.assertEqual(list((self.root / "runs").iterdir()), [])
