"""Measure registered box fitting in a new local project."""

import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from scenewrite import workspace as ws  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    project = parser.parse_args().project.resolve()
    cli = shutil.which("scenewrite")
    if not cli:
        parser.error("Use uv run --locked python examples/benchmark/run.py PROJECT")
    ws.init(project)
    ws.add(project, "bench", HERE, "scripts", "n/a", "Synthetic study")
    ws.add(
        project,
        "solver",
        HERE.parents[1] / "scenewrite" / "fit.py",
        "script",
        "n/a",
        "Implementation",
    )
    timing = {}

    def step(stage, expected, *command):
        t = time.perf_counter()
        status = ws.run(project, stage, list(command), expected, "synthetic m", stage)
        timing[stage] = time.perf_counter() - t
        if status:
            raise SystemExit(status)

    step(
        "render",
        ["working/images.npz", "reserved/check.npz"],
        cli,
        "tool",
        "blenderproc",
        "--",
        "run",
        "@bench/render.py",
    )
    step(
        "mask",
        ["masks.npz"],
        cli,
        "tool",
        "sam",
        "--",
        "@bench/segment.py",
        "@render-001/working/images.npz",
    )
    step(
        "solve",
        ["frozen.json"],
        sys.executable,
        "@bench/solve.py",
        "@render-001/working",
        "@mask-001/masks.npz",
    )
    step(
        "score",
        ["summary.json", "trials.csv"],
        sys.executable,
        "@bench/score.py",
        "@solve-001/frozen.json",
        "@render-001/reserved/check.npz",
    )
    report = ws.load(ws.resolve(project, "@score-001/summary.json"))
    ws.save(
        project / "timings.json",
        dict(wall_seconds=timing, python=platform.python_version(), numpy=np.__version__),
    )
    ws.write(
        project / "NOTES.md",
        "# Synthetic box fitting\n\n"
        "Three boxes, three shared working views and two reserved views. Only scan noise and samples vary across ten seeds. "
        "SAM masks are reused. The scene and scans are simulated.\n\n"
        "[Metrics](runs/score-001/output/summary.json) · [Timings](timings.json)\n\n"
        + json.dumps(report["checks"], indent=2)
        + "\n",
    )
    print("Wall seconds", timing)
    print("Open", project / "INDEX.md")
    if not all(report["checks"].values()):
        raise SystemExit("One or more experimental targets missed. Inspect summary.json.")


if __name__ == "__main__":
    main()
