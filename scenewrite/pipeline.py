"""Public CLI and registered runs for the optional AHA backend."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import tools, workspace


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def reference(value):
    if not value.startswith("@") or value.startswith("@@"):
        raise argparse.ArgumentTypeError("register this input with add and pass @name")
    return value


def options(parser, action, ref=reference):
    parser.add_argument(
        "--capture", type=ref, default=None, help="registered input (default @capture)"
    )
    if action == "reconstruct":
        parser.add_argument("--backend", choices=["aha3d"], default="aha3d")
        parser.add_argument(
            "--geometry",
            choices=["registered", "glim", "pi3x"],
            default="registered",
            help="metric registered capture (including GLIM) or prepared Pi3X bundle",
        )
        parser.add_argument(
            "--sam3",
            action="store_true",
            help="enable SAM3 masks and separate indoor shell fitting",
        )
        parser.add_argument(
            "--stride", type=positive, default=1, help="subsample working views before limiting"
        )
        parser.add_argument("--max-views", type=positive, default=48)
        parser.add_argument(
            "--max-edge", type=positive, help="shrink working RGB and K to this longest edge"
        )
        parser.add_argument(
            "--workers",
            type=positive,
            default=1,
            help="geometry workers (default 1, parallel mode is experimental)",
        )
        parser.add_argument("--model", help="Codex model for all AHA stages")
        parser.add_argument(
            "--brief", type=ref, help="registered text file with site-specific instructions"
        )
        parser.add_argument("--gpu", type=int, default=0)
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="prepare, validate and plan without starting agents",
        )
    else:
        parser.add_argument(
            "--scene", type=ref, help="registered .blend (default latest successful reconstruction)"
        )
        parser.add_argument("--frames", nargs="+", type=int, help="subset of reserved source IDs")
        parser.add_argument("--samples", type=positive, default=16)
        parser.add_argument(
            "--device", choices=("CPU", "OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"), default="CPU"
        )
        parser.add_argument(
            "--depth", action="store_true", help="compare first mesh hits with the registered scan"
        )
    parser.add_argument(
        "--near", type=float, default=0.12, help="near cutoff in metres for scan projection"
    )
    parser.add_argument("--note", default="", help="assumptions for this run")


def latest(root):
    runs = [workspace.load(p) for p in (root / "runs").glob("reconstruct-*/run.json")]
    candidates = [
        r
        for r in runs
        if r["status"] == "success"
        and "scene.blend" in r.get("artifacts", {})
        and r.get("command", [])[2:3] == ["reconstruct"]
    ]
    if not candidates:
        raise ValueError("No completed reconstruction. Use --scene @name for an existing .blend.")
    return max(candidates, key=lambda r: r["started"])


def run(root, opts):
    python = tools.program("aha3d")
    if not Path(python).is_file():
        raise ValueError("Run scenewrite setup aha3d first")
    stage = opts.action
    if stage == "evaluate":
        if not opts.scene:
            last = latest(root)
            opts.scene = f"@{last['id']}/scene.blend"
        name, _, suffix = opts.scene[1:].partition("/")
        if name.startswith("reconstruct-") and suffix == "scene.blend":
            workspace.resolve(root, opts.scene)
            record = workspace.load(root / "runs" / name / "run.json")
            args = record["command"]
            if args[2:3] == ["reconstruct"]:
                source = args[args.index("--capture") + 1]
                if not opts.capture:
                    opts.capture = source
                if workspace.resolve(root, opts.capture) == workspace.resolve(root, source):
                    if args[args.index("--geometry") + 1] == "pi3x":
                        raise ValueError(
                            "Provide --capture @validation registered in the same frame as the prepared bundle."
                        )
                    opts.evidence = f"@{name}/evidence.json"
        expected = ["metrics.json", "views.csv", "index.html"]
    else:
        expected = ["config.json", "plan.json", "evidence.json"]
        if opts.dry_run:
            stage = "plan"
        else:
            expected += ["scene.blend", "result.json"]
            print(
                "AHA will submit working evidence to Codex and use your model quota.",
                file=sys.stderr,
            )
    opts.capture = opts.capture or "@capture"
    command = [python, str(Path(__file__).with_name("worker.py")), opts.action]
    for key, value in vars(opts).items():
        if key in {"project", "action", "note"} or value is None or value is False:
            continue
        command.append("--" + key.replace("_", "-"))
        if value is not True:
            command.extend(map(str, value if isinstance(value, list) else [value]))
    return workspace.run(root, stage, command, expected, "registered world, m", opts.note)
