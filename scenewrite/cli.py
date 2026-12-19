"""SceneWrite command-line entry point."""

import argparse
import sys
from pathlib import Path

from . import flight, pipeline, tools
from . import workspace as ws


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scenewrite")
    parser.add_argument(
        "-p", "--project", type=Path, default=Path.cwd(), help="workspace directory"
    )
    actions = parser.add_subparsers(dest="action", required=True)
    doctor = actions.add_parser(
        "doctor", help="probe Blender or optional dependencies without installing"
    )
    doctor.add_argument(
        "profiles", nargs="*", metavar="TOOL", help=", ".join(("blender", *tools.PROFILES))
    )
    doctor.add_argument("--json", action="store_true", help="emit a machine-readable report")
    setup = actions.add_parser("setup", help="install selected tools into separate environments")
    setup.add_argument("profiles", nargs="+", choices=tools.PROFILES)
    setup.add_argument(
        "--weights", action="store_true", help="also fetch the selected SAM or gated SAM3 weights"
    )
    setup.add_argument(
        "--dry-run", action="store_true", help="print the plan without modifying anything"
    )
    tool = actions.add_parser(
        "tool", usage="%(prog)s PROFILE -- ARG ...", help="run isolated Python, BlenderProc or GLIM"
    )
    tool.add_argument("profile", choices=tools.PROFILES)
    init = actions.add_parser("init", help="create a private workspace in a new directory")
    init.add_argument("directory", type=Path)
    add = actions.add_parser("add", help="register one existing input without copying it")
    add.add_argument("name")
    add.add_argument("path", type=Path)
    add.add_argument("--kind", default="source", help="e.g. rosbag2, COLMAP, GS PLY")
    run = actions.add_parser(
        "run",
        usage="%(prog)s STAGE [options] -- COMMAND [ARG ...]",
        help="run a command in a fresh directory, resolving @references",
    )
    run.add_argument("stage")
    run.add_argument(
        "--expect",
        action="append",
        default=[],
        metavar="PATH",
        help="require an output file or directory, repeatable",
    )
    for action in (add, run):
        action.add_argument("--frame", default="unspecified", help="world frame and units")
        action.add_argument("--note", default="", help="purpose or assumptions for this record")
    actions.add_parser("status", help="refresh and display the local index")
    path = actions.add_parser("path", help="resolve an input or a successful output")
    path.add_argument("reference")
    cameras = actions.add_parser("cameras", help="convert a capture into calibrated camera JSON")
    cameras.add_argument("source", type=Path)
    cameras.add_argument("output", type=Path)
    cameras.add_argument("--format", choices=("npz", "colmap", "nerfstudio", "json"))
    cameras.add_argument("--reserve", type=int, nargs="+", help="additional reserved frame IDs")
    cameras.add_argument(
        "--scale", type=float, help="metres per source unit for imported translations"
    )
    pipeline.options(
        actions.add_parser("reconstruct", help="build an editable scene with AHA-3D"), "reconstruct"
    )
    pipeline.options(
        actions.add_parser("evaluate", help="score a scene from reserved cameras"), "evaluate"
    )
    route = actions.add_parser(
        "flight", help="assemble, sample, train or compare novel views (see docs/flight.md)"
    )
    route.add_argument("step", choices=flight.OUTPUTS)
    route.add_argument("arguments", nargs=argparse.REMAINDER)
    args = list(sys.argv[1:] if argv is None else argv)
    split = args.index("--") if "--" in args else len(args)
    opts = parser.parse_args(args[:split])
    if split < len(args) and opts.action not in ("run", "tool"):
        parser.error("Only run and tool accept a command after --")
    try:
        if opts.action == "doctor":
            unknown = set(opts.profiles) - {"blender", *tools.PROFILES}
            if unknown:
                parser.error(f"Unknown tools: {', '.join(sorted(unknown))}")
            return tools.doctor(opts.profiles, opts.json)
        if opts.action == "setup":
            return tools.setup(opts.profiles, opts.dry_run, opts.weights)
        if opts.action == "tool":
            if not args[split + 1 :]:
                parser.error("Pass profile arguments after --")
            return tools.launch(opts.profile, args[split + 1 :])
        if opts.action == "init":
            ws.init(opts.directory.resolve())
            print(opts.directory / "INDEX.md")
            return 0
        if opts.action == "cameras":
            from .cameras import export

            export(opts.source, opts.output, opts.format, opts.reserve, opts.scale)
            return 0
        if opts.action == "flight" and opts.arguments in (["--help"], ["-h"]):
            print(f"scenewrite flight {opts.step} {flight.USAGE[opts.step]}")
            return 0
        root = opts.project.resolve()
        if (
            not (root / "project.json").is_file()
            or ws.load(root / "project.json").get("schema") != 1
        ):
            raise ValueError(f"No SceneWrite project in {root}. Use init or -p DIRECTORY.")
        if opts.action in {"reconstruct", "evaluate"}:
            return pipeline.run(root, opts)
        if opts.action == "add":
            ws.add(root, opts.name, opts.path, opts.kind, opts.frame, opts.note)
        elif opts.action == "path":
            print(ws.resolve(root, opts.reference))
        elif opts.action == "status":
            print(ws.index(root), end="")
        elif opts.action == "flight":
            return flight.run(root, opts.step, opts.arguments)
        elif opts.action == "run":
            return ws.run(root, opts.stage, args[split + 1 :], opts.expect, opts.frame, opts.note)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.exit(1, f"scenewrite: {exc}\n")
    return 0
