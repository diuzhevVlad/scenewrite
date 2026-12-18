"""SceneWrite command-line entry point."""

import argparse
import sys
from pathlib import Path

from . import workspace as ws


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scenewrite")
    parser.add_argument(
        "-p", "--project", type=Path, default=Path.cwd(), help="workspace directory"
    )
    actions = parser.add_subparsers(dest="action", required=True)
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
    args = list(sys.argv[1:] if argv is None else argv)
    split = args.index("--") if "--" in args else len(args)
    opts = parser.parse_args(args[:split])
    if split < len(args) and opts.action != "run":
        parser.error("Only run accepts a command after --")
    try:
        if opts.action == "init":
            ws.init(opts.directory.resolve())
            print(opts.directory / "INDEX.md")
            return 0
        if opts.action == "cameras":
            from .cameras import export

            export(opts.source, opts.output, opts.format, opts.reserve, opts.scale)
            return 0
        root = opts.project.resolve()
        if (
            not (root / "project.json").is_file()
            or ws.load(root / "project.json").get("schema") != 1
        ):
            raise ValueError(f"No SceneWrite project in {root}. Use init or -p DIRECTORY.")
        if opts.action == "add":
            ws.add(root, opts.name, opts.path, opts.kind, opts.frame, opts.note)
        elif opts.action == "path":
            print(ws.resolve(root, opts.reference))
        elif opts.action == "status":
            print(ws.index(root), end="")
        elif opts.action == "run":
            return ws.run(root, opts.stage, args[split + 1 :], opts.expect, opts.frame, opts.note)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.exit(1, f"scenewrite: {exc}\n")
    return 0
