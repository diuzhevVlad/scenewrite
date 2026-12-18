"""One local input registry and one self-contained directory per command."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, text: str) -> None:
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        f.write(text)
    Path(f.name).replace(path)


def save(path: Path, obj: dict) -> None:
    write(path, json.dumps(obj, indent=2, allow_nan=False) + "\n")


def name_check(name: str) -> None:
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", name) or re.search(r"-[0-9]{3,}$", name):
        raise ValueError(
            f"Use a short lowercase ID like north_hall or slam. Reserved suffix -NNN in {name!r}"
        )


def init(root: Path) -> None:
    root.mkdir(exist_ok=False, parents=True)
    (root / ".gitignore").write_text("*\n")
    for folder in ("inputs", "runs", "data"):
        (root / folder).mkdir()
    save(root / "project.json", {"schema": 1, "created": now()})
    write(
        root / "NOTES.md",
        "# Project notes\n\n## Goal and acceptance criteria\n\n## Frames, units and clocks\n\n## Splits and shared evidence\n\n## Decisions and next steps\n",
    )
    index(root)


def fingerprint(path: Path) -> dict:
    if path.is_dir():
        return {"type": "directory"}
    if not path.is_file():
        raise ValueError(f"Expected a local file or directory: {path}")
    stat = path.stat()
    info = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if stat.st_size <= 1024 * 1024:
        info["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return info


def add(root: Path, name: str, path: Path, kind: str, frame: str, note: str) -> None:
    name_check(name)
    path = path.expanduser().resolve(strict=True)
    if path == root or path in root.parents:
        raise ValueError("Choose a source separate from the workspace and its parents")
    record = {
        "kind": kind,
        "frame": frame,
        "note": note,
        "created": now(),
        "path": str(path.relative_to(root) if path.is_relative_to(root) else path),
        "fingerprint": fingerprint(path),
    }
    target = root / "inputs" / f"{name}.json"
    with target.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    index(root)


def child(base: Path, relative: str) -> Path:
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"Expected a relative artifact path: {relative}")
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f"Reference leaves its source: {relative}")
    return path


def resolve(root: Path, ref: str) -> Path:
    name, _, suffix = ref.removeprefix("@").partition("/")
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", name):
        raise ValueError(f"Invalid reference {ref!r}")
    source = root / "inputs" / f"{name}.json"
    if source.is_file():
        data = load(source)
        base = root / data["path"]
        if fingerprint(base) != data["fingerprint"]:
            raise ValueError(f"{name} changed. Register the revision with a new ID.")
    else:
        folder = root / "runs" / name
        manifest = folder / "run.json"
        previous = load(manifest) if manifest.is_file() else {}
        if previous.get("status") != "success":
            raise ValueError(f"No input or successful run named {name}")
        base = folder / "output"
        artifact = previous.get("artifacts", {}).get(suffix)
        if artifact and fingerprint(child(base, suffix)) != artifact:
            raise ValueError(f"Recorded output changed: {ref}. Create a fresh run.")
    return child(base, suffix).resolve(strict=True)


def index(root: Path) -> str:
    lines = ["# Local reconstruction", "", "[Project notes](NOTES.md)", "", "## Inputs", ""]
    for path in sorted((root / "inputs").glob("*.json")):
        data = load(path)
        location = root / data["path"]
        state = "missing" if not location.exists() else ""
        if not state and fingerprint(location) != data["fingerprint"]:
            state = "changed"
        lines.append(
            f"- [@{path.stem}](inputs/{path.name}) · {data['kind']} · {data['frame']} "
            f"· `{data['path']}` {state} {data['note']}"
        )
    lines += ["", "## Runs", ""]
    runs = [(p.parent.name, load(p)) for p in (root / "runs").glob("*/run.json")]
    for name, run in sorted(runs, key=lambda row: row[1]["started"]):
        base = f"runs/{name}"
        refs = ", ".join(run["inputs"]) or "no registered inputs"
        lines += [
            f"- [@{name}]({base}/run.json) · **{run['status']}** · {run['started']} · {run['frame']} · {run['note']}",
            f"  - {refs} → [output]({base}/output/) · [log]({base}/run.log) · [notes]({base}/NOTES.md)",
        ]
        for label, saved in run.get("artifacts", {}).items():
            item = root / base / "output" / label
            flag = "missing" if not item.exists() else ""
            if not flag and fingerprint(item) != saved:
                flag = "changed"
            lines.append(f"  - [`{label}`](<{base}/output/{label}>) {flag}".rstrip())
        if run.get("error"):
            lines.append(f"  - {run['error']}")
    text = "\n".join(lines) + "\n"
    write(root / "INDEX.md", text)
    return text


def allocate(root: Path, stage: str) -> Path:
    name_check(stage)
    number = 1
    while True:
        folder = root / "runs" / f"{stage}-{number:03}"
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            number += 1


def run(
    root: Path, stage: str, command: list[str], expected: list[str], frame: str, note: str
) -> int:
    if not command:
        raise ValueError("Supply the command after --")
    refs = {
        arg: resolve(root, arg)
        for arg in command
        if arg.startswith("@") and not arg.startswith("@@")
    }
    argv = [str(refs[a]) if a in refs else a[1:] if a.startswith("@@") else a for a in command]
    for artifact in expected:
        if not Path(artifact).parts or Path(artifact).is_absolute() or ".." in Path(artifact).parts:
            raise ValueError(f"Invalid output name: {artifact}")
    folder = allocate(root, stage)
    output = folder / "output"
    output.mkdir()
    scratch = folder / "scratch"
    scratch.mkdir()
    env = os.environ.copy()
    env.update(SCENEWRITE_SCRATCH=str(scratch), SCENEWRITE_OUTPUT=str(output))
    record = {
        "schema": 1,
        "id": folder.name,
        "started": now(),
        "status": "running",
        "command": command,
        "argv": argv,
        "cwd": "output",
        "frame": frame,
        "note": note,
        "inputs": {ref: {"path": str(path), **fingerprint(path)} for ref, path in refs.items()},
        "expected": expected,
        "runner_python": platform.python_version(),
        "executable": shutil.which(argv[0]),
    }
    manifest = folder / "run.json"
    save(manifest, record)
    write(
        folder / "NOTES.md",
        f"# {folder.name}\n\n{note}\n\n## Method and assumptions\n\n## Findings and decision\n\n## Next step\n",
    )
    print(f"{folder.name} · {shlex.join(command)}", file=sys.stderr, flush=True)
    code = 1
    try:
        with (folder / "run.log").open("wb") as log:
            index(root)
            with subprocess.Popen(
                argv, cwd=output, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
            ) as proc:
                for block in iter(lambda: proc.stdout.read1(65536), b""):
                    log.write(block)
                    log.flush()
                    sys.stdout.buffer.write(block)
                    sys.stdout.flush()
                code = proc.wait()
        record["exit_code"] = code
        if code:
            record["error"] = f"Command exited with {code}"
        else:
            missing = [key for key in expected if not child(output, key).exists()]
            if missing:
                raise ValueError("Missing declared output: " + ", ".join(missing))
            record["artifacts"] = {key: fingerprint(child(output, key)) for key in expected}
            record["status"] = "success"
    except (OSError, ValueError, KeyboardInterrupt) as exc:
        code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        record["error"] = str(exc) or "Interrupted"
        print(record["error"], file=sys.stderr)
    finally:
        if record["status"] != "success":
            record["status"] = "interrupted" if code == 130 else "failed"
        record["ended"] = now()
        record["outputs"] = sorted(p.name for p in output.iterdir())
        save(manifest, record)
        index(root)
    return code
