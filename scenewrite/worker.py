"""Run inside the isolated backend environment, in a fresh workspace output directory."""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

# The source checkout or installed wheel need not be installed in the backend venv.
if __name__ == "__main__":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from scenewrite import backends, pipeline, tools
from scenewrite import workspace as ws
from scenewrite.capture import Capture, bundle, require


def blender():
    path = shutil.which(os.environ.get("SCENEWRITE_BLENDER", "blender"))
    require(path, "Install Blender or set SCENEWRITE_BLENDER to its executable")
    # AHA resolves absolute symlinks. Snap launchers need to keep argv[0].
    if Path(path).resolve().name == "snap" and Path("/snap/blender/current/blender").is_file():
        return "/snap/blender/current/blender"
    return str(Path(path).absolute())


def export_inputs(opts, out):
    from aha3d.reference_inputs import load_reference_bundle
    from aha3d.video_input.fixed_inputs import load_inputs
    from aha3d.video_input.object_context import validate_reference

    src = opts.capture
    if opts.geometry == "pi3x":
        require(
            opts.stride == 1 and opts.max_edge is None and opts.max_views == 48,
            "Prepare a Pi3X bundle with the desired working frames and size first",
        )
        folder = src
        evidence = {"preselected": True}
        require(not (src / "poses.npz").exists(), "Use registered mode for a SceneWrite capture")
    else:
        folder = out / "bundle"
        evidence = bundle(
            Capture(src), folder, opts.stride, opts.max_views, opts.near, opts.max_edge
        )
    frames = folder / "observations.json"
    reference = folder / "reference_samples.npz"
    if not frames.is_file():
        from aha3d.video_input.frames import extract

        extract(folder / "inputs.json", out / "photos")
        frames = out / "photos/manifest.json"
    data = load_inputs(frames, folder / "cameras.json")
    require(len(data.frames) >= 2, "Need at least two views")
    require(
        not any(f.get("hold", 0) for f in data.frames + data.cameras["frames"]),
        "Pi3X input must contain working views only",
    )
    if reference.is_file():
        validate_reference(data, reference)
    else:
        require(not opts.sam3, "SAM3 shell fitting needs reference_samples.npz")
    if opts.geometry != "pi3x" or not reference.is_file():
        checked = load_reference_bundle(folder)
        samples = int(checked.valid.sum())
        require(samples > 0, "Empty reference bundle")
        if opts.geometry != "pi3x":
            require(samples == evidence["samples"], "AHA projection validation failed")
        evidence["samples"] = samples
    ws.save(
        out / "evidence.json", dict(**evidence, geometry=opts.geometry, frames=len(data.frames))
    )
    return dict(
        frames=str(frames),
        pi3x=str(folder),
        reference=str(reference) if reference.is_file() else None,
    )


def publish(run, out):
    result = ws.load(run / "all_result.json")
    geom = result["geometry"]
    require(
        geom["status"] == "completed_G"
        and geom.get("review_complete")
        and geom.get("handoff", {}).get("integrity") == "valid",
        "AHA returned partial geometry. Inspect the native run before retrying.",
    )
    appearance = result["appearance"]
    scene = Path(appearance["scene"]).resolve(strict=True)
    require(
        scene.is_relative_to(run.resolve())
        and scene.suffix == ".blend"
        and scene.stat().st_size == appearance["scene_file"]["size"] > 0,
        "Invalid AHA scene artifact",
    )
    target = out / "scene.blend"
    shutil.copyfile(scene, target)
    ws.save(
        out / "result.json",
        dict(
            scene=target.name,
            sha256=tools.digest(target),
            source=str(scene.relative_to(out)),
            geometry=geom["status"],
            unresolved=geom.get("unresolved_quality_findings", []),
            review=appearance["review"],
            formal_acceptance=appearance.get("formal_acceptance", False),
        ),
    )
    print("Scene:", target)


def reconstruct(opts, out):
    import aha3d

    root = Path(aha3d.__file__).resolve().parents[2]
    if not opts.dry_run:
        require(shutil.which("codex"), "Install and authenticate the Codex CLI before a live run")
        require(shutil.which("Xvfb"), "Install Xvfb for headless AHA diagnostics")
    cfg = ws.load(root / "configs/run.gpt-6.3-astra.example.json")
    require(opts.gpu >= 0, "Expected a nonnegative GPU index")
    runtime = dict(
        schema_version=1, python=sys.executable, blender=blender(), gpu=opts.gpu, threads=6
    )
    if opts.sam3:
        checkpoint = backends.sam3_checkpoint(tools.home())
        require(
            checkpoint.is_file() and checkpoint.stat().st_size > 0,
            "Missing sam3.pt. Set SCENEWRITE_SAM3_CHECKPOINT or run setup sam3 --weights",
        )
        runtime["sam3"] = dict(python=tools.program("sam3"), checkpoint=str(checkpoint))
    run = out / "native"
    cfg.update(
        name="registered_scene",
        runtime=str(out / "runtime.json"),
        out=str(run),
        input=export_inputs(opts, out),
    )
    geometry = cfg["geometry"]
    geometry.update(
        parallel_workers=opts.workers, coverage_mode="agent" if opts.workers == 1 else "parallel"
    )
    geometry["shell_stage"]["enabled"] = opts.sam3
    if opts.model:
        for section in (geometry, geometry["shell_stage"], cfg["appearance"]):
            section["model"] = opts.model
    prompt = (
        "Use only the supplied working views and geometry. Preserve calibration and world coordinates. "
        "Check scale, visibility and support across views. Keep unknown regions explicit. "
        "Model stable, supported structures first. Do not assume a room, flat ground or a particular object class. "
        "Flag ambiguous geometry and transient objects for review. Separate material and lighting effects. "
        "Preserve inputs. Do not query external assets, other runs or evaluation data. "
        "Verify the editable scene from a novel viewpoint as well as the calibrated cameras."
    )
    if opts.geometry != "pi3x":
        prompt += " Registered XYZ is sparse and metric. Missing depths are unknown. Check thin and transparent surfaces."
    if opts.brief:
        prompt += "\nProject brief:\n" + opts.brief.read_text(encoding="utf-8")
    geometry["task_instructions"] = cfg["appearance"]["task_instructions"] = prompt
    ws.save(out / "runtime.json", runtime)
    ws.save(out / "config.json", cfg)
    cmd = [sys.executable, "-m", "aha3d", "--root", str(root)]
    conf = ["--config", str(out / "config.json")]
    env = os.environ.copy()
    # Do not forward Hub credentials to reconstruction agents.
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        env.pop(key, None)
    env["PYTHONPATH"] = str(root / "src")

    def invoke(args, log):
        with (out / log).open("w") as stream:
            result = subprocess.run([*cmd, *args], cwd=root, env=env, stdout=stream)
        if result.returncode:
            print((out / log).read_text()[-1500:], file=sys.stderr)
            raise ValueError(f"AHA exited with {result.returncode}. Inspect {log} and run.log")

    invoke(["check-config", *conf], "check.log")
    args = ["run", *conf, "--stage", "all"]
    invoke([*args, "--dry-run"], "plan.json")
    ws.load(out / "plan.json")
    print("Validated plan:", out / "plan.json", flush=True)
    if not opts.dry_run:
        if opts.sam3:
            subprocess.run(tools.probe("sam3"), check=True, env=env)
        invoke(args, "driver.log")
        publish(run, out)


def main():
    parser = argparse.ArgumentParser()
    action = sys.argv[1]
    pipeline.options(parser, action, ref=Path)
    if action == "evaluate":
        parser.add_argument("--evidence", type=Path)
    opts = parser.parse_args(sys.argv[2:])
    out = Path.cwd()
    require(
        str(out) == os.environ.get("SCENEWRITE_OUTPUT"),
        "Use the SceneWrite CLI to start a tracked run",
    )
    require(math.isfinite(opts.near) and opts.near >= 0, "Invalid near cutoff")
    if action == "reconstruct":
        reconstruct(opts, out)
    else:
        from scenewrite.evaluate import evaluate

        evaluate(opts, out, blender())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError, subprocess.CalledProcessError) as exc:
        sys.exit(f"scenewrite: {exc}")
