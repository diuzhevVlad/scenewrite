"""Install and probe optional reconstruction tools outside the core environment."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from . import backends

# Keep the torch pair matched to the upstream compiled extension.
PACKAGES = {
    "sam3": backends.SAM3_PACKAGES,
    "rosbags": ["rosbags==0.11.11"],
    "colmap": ["pycolmap==3.13.0"],
    "blenderproc": ["blenderproc==2.8.0", "setuptools<81", "numpy==1.26.4"],
    "sam": [
        "--index",
        "https://download.pytorch.org/whl/cpu",
        "torch==2.8.0+cpu",
        "torchvision==0.23.0+cpu",
        "numpy==2.2.6",
        "segment-anything @ https://github.com/facebookresearch/segment-anything/archive/dca509fe793f601edb92606367a655c15ac00fdf.zip",
    ],
    "gsplat": [
        "torch==2.4.1",
        "numpy==1.26.4",
        "plyfile==1.1.3",
        "scipy==1.15.3",
        "opencv-python-headless==4.11.0.86",
        "embreex==4.4.0.post1",
        "moderngl==5.12.0",
        "packaging==24.2",
        "setuptools==78.1.0",
        "gsplat @ https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu121-cp310-cp310-linux_x86_64.whl",
    ],
}
IMAGES = {
    "glim": "koide3/glim_ros2@sha256:c94b84fe0eb2b5398fc6601dffbcbfdbbd572cc173154edd2eac53c096c014f5",
    "glim-gpu": "koide3/glim_ros2@sha256:fef67fa47529ba9279400fc41a914df030a1c8ec9a466512be76c9dfe06bc70a",
}
PROFILES = ("aha3d", *PACKAGES, *IMAGES)
SAM_FILE = "sam_vit_b_01ec64.pth"
SAM_SHA256 = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
# Blender 4.2 ships its own NumPy. Keep pip from replacing it with a newer ABI.
BPROC_CONSTRAINTS = """numpy==1.24.3
scipy==1.13.1
pillow==10.3.0
matplotlib==3.9.0
contourpy==1.2.1
tifffile==2024.7.2
opencv-contrib-python==4.10.0.82
"""
CHECKS = {
    "aha3d": backends.AHA_CHECK,
    "sam3": backends.SAM3_CHECK,
    "rosbags": "from rosbags.highlevel import AnyReader; from importlib.metadata import version; print('rosbags',version('rosbags'))",
    "colmap": "import pycolmap as c; c.Reconstruction(); print('pycolmap', c.__version__)",
    "sam": """import torch, torchvision
from segment_anything import SamPredictor, sam_model_registry
torchvision.ops.nms(torch.zeros(1,4), torch.ones(1), .5)
print('SAM ViT-B, torch',torch.__version__, 'CPU')""",
    "gsplat": """import torch,gsplat,cv2,scipy,moderngl
from embreex import rtcore_scene
if not torch.cuda.is_available():
    raise RuntimeError('No CUDA device visible to PyTorch')
from gsplat import rasterization
def t(x):
    return torch.tensor(x,device='cuda',dtype=torch.float32)
means=t([[0,0,2]]).requires_grad_()
rgb,alpha,_=rasterization(means,t([[1,0,0,0]]),t([[.2,.2,.2]]),t([.8]),t([[1,0,0]]),
    torch.eye(4,device='cuda')[None],t([[[32,0,16],[0,32,16],[0,0,1]]]),32,32,packed=False)
rgb.sum().backward()
if not (alpha.max()>0 and torch.isfinite(means.grad).all()):
    raise RuntimeError('Invalid Gaussian render or gradients')
print('gsplat',gsplat.__version__,torch.cuda.get_device_name(), 'forward + backward')""",
}


def home() -> Path:
    checkout = Path(__file__).resolve().parents[1]
    default = (
        checkout / ".tools"
        if (checkout / "pyproject.toml").is_file()
        else Path.home() / ".scenewrite" / "tools"
    )
    return Path(os.getenv("SCENEWRITE_TOOLS", str(default))).expanduser().resolve()


def program(name: str, binary: str = "python") -> str:
    if name in ("aha3d", "sam3") and binary == "python":
        external = os.getenv(f"SCENEWRITE_{name.upper()}_PYTHON")
        if external:
            return str(Path(external).expanduser().absolute())
    if os.name == "nt":
        return str(home() / name / "Scripts" / (binary + ".exe"))
    return str(home() / name / "bin" / binary)


def checkpoint() -> Path:
    return Path(
        os.getenv("SCENEWRITE_SAM_CHECKPOINT", str(home() / "weights" / SAM_FILE))
    ).expanduser()


def fetch_weights() -> None:
    target = home() / "weights" / SAM_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if digest(target) != SAM_SHA256:
            raise ValueError(f"Existing checkpoint has a different hash: {target}")
        return
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / SAM_FILE
        with (
            urllib.request.urlopen(
                "https://dl.fbaipublicfiles.com/segment_anything/" + SAM_FILE, timeout=120
            ) as response,
            path.open("wb") as stream,
        ):
            shutil.copyfileobj(response, stream)
        if digest(path) != SAM_SHA256:
            raise ValueError("Unexpected SAM checkpoint checksum")
        path.replace(target)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def install_plan(name: str) -> list[list[str]]:
    if name in IMAGES:
        return [["docker", "pull", IMAGES[name]]]
    if name in ("aha3d", "sam3") and os.getenv(f"SCENEWRITE_{name.upper()}_PYTHON"):
        return []
    commands = []
    folder = home() / name
    if not (folder / "pyvenv.cfg").is_file():
        if folder.exists():
            raise ValueError(
                f"Refusing to overwrite {folder}. Select another SCENEWRITE_TOOLS directory."
            )
        commands.append(
            ["uv", "venv", "--python", "3.10" if name == "gsplat" else "3.12", str(folder)]
        )
    if name == "aha3d":
        return commands + backends.aha_plan(home(), program(name))
    commands.append(["uv", "pip", "install", "--python", program(name), *PACKAGES[name]])
    return commands


def setup(names: list[str], dry_run: bool, weights: bool) -> int:
    if weights and not {"sam", "sam3"}.intersection(names):
        raise ValueError("--weights requires sam or sam3")
    for name in names:
        if (
            not dry_run
            and name in ("gsplat", "sam", "aha3d", "sam3", *IMAGES)
            and (sys.platform, platform.machine()) != ("linux", "x86_64")
        ):
            raise ValueError(
                f"{name} setup targets Linux x86_64. See docs/tools.md for external environments."
            )
        commands = install_plan(name)
        if name == "sam3" and weights:
            commands.append(backends.weights_command(program(name), home()))
        for cmd in commands:
            print(shlex.join(cmd), flush=True)
            if dry_run:
                continue
            if cmd[0] == "uv" and not shutil.which("uv") and os.getenv("UV"):
                cmd[0] = os.environ["UV"]
            if not shutil.which(cmd[0]):
                raise ValueError(f"Install {cmd[0]} first. See docs/tools.md")
            result = subprocess.run(cmd, check=False)
            if result.returncode:
                return result.returncode
        if name == "sam" and weights:
            print("SAM ViT-B checkpoint (358 MiB) →", home() / "weights" / SAM_FILE, flush=True)
            if not dry_run:
                fetch_weights()
    return 0 if dry_run else doctor(names, False)


def probe(name: str) -> list[str]:
    if name == "blender":
        return [os.environ.get("SCENEWRITE_BLENDER", "blender"), "--version"]
    if name == "blenderproc":
        return [program(name, "blenderproc"), "--version"]
    if name in IMAGES:
        gpu = ["--gpus", "all"] if name == "glim-gpu" else []
        check = "source /opt/ros/humble/setup.bash && source /root/ros2_ws/install/setup.bash && ros2 pkg executables glim_ros | grep 'glim_ros glim_rosbag$'"
        if gpu:
            check += " && nvidia-smi --query-gpu=name --format=csv,noheader"
        return [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--pull",
            "never",
            *gpu,
            "--entrypoint",
            "bash",
            IMAGES[name],
            "-c",
            check,
        ]
    return [program(name), "-c", CHECKS[name]]


def doctor(names: list[str], as_json: bool) -> int:
    rows = []
    for name in names or ["blender"]:
        try:
            result = subprocess.run(
                probe(name), capture_output=True, text=True, timeout=90, check=False
            )
            ok = result.returncode == 0
            info = (result.stdout if ok else result.stderr or result.stdout).strip()
            if ok and name == "blender":
                info = info.splitlines()[0]
            if ok and name == "blenderproc":
                info += " launcher only. Run the passes example to test Blender."
            if ok and name == "sam3":
                info += " · " + (
                    "checkpoint present"
                    if backends.sam3_checkpoint(home()).is_file()
                    else "no checkpoint, run setup sam3 --weights after Hub login"
                )
            if ok and name == "aha3d":
                for command in ("codex", "Xvfb"):
                    info += f" · {command} " + (
                        "found" if shutil.which(command) else "missing (needed for live runs)"
                    )
            if ok and name == "sam":
                info += " · " + (
                    "checkpoint present"
                    if checkpoint().is_file()
                    else "no checkpoint, run setup sam --weights"
                )
        except (OSError, subprocess.TimeoutExpired) as exc:
            ok, info = False, str(exc)
        if not ok:
            info = info[-500:] + (
                " · set SCENEWRITE_BLENDER"
                if name == "blender"
                else f" · try scenewrite setup {name}"
            )
        rows.append({"tool": name, "ok": ok, "detail": info})
        if not as_json:
            print("OK" if ok else "FAIL", name, info, flush=True)
    if as_json:
        print(json.dumps(rows, indent=2))
    return int(any(not row["ok"] for row in rows))


def launch(name: str, args: list[str]) -> int:
    if name in IMAGES:
        return map_bag(name, args)
    binary = program(name, "blenderproc" if name == "blenderproc" else "python")
    if not Path(binary).is_file():
        raise ValueError(f"Run scenewrite setup {name} first.")
    env = os.environ.copy()
    if name == "aha3d":
        args = ["-m", "aha3d", *args]
    if name == "sam3":
        env["SCENEWRITE_SAM3_CHECKPOINT"] = str(backends.sam3_checkpoint(home()))
    if name == "sam":
        env["SCENEWRITE_SAM_CHECKPOINT"] = str(checkpoint())
    if name == "blenderproc" and args and args[0] in ("run", "debug", "quickstart"):
        if not {"--custom-blender-path", "--blender-install-path"}.intersection(args):
            runtime = os.getenv("SCENEWRITE_BPROC_RUNTIME")
            options = (
                ["--custom-blender-path", runtime]
                if runtime
                else ["--blender-install-path", str(home() / "runtime")]
            )
            args = [args[0], *options, *args[1:]]
        with tempfile.TemporaryDirectory() as tmp:
            constraint = Path(tmp) / "constraints.txt"
            constraint.write_text(BPROC_CONSTRAINTS)
            env.setdefault("PIP_CONSTRAINT", str(constraint))
            return subprocess.run([binary, *args], env=env, check=False).returncode
    return subprocess.run([binary, *args], env=env, check=False).returncode


def map_bag(name: str, args: list[str]) -> int:
    """Run GLIM in a disposable container with only a new output directory writable."""
    if len(args) != 2:
        raise ValueError(f"Usage: scenewrite tool {name} -- ROSBAG_DIRECTORY CONFIG_DIRECTORY")
    bag, config = (Path(arg).resolve(strict=True) for arg in args)
    if not (bag / "metadata.yaml").is_file() or not (config / "config.json").is_file():
        raise ValueError("Expected bag/metadata.yaml and config/config.json")
    if sys.platform != "linux" or not shutil.which("docker"):
        raise ValueError("The GLIM runner requires Linux with Docker.")
    target = Path.cwd() / "map"
    if any("," in str(p) for p in (bag, config, target)):
        raise ValueError("Docker bind mounts require paths without commas")
    if any(p in target.parents for p in (bag, config)):
        raise ValueError("Keep the result outside both source directories")
    gpu = ["--gpus", "all"] if name == "glim-gpu" else []
    target.mkdir(exist_ok=False)
    command = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--pull",
        "never",
        "--shm-size=512m",
        *gpu,
        "--mount",
        f"type=bind,source={bag},target=/bag,readonly",
        "--mount",
        f"type=bind,source={config},target=/config,readonly",
        "--mount",
        f"type=bind,source={target},target=/map",
        "-e",
        f"RESULT_OWNER={os.getuid()}:{os.getgid()}",
        "-e",
        "ROS_LOCALHOST_ONLY=1",
        "--entrypoint",
        "bash",
        IMAGES[name],
        "-ec",
        """source /opt/ros/humble/setup.bash
source /root/ros2_ws/install/setup.bash
trap 'chown -hR "$RESULT_OWNER" /map' EXIT
ros2 run glim_ros glim_rosbag /bag --ros-args -p config_path:=/config -p auto_quit:=true -p dump_path:=/map
test -s /map/traj_lidar.txt""",
    ]
    return subprocess.run(command, check=False).returncode
