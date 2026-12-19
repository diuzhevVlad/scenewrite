"""Optional upstream runtimes. Keep AHA's tools and configuration beside its source."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

AHA_URL = "https://github.com/KevinXu02/aha-3d.git"
AHA_REV = "1ab92dcc7325d1c1640686bc715da353a239fb6b"
SAM3_REV = "8a0d491a3db545df8ef4a72893a01dbb5de8a33d"
WEIGHTS_REV = "3c879f39826c281e95690f02c7821c4de09afae7"
WEIGHTS_SHA = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
SAM3_PACKAGES = [
    "torch==2.8.0",
    "torchvision==0.23.0",
    "numpy==1.26.4",
    "setuptools<81",
    "timm==1.0.32",
    "einops",
    "scipy",
    "opencv-python-headless==4.11.0.86",
    "huggingface_hub[cli]==0.36.0",
    "pycocotools",
    "psutil",
    "wandb",
    f"sam3 @ git+https://github.com/facebookresearch/sam3.git@{SAM3_REV}",
]
AHA_CHECK = """import aha3d, skimage, yaml, scipy, cv2, embreex
from pathlib import Path
from importlib.metadata import version
root = Path(aha3d.__file__).resolve().parents[2]
if not (root/'configs/run.gpt-6.3-astra.example.json').is_file() or not (root/'tools').is_dir():
    raise RuntimeError('AHA needs an editable source checkout with configs and tools')
print('aha3d', version('aha3d'), root)
"""
SAM3_CHECK = """import torch
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from importlib.resources import files
if not files('sam3').joinpath('assets/bpe_simple_vocab_16e6.txt.gz').is_file():
    raise RuntimeError('Missing SAM3 tokenizer vocabulary')
if not torch.cuda.is_available():
    raise RuntimeError('SAM3 requires CUDA')
print('SAM3',torch.__version__,torch.cuda.get_device_name())
"""


def aha_plan(home: Path, python: str) -> list[list[str]]:
    root = home / "sources" / f"aha3d-{AHA_REV}"
    git = ["git", "-C", str(root)]
    commands = []
    if not (root / ".git").exists():
        if root.exists():
            raise ValueError(f"Expected a fresh checkout directory at {root}")
        commands.append(["git", "init", "-q", str(root)])
    if not (root / "pyproject.toml").exists():
        commands += [
            [*git, "fetch", "--depth=1", AHA_URL, AHA_REV],
            [*git, "checkout", "--detach", AHA_REV],
        ]
    else:
        rev = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        if rev != AHA_REV:
            raise ValueError(f"Unexpected AHA checkout at {root}")
    commands.append(
        [
            "uv",
            "pip",
            "install",
            "--python",
            python,
            "-e",
            f"{root}[pipeline]",
            "pyyaml",
            "scikit-image",
        ]
    )
    return commands


def sam3_checkpoint(home: Path) -> Path:
    return (
        Path(os.getenv("SCENEWRITE_SAM3_CHECKPOINT", home / "weights" / "sam3.pt"))
        .expanduser()
        .absolute()
    )


def weights_command(python: str, home: Path) -> list[str]:
    # The Hub client uses its own local login. No credentials in argv, projects or logs.
    return [
        python,
        "-c",
        """import hashlib, sys
from pathlib import Path
from huggingface_hub import hf_hub_download
target, revision, expected = sys.argv[1:]
target = Path(target)
if not target.exists():
    if target.name != 'sam3.pt':
        sys.exit('Set SCENEWRITE_SAM3_CHECKPOINT to an existing file or use sam3.pt')
    hf_hub_download('facebook/sam3', 'sam3.pt', revision=revision, local_dir=target.parent)
with target.open('rb') as f:
    if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
        sys.exit('SAM3 checkpoint checksum mismatch')
""",
        str(sam3_checkpoint(home)),
        WEIGHTS_REV,
        WEIGHTS_SHA,
    ]
