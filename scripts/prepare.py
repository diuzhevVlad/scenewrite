"""Compatibility entry point for the original NumPy capture workflow."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scenewrite.cameras import prepare  # noqa: E402,F401
from scenewrite.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["cameras", *sys.argv[1:]]))
