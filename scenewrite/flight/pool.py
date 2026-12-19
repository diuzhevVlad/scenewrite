"""Derive separate virtual-camera pools from an existing SceneWrite camera export."""

import json
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scenewrite.cameras import validate


def convert(model, root):
    validate(model)
    lens = model["K"][0][0] / model["size"][0]
    groups = {}
    for name in ("pool", "probe"):
        selected = [v for v in model["views"] if bool(v["hold"]) == (name == "probe")]
        if not selected:
            raise ValueError("Reserve at least one camera for independent probes")
        groups[name] = [v["id"] for v in selected]
        np.savez(
            root / f"{name}.npz",
            c2w=np.array([v["c2w"] for v in selected]),
            focal=np.full(len(selected), lens),
        )
    (root / "camera_ids.json").write_text(json.dumps(groups, indent=2))


if __name__ == "__main__":
    convert(json.loads(Path(sys.argv[1]).read_text()), Path.cwd())
