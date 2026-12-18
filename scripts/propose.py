"""Write a candidate parts file for one axis-aligned box from selected scan points and masks."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scenewrite.cameras import validate  # noqa: E402
from scenewrite.fit import fit_xy  # noqa: E402


def propose(parts, cameras, part_id, points, mask_dir):
    validate(cameras)
    matches = [p for p in parts if p["id"] == part_id]
    if len(matches) != 1:
        raise ValueError("Expected exactly one part with the requested ID")
    part = matches[0]
    masks, poses = [], []
    for view in cameras["views"]:
        if view["hold"]:
            continue
        path = mask_dir / f"{view['id']}-{part_id}.npy"
        if path.is_file():
            mask = np.load(path)
            if mask.shape != tuple(reversed(cameras["size"])) or mask.dtype != bool:
                raise ValueError(f"Expected a boolean mask at camera resolution: {path}")
            masks.append(mask)
            poses.append(view["c2w"])
    if len(masks) < 2:
        raise ValueError("Provide at least two working masks for the same object")
    center = fit_xy(
        part["center"], part["size"], points=points, masks=masks, K=cameras["K"], c2w=poses
    )
    return [dict(p, center=center.tolist()) if p is part else p for p in parts]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", type=Path)
    parser.add_argument("cameras", type=Path)
    parser.add_argument("part", type=int)
    parser.add_argument("points", type=Path, help="Nx3 scan returns for just this part")
    parser.add_argument("masks", type=Path, help="directory of reviewed FRAME-PART.npy masks")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        candidate = propose(
            json.loads(args.parts.read_text()),
            json.loads(args.cameras.read_text()),
            args.part,
            np.load(args.points),
            args.masks,
        )
        with args.output.open("x") as stream:
            json.dump(candidate, stream, indent=2, allow_nan=False)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
