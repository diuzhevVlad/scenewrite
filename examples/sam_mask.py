"""Generate one candidate cabinet or part mask for review with SAM ViT-B."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("image", type=Path)
parser.add_argument("frame", type=int)
parser.add_argument("part", type=int)
parser.add_argument("--box", nargs=4, type=int, required=True, metavar=("X0", "Y0", "X1", "Y1"))
parser.add_argument("--checkpoint", type=Path, default=os.getenv("SCENEWRITE_SAM_CHECKPOINT"))
args = parser.parse_args()
if args.checkpoint is None or not args.checkpoint.is_file():
    parser.error("Pass --checkpoint for SAM ViT-B or use scenewrite setup sam --weights")
image = np.asarray(Image.open(args.image).convert("RGB"))
height, width = image.shape[:2]
x0, y0, x1, y1 = args.box
if not (args.part > 0 and 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
    parser.error("Check positive part ID and box coordinates in pixels")
output = Path(f"{args.frame}-{args.part}.npy")
if output.exists():
    raise FileExistsError(output)
torch.set_num_threads(min(8, torch.get_num_threads()))
model = sam_model_registry["vit_b"]()
model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
predictor = SamPredictor(model.eval())
predictor.set_image(image)
masks, scores, _ = predictor.predict(box=np.array(args.box), multimask_output=False)
with output.open("xb") as stream:
    np.save(stream, masks[0].astype(bool))
print(
    f"Review {output} before use. SAM predicted IoU {scores[0]:.3f}, area {masks[0].sum()} pixels."
)
