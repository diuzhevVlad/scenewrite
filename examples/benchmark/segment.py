"""One SAM encoding per working image, using prompts from the initial boxes only."""

import os
import sys
import time
from itertools import product

import numpy as np
import torch
from segment_anything import SamPredictor, sam_model_registry

torch.set_num_threads(min(8, torch.get_num_threads()))
data = np.load(sys.argv[1])
t = time.perf_counter()
model = sam_model_registry["vit_b"]()
model.load_state_dict(
    torch.load(os.environ["SCENEWRITE_SAM_CHECKPOINT"], map_location="cpu", weights_only=True)
)
predictor = SamPredictor(model.eval())
loaded = time.perf_counter()
masks = []
boxes = []
images = data["rgb"]
h, w = images.shape[1:3]
for view, img in zip(data["c2w"], images, strict=True):
    predictor.set_image(img[:, :, :3])
    group = []
    prompts = []
    for xy, size in zip(data["start"], data["sizes"], strict=True):
        corners = np.array(list(product([-0.5, 0.5], repeat=3))) * size + [*xy, size[2] / 2]
        pix = (corners - view[:3, 3]) @ view[:3, :3] @ data["K"].T
        uv = pix[:, :2] / pix[:, 2:]
        bbox = np.clip(np.r_[uv.min(0) - 5, uv.max(0) + 5], 0, [w, h, w, h])
        mask, _, _ = predictor.predict(box=bbox, multimask_output=False)
        group.append(mask[0])
        prompts.append(bbox)
    masks.append(group)
    boxes.append(prompts)
np.savez(
    "masks.npz",
    masks=masks,
    prompts=boxes,
    load_s=loaded - t,
    inference_s=time.perf_counter() - loaded,
)
