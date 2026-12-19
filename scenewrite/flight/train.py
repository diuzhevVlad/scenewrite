"""Geometry constrained 3DGS. Training has no access to the evaluation cameras or images."""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import gsplat
import numpy as np
import torch

if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gsplat import rasterization

from scenewrite.flight.anchors import initialize, sample
from scenewrite.flight.data import Sources, calibration


def gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def draw(q, v, k, w, h, degree=1, packed=False):
    return rasterization(
        q[:, :3].contiguous(),
        q[:, 3:7].contiguous(),
        q[:, 7:10].exp().contiguous(),
        q[:, 10].sigmoid().contiguous(),
        q[:, 11 : 11 + 3 * (degree + 1) ** 2].reshape(-1, (degree + 1) ** 2, 3).contiguous(),
        v[None],
        k[None],
        w,
        h,
        near_plane=0.035,
        far_plane=120.0,
        sh_degree=degree,
        packed=packed,
        rasterize_mode="antialiased",
        eps2d=0.19,
    )


@torch.no_grad()
def frustum(p, v, k, width, height):
    # Conservative frustum for sparse updates. No mesh, depth image or learned mask at inference.
    xyz = p @ v[:3, :3].T + v[:3, 3]
    z = xyz[:, 2]
    lim = z[:, None] * gpu([width / 2, height / 2]) / k[0, 0] + 0.34
    ids = torch.where((z > -0.26) & (xyz[:, :2].abs() < lim).all(1))[0]
    return ids.int()


def similarity(pred, target):
    # Local luminance and contrast over 5x5 patches. Keep the optional stack pure Torch.
    x, y = pred.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2)
    moments = torch.cat([x, y, x * x, y * y, x * y], dim=1)
    a, b, xx, yy, xy = torch.nn.functional.avg_pool2d(moments, 5, stride=2).chunk(5, dim=1)
    return (
        ((2 * a * b + 0.0001) * (2 * (xy - a * b) + 0.0009))
        / ((a * a + b * b + 0.0001) * (xx + yy - a * a - b * b + 0.0009))
    ).mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra-views", action="append", default=[])
    parser.add_argument("mesh")
    parser.add_argument("views")
    parser.add_argument("--degree", type=int, choices=range(4), default=3)
    parser.add_argument("--spacing", type=float, default=0.026)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--limit", type=int, default=2300000)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.manual_seed(3224)
    rng = np.random.default_rng(8149)
    start = time.monotonic()
    source = Sources(args.views, args.extra_views)
    width, height = source.w // 2, source.h // 2
    if min(width, height) < 8 or min(args.epochs, args.spacing, args.stride, args.limit) <= 0:
        raise ValueError("Check positive training settings")
    V = gpu(np.linalg.inv(source.poses))
    K = gpu(calibration(source.focal, width, height))
    N = len(V)
    x = sample(source, args.mesh, args.spacing, args.stride)
    q, pitch = map(gpu, initialize(x, args.spacing, args.degree, int(args.limit * 0.72)))
    del x
    m = torch.zeros_like(q)
    u = torch.zeros_like(q)
    ref = q[:, :3].clone()
    lr = gpu(
        [0.0015] * 3
        + [0.002] * 4
        + [0.013] * 3
        + [0.082]
        + [0.019] * 3
        + [0.0025] * (q.shape[1] - 14)
    )
    imgs = torch.stack([torch.from_numpy(source.read(j)) for j in range(N)]).cuda()
    small = (
        torch.nn.functional.avg_pool2d(imgs.permute(0, 3, 1, 2).half(), 2)
        .byte()
        .permute(0, 2, 3, 1)
    )
    print("initial", len(q))
    views = [frustum(ref, V[j], K[j], width, height) for j in range(N)]
    print(
        "visible",
        np.percentile([len(a) for a in views], [0, 50, 95, 100]),
        "memory",
        torch.cuda.memory_allocated() / 1e9,
        "time",
        time.monotonic() - start,
    )

    @torch.no_grad()
    def split(energy, counts):
        # Split the longest principal axis of the largest multi-view residuals.
        nonlocal q, m, u, pitch, ref, views
        score = energy / counts.clamp_min(3.0).sqrt()
        n = min(int(0.16 * len(q)), max(0, args.limit - len(q)))
        if n == 0:
            return
        top = score.topk(n, sorted=False).indices
        top = top[(counts[top] >= 3) & (score[top] > 0)]
        chosen = q[top].clone()
        scale = chosen[:, 7:10].exp()
        axis = scale.argmax(1)
        direction = torch.nn.functional.one_hot(axis, 3).float()
        rot = torch.nn.functional.normalize(chosen[:, 3:7])
        tmp = 2 * torch.cross(rot[:, 1:], direction, dim=1)
        direction = direction + rot[:, :1] * tmp + torch.cross(rot[:, 1:], tmp, dim=1)
        offset = direction * torch.minimum(scale.max(1).values * 0.56, pitch[top] * 0.39)[:, None]
        chosen[torch.arange(len(axis), device="cuda"), axis + 7] += math.log(0.67)
        chosen[:, 10] -= 0.35
        origin = chosen[:, :3].clone()
        chosen[:, :3] = origin - offset
        q[top] = chosen
        chosen[:, :3] = origin + offset
        q = torch.cat((q, chosen))
        ref = torch.cat((ref, ref[top]))
        pitch = torch.cat((pitch, pitch[top]))
        m[top] = 0
        u[top] = 0
        m = torch.cat((m, torch.zeros_like(chosen)))
        u = torch.cat((u, torch.zeros_like(chosen)))
        views = [frustum(q[:, :3], V[j], K[j], width, height) for j in range(N)]
        print("split", len(top), "total", len(q), flush=True)

    cycles = args.epochs
    log = []
    for epoch in range(cycles):
        deg = min(args.degree, epoch // 3)
        lr_epoch = lr.clone()
        t = epoch / max(1, cycles - 1)
        lr_epoch[:3] *= 0.09**t
        lr_epoch[3:] *= 0.12 ** max(0, (t - 0.48) / 0.52)
        refine = epoch in (3, 7, 11) and epoch + 1 < cycles
        if refine:
            energy = torch.zeros(len(q), device="cuda")
            counts = torch.zeros_like(energy)
        err = 0.0
        for j in rng.permutation(N):
            idx = views[j]
            b = torch.index_select(q, 0, idx).requires_grad_()
            k = K[j].clone()
            if epoch >= 5 and (epoch % 3 or epoch >= cycles - 2):
                # Native-resolution crops, with the principal point shifted into the crop.
                x0, y0 = rng.integers([0, 0], [width + 1, height + 1]).tolist()
                target = imgs[j : j + 1, y0 : y0 + height, x0 : x0 + width].float() / 255.0
                k[:2] *= 2
                k[0, 2] -= x0
                k[1, 2] -= y0
            else:
                target = small[j : j + 1].float() / 255.0
            rgb, alpha, meta = draw(b, V[j], k, width, height, deg)
            if refine:
                meta["means2d"].retain_grad()
            l1 = (rgb - target).abs().mean()
            sim = similarity(rgb, target)
            loss = 0.80 * l1 + 0.20 * (1 - sim) + 0.012 * (1 - alpha).mean()
            loss.backward()
            with torch.no_grad():
                # Indexed Adam, bounded updates around the original surface hit.
                g = b.grad
                i = idx.long()
                if refine:
                    grad = meta["means2d"].grad[0].norm(dim=-1)
                    energy.index_add_(0, i, grad)
                    counts.index_add_(0, i, (grad > 1.0e-10).float())
                mom = torch.index_select(m, 0, idx) * 0.9 + g * 0.1
                var = torch.index_select(u, 0, idx) * 0.99 + g.square() * 0.01
                m.index_copy_(0, i, mom)
                u.index_copy_(0, i, var)
                new = b - lr_epoch * mom / (var.sqrt() + 1e-11)
                delta = torch.index_select(pitch, 0, idx)[:, None] * 0.61
                orig = torch.index_select(ref, 0, idx)
                new[:, :3] = orig + torch.clamp(new[:, :3] - orig, -delta, delta)
                new[:, 7:10].clamp_(-8.0, -2.0)
                new[:, 10].clamp_(-7.0, 8.0)
                new[:, 14:].clamp_(-0.48, 0.48)
                q.index_copy_(0, i, new)
                err = err + loss.detach()
        v = float(err / N)
        if not np.isfinite(v):
            raise ValueError("Non-finite objective")
        log.append([epoch + 1, round(v, 6), round(time.monotonic() - start, 2)])
        print("epoch", *log[-1], flush=True)
        if refine:
            split(energy, counts)
    if not torch.isfinite(q).all():
        raise ValueError("Non-finite model")
    np.savez("field.npz", xyz=q[:, :3].cpu().numpy(), params=q[:, 3:].half().cpu().numpy())
    Path("training.json").write_text(
        json.dumps(
            dict(
                epochs=log,
                count=len(q),
                ntrain=N,
                gsplat=gsplat.__version__,
                torch=torch.__version__,
                config=vars(args),
                device=torch.cuda.get_device_name(),
                peak_gb=torch.cuda.max_memory_allocated() / 1e9,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
