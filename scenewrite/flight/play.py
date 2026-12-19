"""Render a frozen field on novel poses, with an optional mesh and training-view residual."""

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import gsplat
import numpy as np
import torch

if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scenewrite.flight.data import calibration


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra-views", action="append", default=[])
    parser.add_argument("field")
    parser.add_argument("poses")
    parser.add_argument("--hybrid", nargs=2, metavar=("MESH", "TRAIN"))
    parser.add_argument("--neighbors", type=int, default=24)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument(
        "--stride", type=int, default=24, help="retain uncompressed frames at this interval"
    )
    args = parser.parse_args()
    width, height = args.width, args.width * 9 // 16
    if width % 32 or min(width, args.stride, args.fps) <= 0:
        raise ValueError("Use width divisible by 32 and positive fps/stride")
    if not shutil.which("ffmpeg"):
        raise ValueError("Install ffmpeg with libx264")
    cv2.setNumThreads(1)
    torch.set_grad_enabled(False)
    start = time.perf_counter()

    def gpu(x):
        return torch.as_tensor(x, device="cuda", dtype=torch.float32)

    with np.load(args.field) as src:
        p = gpu(src["params"])
        params = [
            gpu(src["xyz"]),
            p[:, :4].contiguous(),
            p[:, 4:7].exp().contiguous(),
            p[:, 7].sigmoid().contiguous(),
            p[:, 8:].reshape(len(p), -1, 3).contiguous(),
        ]
        del p
    degree = int(np.sqrt(params[-1].shape[1])) - 1
    from scenewrite.flight.optics import load

    poses, focal = load(args.poses)
    V = gpu(np.linalg.inv(poses))
    K = gpu(calibration(focal, width, height))
    hybrid = None
    if args.extra_views and not args.hybrid:
        raise ValueError("Extra views require hybrid mode")
    if args.hybrid:
        from scenewrite.flight.project import Projector

        hybrid = Projector(*args.hybrid, width, height, args.neighbors, args.extra_views)

    def draw(i):
        rgb = gsplat.rasterization(
            *params,
            V[i : i + 1],
            K[i : i + 1],
            width,
            height,
            near_plane=0.035,
            far_plane=120.0,
            sh_degree=degree,
            packed=True,
            rasterize_mode="antialiased",
            eps2d=0.19,
        )[0]
        return (rgb[0] * 255).round_().clamp_(0, 255).byte().cpu().numpy()

    for j in range(3):
        base = draw(0)
        if hybrid:
            hybrid.render(poses[0], focal[0], base)
    setup = time.perf_counter() - start
    print("ready", len(params[0]), degree, setup)
    folder = Path("frames")
    folder.mkdir()
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(args.fps),
        "-i",
        "-",
        "-vf",
        "scale=out_color_matrix=bt709,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "6",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        "flight.mp4",
    ]
    times = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for i in range(len(V)):
            t = time.perf_counter()
            base = draw(i)
            t1 = time.perf_counter()
            output = hybrid.render(poses[i], focal[i], base) if hybrid else base
            t2 = time.perf_counter()
            times.append([(t1 - t) * 1000, (t2 - t) * 1000])
            if i % args.stride == 0:
                if not cv2.imwrite(
                    str(folder / f"{i:05d}.png"),
                    output[:, :, ::-1],
                    [cv2.IMWRITE_PNG_COMPRESSION, 2],
                ):
                    raise OSError("PNG write failed")
            encoder.stdin.write(output.tobytes())
            if i % 100 == 0:
                print("frame", i, times[-1])
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed")

    def stats(x):
        return dict(
            fps=float(1000 / np.mean(x)),
            median_ms=float(np.median(x)),
            p95_ms=float(np.percentile(x, 95)),
        )

    meta = dict(
        width=width, height=height, extension="png", indices=list(range(0, len(V), args.stride))
    )
    np.savez("poses.npz", c2w=poses[:: args.stride], focal=focal[:: args.stride])
    Path("views.json").write_text(json.dumps(meta, indent=2))
    report = dict(
        device=torch.cuda.get_device_name(),
        gsplat=gsplat.__version__,
        degree=degree,
        count=len(params[0]),
        setup_s=setup,
        frames=len(times),
        config=vars(args),
        base=stats(np.array(times)[:, 0]),
        total=stats(np.array(times)[:, 1]),
    )
    print(report)
    Path("timing.json").write_text(json.dumps(dict(**report, ms=times), indent=2))


if __name__ == "__main__":
    main()
