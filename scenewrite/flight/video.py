"""Encode retained views at their actual sampling rate without synthesizing frames."""

import argparse
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("views", type=Path)
    parser.add_argument("--hz", type=int, default=1)
    args = parser.parse_args()
    meta = json.loads((args.views / "views.json").read_text())
    ids = meta["indices"]
    if (
        not ids
        or any(type(i) is not int or i < 0 for i in ids)
        or args.hz <= 0
        or meta["extension"] not in ("jpg", "png")
    ):
        raise ValueError("Check frame IDs, image format and sample rate")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "image2pipe",
        "-framerate",
        str(args.hz),
        "-vcodec",
        "png" if meta["extension"] == "png" else "mjpeg",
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
        "15",
        "-movflags",
        "+faststart",
        "flight.mp4",
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for i in ids:
            encoder.stdin.write(
                (args.views / "frames" / f"{i:05d}.{meta['extension']}").read_bytes()
            )
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
