# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Render a Newton stage capture as camera proofs or a synchronized concert film."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import imageio_ffmpeg
from scipy.io import wavfile

FLOOR_TEXTURES = "Textures/jpg/2k/wood_floor_worn/"
ASSETS = {
    "Textures/jpg/2k/wood_table_001/" + "wood_table_001_diff_2k.jpg": (
        "63ae5cd186197b40f18bc020fe2b652bb08df4d9fc6240c6cbf8a7e3bc32c096"
    ),
    "HDRIs/hdr/2k/studio_small_09_2k.hdr": "36724313c0fc66dab126ff90f081b85a0b1ef47be65eda1417bd20b033f0573f",
    FLOOR_TEXTURES + "wood_floor_worn_diff_2k.jpg": "aff7c4037c3d4d900d2702d9f676ea86338099e98f69fc91b3e3c5de9f488cbf",
    FLOOR_TEXTURES
    + "wood_floor_worn_nor_gl_2k.jpg": "f9b32fe92b13b4a1de3041408f5cc2fd8d9f6caae1a2dbfea780e141982760e0",
}


def prepare_lighting(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for remote, digest in ASSETS.items():
        target = directory / Path(remote).name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
            continue
        with tempfile.TemporaryDirectory(dir=directory) as scratch:
            source = Path(scratch) / target.name
            urllib.request.urlretrieve("https://dl.polyhaven.org/file/ph-assets/" + remote, source)
            if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {target.name}")
            source.replace(target)


def encode_movie(take, prefix, fps, audio_peak):
    """Mux the matching floating-point stereo take with its numbered camera frames."""
    movie = Path(prefix).parent / "concert.mp4"
    # A single linear recorder trim keeps the encoded track within full scale.
    trim = min(1.0, 0.94 / max(audio_peak, 1e-9))
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-start_number",
            "1",
            "-i",
            prefix + "%04d.jpg",
            "-i",
            str(take / "jingle-bells.wav"),
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-af",
            f"volume={trim:.9f}",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-movflags",
            "+faststart",
            str(movie),
        ],
        check=True,
    )
    movie.replace(take / "jingle-bells-studio.mp4")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("take", type=Path)
    p.add_argument("--blender", default=os.environ.get("BLENDER", "blender"), help="Blender 4.5 LTS executable")
    p.add_argument("--assets", type=Path, default=Path.home() / ".cache/holiday-concert-render")
    p.add_argument("--proof", nargs="+", type=float, metavar="SECOND", help="Render individual shots to proofs/")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--samples", type=int, default=16, help="Maximum Cycles path samples per pixel")
    args = p.parse_args()
    if min(args.fps, args.samples) < 1 or args.width < 2 or (not args.proof and args.width % 2):
        p.error("Use positive rates and an even width for video encoding.")
    if args.proof and any(not math.isfinite(t) or t < 0 for t in args.proof):
        p.error("Camera times must be finite and nonnegative.")
    take = args.take.resolve()
    frames = 1
    if not args.proof:
        rate, stereo = wavfile.read(take / "jingle-bells.wav", mmap=True)
        frames = math.ceil(len(stereo) * args.fps / rate)
    blender = shutil.which(args.blender)
    if not blender:
        p.error("Set --blender to the Blender 4.5 LTS executable.")
    prepare_lighting(args.assets)
    script = Path(__file__).with_name("studio.py").resolve()
    base = [
        blender,
        "--background",
        "--factory-startup",
        "-noaudio",
        "-t",
        "12",
        "--python-exit-code",
        "8",
        "--python",
        str(script),
        "--",
        str(take),
        "--assets",
        str(args.assets.resolve()),
        "--width",
        str(args.width),
        "--fps",
        str(args.fps),
        "--samples",
        str(args.samples),
        "--frames",
        str(frames),
    ]
    if args.proof:
        subprocess.run([*base, "--output", str(take / "proofs"), "--proof", *map(str, args.proof)], check=True)
        return
    with tempfile.TemporaryDirectory(prefix="concert-", dir=take) as scratch:
        prefix = str(Path(scratch) / "frame-")
        subprocess.run([*base, "--output", prefix], check=True)
        report = json.loads((take / "performance.json").read_text())
        encode_movie(take, prefix, args.fps, report["audio_peak"])


if __name__ == "__main__":
    main()
