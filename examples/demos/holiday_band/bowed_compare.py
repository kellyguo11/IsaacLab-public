# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compare the first violin duet with its written entrances in two assembled takes."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile

RATE, FPS = 48000, 24
START, END = 0.5, 5.0
WIDTH, HEIGHT = 1000, 420
DESKS = ("violin_1", "violin_2")


def excerpt(stage):
    tracks = []
    for desk in DESKS:
        rate, x = wavfile.read(stage / f"{desk}-stereo.wav")
        if rate != RATE or x.ndim != 2 or x.shape[1] != 2 or len(x) < END * RATE:
            raise ValueError(f"Expected a full-length stereo microphone recording at 48 kHz for {desk}.")
        tracks.append(x[round(START * RATE) : round(END * RATE)].astype(float))
    rms = np.sqrt(np.mean(np.sum(tracks, axis=0) ** 2))
    if rms == 0:
        raise ValueError(f"The duet is silent in {stage}.")
    return np.asarray(tracks) / rms


def compare(previous, revised, output):
    takes = [excerpt(previous), excerpt(revised)]
    mixes = [stems.sum(axis=0) for stems in takes]
    pause = 0.75
    audio = np.concatenate([mixes[0], np.zeros((round(RATE * pause), 2)), mixes[1]])
    left, right = 137, WIDTH - 36

    def position(t):
        return round(left + (t - START) / (END - START) * (right - left))

    headings = ("Previous recital", "Revised recital")
    font = ImageFont.load_default(size=19)
    cards = []
    for label, tracks, stage in zip(headings, takes, (previous, revised), strict=True):
        score = json.loads((stage / "performance.json").read_text())["bowed_parts"]
        card = Image.new("RGB", (WIDTH, HEIGHT), "#192025")
        pen = ImageDraw.Draw(card)
        pen.text((30, 20), label, font=ImageFont.load_default(size=32), fill="white")
        pen.text((30, 68), "Written notes and recorded sound at the audience microphones", font=font, fill="#d5d9d8")
        for i, (desk, color) in enumerate(zip(DESKS, ("#f2bc81", "#92cfdb"), strict=True)):
            y = 130 + 115 * i
            pen.text((27, y), ("Violin I", "Violin II")[i], font=font, fill="white")
            pen.line((left, y + 52, right, y + 52), fill="#516166")
            for n in score[desk]["notes"]:
                if START <= n["start_s"] < END:
                    x1 = position(n["start_s"])
                    # Older stage reports contain only the attack time.
                    x2 = position(min(n["end_s"], END)) if "end_s" in n else x1 + 2
                    pen.rectangle((x1, y, x2, y + 24), fill=color)
                    name = ("C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "B♭", "B")[n["midi"] % 12]
                    pen.text(
                        (x1 + 3, y + 1),
                        f"{name}{n['midi'] // 12 - 1}",
                        font=font,
                        fill="#182126" if "end_s" in n else color,
                    )
            # Linear RMS over the same time bins as the horizontal score axis.
            for j, block in enumerate(np.array_split(tracks[i], right - left)):
                height = min(27, round(9 * np.sqrt(np.mean(block * block))))
                pen.line((left + j, y + 52 - height, left + j, y + 52 + height), fill=color)
        for sec in range(1, 6):
            pen.text((position(sec) - 10, 340), f"{sec}s", font=font, fill="#d5d9d8")
        pen.text((30, 382), "Stereo duet  /  Same passage and matched overall level", font=font, fill="#d5d9d8")
        cards.append(card)

    with tempfile.TemporaryDirectory() as scratch:
        wav = Path(scratch) / "comparison.wav"
        wavfile.write(wav, RATE, (audio * (0.85 / np.abs(audio).max())).astype(np.float32))
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-i",
            str(wav),
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-movflags",
            "+faststart",
            str(output),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for frame in range(round(len(audio) / RATE * FPS)):
                elapsed = frame / FPS
                second = elapsed >= END - START + pause
                t = START + elapsed - (END - START + pause if second else 0)
                image = cards[int(second)].copy()
                if t < END:
                    x = position(t)
                    ImageDraw.Draw(image).line((x, 115, x, 326), fill="white", width=2)
                encoder.stdin.write(image.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Failed to encode the comparison.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("revised", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.previous, args.revised, args.output)
