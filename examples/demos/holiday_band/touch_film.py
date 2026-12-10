# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Add Newton tactile readings and the measured stereo level to the concert film."""

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from newton.sensors import SensorTactile
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


class ContactPanel:
    def __init__(self, names, forces, depths, status, shape):
        self.names = names
        self.forces = forces
        # Isaac Lab PR 9502's default valid-map convention retains geometric misses.
        flag = SensorTactile.Status
        self.valid = (status & int(flag.NO_REFERENCE | flag.UNRESOLVED | flag.DEPTH_LIMIT)) == 0
        self.limited = np.any(status & int(flag.DEPTH_LIMIT) != 0, axis=-1)
        self.depths = np.where(self.valid, depths, 0)
        self.shape = shape
        self.scale = max(float(np.max(self.depths)), 1e-9)

    def draw(self, canvas, pen, x, y, scale, window, heading, number):
        valid = np.ones(self.shape, dtype=bool)
        limited = False
        if window.stop <= window.start:
            channel = 0
            force = 0.0
            grid = np.zeros(self.shape)
        else:
            sample, channel = np.unravel_index(np.argmax(self.forces[window]), self.forces[window].shape)
            row = window.start + sample
            force = self.forces[row, channel]
            valid = self.valid[row, channel].reshape(self.shape)
            limited = self.limited[row, channel]
            grid = self.depths[row, channel].reshape(self.shape) / self.scale
        # Fixed depth scale per instrument family across the whole recording.
        density = np.sqrt(np.clip(grid, 0, 1))[:, :, None]
        colors = np.array([30, 41, 46]) + density * np.array([208, 146, 52])
        colors[~valid] = (102, 97, 110)
        pixels = Image.fromarray(colors.astype(np.uint8))
        h = round(44 * scale)
        w = round(h * self.shape[1] / self.shape[0])
        canvas.paste(pixels.resize((w, h), Image.Resampling.NEAREST), (x, y))
        pen.text((x + w + round(9 * scale), y), self.names[channel], font=heading, fill=(208, 214, 213))
        pen.text(
            (x + w + round(9 * scale), y + round(18 * scale)),
            f"{'≥' if limited else ''}{force:.2f} N",
            font=number,
            fill=(253, 234, 190),
        )

        pen.text((x, y + round(48 * scale)), f"Map  0–{self.scale * 1e6:.0f} µm", font=heading, fill=(171, 186, 189))


def make_film(take):
    clean = take / "jingle-bells-studio.mp4"
    decoder = imageio_ffmpeg.read_frames(str(clean), pix_fmt="rgb24")
    meta = next(decoder)
    width, height = meta["size"]
    fps = meta["fps"]
    scale = width / 1280
    strip = 2 * round(94 * scale / 2)
    with np.load(take / "telemetry.npz") as data:
        dt = float(data["dt"])
        panels = [
            ContactPanel(
                ["Piano index"],
                data["index_feedback_force_N"][:, None],
                data["deformation_m"][:, None],
                data["taxel_status"][:, None],
                (3, 3),
            ),
            ContactPanel(
                ["Left mallet", "Right mallet", "Kick beater"],
                np.column_stack((data["mallet_feedback_N"], data["beater_feedback_N"])),
                np.concatenate((data["mallet_deformation_m"], data["beater_deformation_m"][:, None]), axis=1),
                np.concatenate((data["mallet_taxel_status"], data["beater_taxel_status"][:, None]), axis=1),
                (5, 5),
            ),
            ContactPanel(
                ["Violin I index", "Violin II index", "Viola index", "Cello index"],
                data["pick_feedback_N"],
                data["pick_deformation_m"],
                data["pick_taxel_status"],
                (6, 12),
            ),
        ]
        pedals = data["pedal_down"]
        latched = data["sostenuto_latched"]
    rate, pcm = wavfile.read(take / "jingle-bells.wav", mmap=True)
    report = json.loads((take / "performance.json").read_text())
    trim = min(1.0, 0.94 / max(report["audio_peak"], 1e-9))
    heading, number = font(max(10, round(15 * scale))), font(max(12, round(20 * scale)))
    with tempfile.TemporaryDirectory(dir=take) as tmp:
        output = Path(tmp) / "touch.mp4"
        cmd = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height + strip}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-i",
            str(clean),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(output),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            try:
                for frame, raw in enumerate(decoder):
                    t = frame / fps
                    right = min(len(pedals), math.floor(t / dt) + 1)
                    window = slice(max(0, math.ceil((t - 0.18) / dt)), right)
                    canvas = Image.new("RGB", (width, height + strip), (17, 24, 28))
                    canvas.paste(Image.frombytes("RGB", (width, height), raw))
                    pen = ImageDraw.Draw(canvas)
                    for panel, fraction in zip(panels, (0.016, 0.208, 0.405), strict=True):
                        panel.draw(
                            canvas,
                            pen,
                            round(width * fraction),
                            height + round(17 * scale),
                            scale,
                            window,
                            heading,
                            number,
                        )
                    sample = min(len(pcm), round(t * rate) + 1)
                    signal = pcm[max(0, sample - round(0.10 * rate)) : sample].astype(float) * trim
                    rms = np.sqrt(np.mean(signal**2)) if signal.size else 0
                    level = 20 * math.log10(max(rms, 1e-8))
                    pen.text(
                        (0.648 * width, height + 15 * scale), "Stereo · 100 ms RMS", font=heading, fill=(208, 214, 213)
                    )
                    pen.text(
                        (0.648 * width, height + 34 * scale),
                        f"{level:.1f} dBFS" if level > -100 else "— dBFS",
                        font=number,
                        fill="white",
                    )
                    pedal_row = max(0, right - 1)
                    label = "Sustain" if pedals[pedal_row, 1] else "Sostenuto" if pedals[pedal_row, 0] else "Pedals up"
                    captured = np.flatnonzero(latched[pedal_row]) + 21
                    if pedals[pedal_row, 0] and len(captured):
                        notes = ("C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B")
                        label += " " + " ".join(notes[m % 12] + str(m // 12 - 1) for m in captured)
                    bar = min(16, max(1, 1 + int((t - 0.8) * report["tempo_bpm"] / 240)))
                    pen.text(
                        (0.845 * width, height + 15 * scale), f"Bar {bar} / 16", font=heading, fill=(208, 214, 213)
                    )
                    pen.text((0.845 * width, height + 34 * scale), label, font=number, fill=(253, 234, 190))
                    enc.stdin.write(canvas.tobytes())
            finally:
                decoder.close()
                enc.stdin.close()
            if enc.wait():
                raise RuntimeError("FFmpeg could not write the tactile film.")
        output.replace(take / "jingle-bells-touch.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    make_film(parser.parse_args().take)
