# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Capture the physics run and mux its microphone recording on the same clock."""

import subprocess
from pathlib import Path

import numpy as np
from instruments import PIANO_Y
from lutherie import quartet_stations
from PIL import Image, ImageDraw, ImageFont


class ConcertFilm:
    def __init__(self, directory, scratch):
        from imageio_ffmpeg import get_ffmpeg_exe, write_frames

        self.directory = Path(directory)
        self.silent = Path(scratch) / "camera.mp4"
        self.ffmpeg = get_ffmpeg_exe()
        self.writer = write_frames(
            str(self.silent),
            (1280, 720),
            fps=30,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            output_params=["-threads", "4"],
        )
        self.writer.send(None)

    def frame(self, sim, t, beat, drum_y, measured):
        """Show a recent measured peak so sub-frame contacts remain visible."""
        phase = (t - 0.8) / beat
        stations = quartet_stations(PIANO_Y, drum_y)
        shot = int(max(0, phase) // 4) % 8
        if phase < 0 or phase >= 63 or shot == 0:
            sim.set_camera_view(eye=(4.85, -1.02, 2.15), target=(0.24, -0.30, 1.04))
            label = "Chamber ensemble"
        elif shot in (1, 5):
            sim.set_camera_view(eye=(0.75, PIANO_Y - 1.02, 1.52), target=(0.55, PIANO_Y - 0.27, 0.98))
            label = "Grand piano"
        elif shot in (2, 6):
            sim.set_camera_view(eye=(1.38, drum_y - 0.64, 1.55), target=(0.23, drum_y, 0.80))
            label = "Drum kit"
        else:
            pair = stations[:2] if shot == 3 else stations[2:]
            center = sum(pair) / 2 - 0.15
            eye = (1.54, center - 0.40, 1.40) if shot == 3 else (-0.32, center - 1.15, 1.58)
            sim.set_camera_view(eye=eye, target=(0.20, center, 0.99))
            label = "Violins I & II" if shot == 3 else "Viola & cello"
        pixels = sim.visualizers[0].render_rgb_array()
        image = Image.fromarray(np.ascontiguousarray(pixels[:, :, :3]))
        pen = ImageDraw.Draw(image, "RGBA")
        if not hasattr(self, "fonts"):
            try:
                self.fonts = [ImageFont.truetype("DejaVuSans.ttf", size) for size in (17, 22)]
            except OSError:
                self.fonts = [ImageFont.load_default(size=s) for s in (17, 22)]
        small, big = self.fonts
        pen.rectangle((0, 646, 1280, 720), fill=(9, 27, 30, 231))
        pen.text((26, 656), label, font=big, fill="white")
        bar = max(1, min(16, int(phase // 4) + 1))
        mark = ("p", "p", "mp", "mf", "f", "f", "ff", "f", "p", "p", "mp", "mf", "mf", "f", "ff", "ff")[bar - 1]
        pen.text((26, 687), f"Bar {bar} / 16     {mark}", font=small, fill=(223, 194, 128))
        for i, (name, value) in enumerate(
            zip(("Piano finger", "Left mallet", "Right mallet", "Kick beater"), measured, strict=True)
        ):
            x = 274 + i * 249
            pen.text((x, 657), f"{name}   {value:.1f} N est.", font=small, fill="white")
            pen.rectangle((x, 690, x + 216, 697), fill=(64, 83, 82))
            pen.rectangle((x, 690, x + 216 * min(1, value / (25, 65, 65, 180)[i]), 697), fill=(249, 191, 95))
        self.writer.send(np.asarray(image))

    def close(self):
        self.writer.close()

    def finish(self):
        # Hold the last image through the simulated acoustic decay.
        subprocess.run(
            [
                self.ffmpeg,
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(self.silent),
                "-i",
                str(self.directory / "jingle-bells.wav"),
                "-vf",
                "tpad=stop_mode=clone:stop_duration=2.1",
                "-c:v",
                "libx264",
                "-crf",
                "19",
                "-threads",
                "4",
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(self.directory / "jingle-bells.mp4"),
            ],
            check=True,
        )
