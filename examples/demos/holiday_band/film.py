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

    def frame(self, sim, t, beat, drum_y, panels, pedals, latched, closed, angles, witnesses):
        """Show a recent measured peak so sub-frame contacts remain visible."""
        phase = (t - 0.8) / beat
        stations = quartet_stations(PIANO_Y, drum_y)
        shot = int(max(0, phase) // 4) % 8
        if phase < 0 or phase >= 63 or shot == 0:
            sim.set_camera_view(eye=(5.60, -0.38, 2.72), target=(0.20, -0.22, 0.70))
            label = "Chamber ensemble"
        elif 8 <= phase < 10.2 or 59.6 <= phase < 61.0:
            sim.set_camera_view(eye=(0.74, PIANO_Y - 0.60, 0.25), target=(0.31, PIANO_Y, 0.17))
            label = "Piano pedals"
        elif shot in (1, 5):
            sim.set_camera_view(eye=(0.22, PIANO_Y + 0.045, 0.845), target=(0.385, PIANO_Y - 0.27, 0.718))
            label = "Grand piano"
        elif shot in (2, 6):
            sim.set_camera_view(eye=(1.57, drum_y - 0.53, 1.16), target=(0.19, drum_y, 0.58))
            label = "Drum kit"
        else:
            pair = stations[:2] if shot == 3 else stations[2:]
            center = sum(pair) / 2 - 0.15
            eye = (1.67, center - 0.51, 1.38) if shot == 3 else (2.05, center - 0.55, 1.16)
            sim.set_camera_view(eye=eye, target=(0.20, center, 1.08 if shot == 3 else 0.78))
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
        channels, surfaces = {
            "Chamber ensemble": ((0, 1, 2, 3), (0, 1, 2, 3, 5, 6)),
            "Grand piano": ((0, 8, 9), (0,)),
            "Piano pedals": ((8, 9), (4,)),
            "Drum kit": ((1, 2, 10, 3), (1, 2, 5, 6)),
            "Violins I & II": ((4, 5), (3,)),
            "Viola & cello": ((6, 7), (3,)),
        }[label]
        names = (
            "Piano index",
            "Left mallet",
            "Right mallet",
            "Kick beater",
            "Violin I index",
            "Violin II index",
            "Viola index",
            "Cello index",
            "Sostenuto toe",
            "Sustain toe",
            "Kick toe",
        )
        for j, channel in enumerate(channels):
            grid, value = panels[channel]
            x = 245 + j * 257
            pen.text((x, 654), names[channel], font=small, fill="white")
            pen.text((x, 683), f"{value:.2f} N est.", font=small, fill=(246, 203, 137))
            # Fixed depth scale for each skin. All taxels in a panel share a measured instant.
            limit = (0.006, 0.012, 0.012, 0.016, 0.003, 0.003, 0.003, 0.003, 0.004, 0.004, 0.004)[channel]
            size = 8 if grid.shape[1] > 5 else 10
            for row, col in np.ndindex(grid.shape):
                level = min(1, grid[row, col] / limit)
                color = tuple(int(v) for v in np.array((47, 67, 73)) + level**0.55 * np.array((206, 124, 34)))
                px, py = x + 125 + col * size, 655 + row * size
                pen.rectangle((px, py, px + size - 2, py + size - 2), fill=color)
        if label in ("Piano pedals", "Grand piano"):
            pen.rounded_rectangle((22, 20, 435, 146), radius=10, fill=(9, 27, 30, 226))
            for k, name in enumerate(("Sostenuto", "Sustain")):
                pen.text((36 + 190 * k, 30), name, font=small, fill="white")
                pen.text(
                    (36 + 190 * k, 54),
                    f"{'Down' if pedals[k] else 'Up'}   {np.rad2deg(angles[k]):.1f}°",
                    font=small,
                    fill=(244, 193, 115),
                )
            held = [
                f"{('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')[m % 12]}{m // 12 - 1}"
                for m in (np.flatnonzero(latched) + 21)
            ]
            pen.text(
                (36, 88),
                f"{len(closed) - closed.sum()} dampers lifted   ·   Captured {', '.join(held) or '—'}",
                font=small,
                fill="white",
            )
            for i, is_closed in enumerate(closed):
                x = 36 + i * 5.5
                color = (50, 70, 72) if is_closed else (242, 186, 89) if latched[i] else (85, 185, 162)
                pen.rectangle((x, 119, x + 4, 132), fill=color)
        name, depths, load = max((witnesses[k] for k in surfaces), key=lambda v: v[2])
        pen.rounded_rectangle((945, 20, 1258, 85), radius=10, fill=(9, 27, 30, 226))
        pen.text((958, 29), "Instrument surface   ·   250 ms peak", font=small, fill="white")
        caption = f"{name.replace('_', ' ')}    {depths.max() * 1e6:.1f} µm" if load > 0 else "No measured touch"
        pen.text((958, 56), caption, font=small, fill=(244, 193, 115))
        self.writer.send(np.asarray(image))

    def close(self):
        self.writer.close()

    def finish(self, audio_peak):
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
                "-af",
                f"volume={min(1.0, 0.94 / max(audio_peak, 1e-9)):.9f}",
                "-b:a",
                "256k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(self.directory / "jingle-bells.mp4"),
            ],
            check=True,
        )
