# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Capture the physics run and mux its microphone recording on the same clock."""

import subprocess
from pathlib import Path

import numpy as np
from instruments import PIANO_Y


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

    def frame(self, sim, t, beat, drum_y):
        """Cut between the stage and the actual key and tom actions."""
        phase = (t - 0.8) / beat
        if 9 <= phase < 17 or 40 <= phase < 48:
            sim.set_camera_view(eye=(0.86, PIANO_Y - 0.82, 1.34), target=(0.44, PIANO_Y - 0.27, 0.925))
        elif 21 <= phase < 28 or 52 <= phase < 57:
            sim.set_camera_view(eye=(1.15, drum_y - 0.54, 1.40), target=(0.20, drum_y, 0.92))
        else:
            middle = 0.5 * (PIANO_Y + drum_y)
            sim.set_camera_view(
                eye=(1.48 + 0.43 * (PIANO_Y - drum_y), middle - 0.59, 1.37), target=(0.00, middle, 0.91)
            )
        image = sim.visualizers[0].render_rgb_array()
        self.writer.send(np.ascontiguousarray(image[:, :, :3]))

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
