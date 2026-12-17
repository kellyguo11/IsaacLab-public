# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Measure the audio in a solo film independently of its sound synthesis and MIDI reader."""

import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

RATE = 48000


def estimate_pitch(spectrum):
    """Find the strongest harmonic series across the entire practice range, without a target pitch."""
    pitches = np.arange(34, 83)
    frequencies = 440 * 2 ** ((pitches - 69) / 12)
    power = []
    for f in frequencies:
        total = 0.0
        for h in range(1, 12):
            index = int(2 * f * h)
            total += np.max(spectrum[index - 5 : index + 6]) ** 1.2 / h**0.48
        power.append(total)
    return int(pitches[np.argmax(power)])


def measure(video, take):
    """Decode AAC, find the final continuous clip and measure its first 248 ms after each excitation."""
    record = json.loads((take / "performance.json").read_text())
    data = subprocess.check_output(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-map",
            "0:a",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-f",
            "f32le",
            "-",
        ]
    )
    signal = np.frombuffer(data, np.float32)
    frames, _ = imageio_ffmpeg.count_frames_and_secs(str(video))
    # A three-second scorecard follows the last take. Its preceding duration is frame-rounded.
    with np.load(take / "trace.npz") as z:
        start = (frames - round(30 * len(z["force"]) / int(z["hz"]))) / 30 - 3
    notes = []
    for event in record["judgments"]:
        if "impulse" not in event:
            continue
        time = start + event["time"]
        sample = round(time * RATE)
        segment = signal[sample : sample + 11900]
        spectrum = np.abs(np.fft.rfft(segment * np.hanning(len(segment)), n=2 * RATE))
        row = dict(film_s=round(time, 4), contact=event["pitch"])
        if not spectrum.any():
            row["silent"] = True
        elif record["role"] == "drums":
            row["centroid_hz"] = round(np.average(np.arange(len(spectrum)) * 0.5, weights=spectrum**2))
        else:
            row["decoded_midi"] = estimate_pitch(spectrum)
        notes.append(row)
    return dict(role=record["role"], final_start_s=start, peak=float(np.max(np.abs(signal))), sounds=notes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("take", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.video, args.take), indent=2))
