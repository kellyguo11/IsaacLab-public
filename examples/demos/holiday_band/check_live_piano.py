# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise the live force interface and measure the resulting contacts and stereo signal without a browser."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from live_action import DT, FIRST, RATE, Grand, N, config
from scipy.io import wavfile

from isaaclab.app import launch_simulation


def rms(pcm):
    return float(np.sqrt(np.mean(pcm.astype(float) ** 2)))


def pitch(pcm):
    """Measure the strongest frequency in the audio, independently of the simulation's modal states."""
    mono = pcm.mean(axis=1)
    spectrum = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), n=RATE * 4))
    return float(np.argmax(spectrum) / 4)


def exercise(grand, output):
    idle = np.zeros(N + 2, dtype=np.float32)
    for _ in range(100):
        grand.step(idle)
    report = {}
    clips = []
    seconds = 0.0
    start = time.monotonic()

    def play(name, duration, *presses):
        nonlocal seconds
        blocks, loads, depth = [], [], []
        for frame in range(round(duration / DT)):
            force = idle.copy()
            for midi, level, begin, end in presses:
                if begin <= frame * DT < end:
                    force[midi - FIRST] = level
            blocks.append(grand.step(force))
            loads.append(grand.history.numpy().max(axis=0))
            sensor = grand.arm.sensor if grand.arm else grand.sensor
            depth.append(np.where(sensor.status.numpy() == 1, sensor.deformation.numpy(), 0).max())
        pcm = np.vstack(blocks)
        maximum = np.max(loads, axis=0)
        hits = np.flatnonzero(maximum[N + 2 : 2 * N + 2] > 0.01) + FIRST
        entry = {
            "strikes": hits.tolist(),
            "touch_n": float(maximum[:N].max()),
            "hammer_n": float(maximum[N + 2 : 2 * N + 2].max()),
            "pedal_n": maximum[N : N + 2].tolist(),
            "peak_skin_um": float(max(depth) * 1e6),
            "peak_pcm": float(np.abs(pcm).max()),
            "rms": rms(pcm),
        }
        if not np.all(np.isfinite(pcm)):
            raise RuntimeError(f"Invalid microphone signal in {name}")
        report[name] = entry
        seconds += duration
        clips.append(pcm)
        return pcm, entry

    failures = []
    # Addresses above the 88 keys are the two independent actuator channels.
    sostenuto, sustain = FIRST + N, FIRST + N + 1
    if grand.arm:
        for midi in range(60, 73):
            _, entry = play(grand.voices[midi - FIRST].name, 0.55, (midi, 5.5, 0, 0.365))
            if entry["strikes"] != [midi] or entry["touch_n"] > 30 or not entry["peak_skin_um"]:
                failures.append(f"Agile strike {midi}")
    else:
        _, quiet = play("pedals_only", 0.40, (sostenuto, 10, 0, 0.25), (sustain, 10, 0, 0.25))
        _, silent = play("subthreshold", 0.45, (60, 0.8, 0, 0.25))
        if quiet["peak_pcm"] or silent["peak_pcm"] or not silent["touch_n"] or min(quiet["pedal_n"]) <= 0:
            failures.append("Silence without hammer contact")
        for name, level in (("soft", 2.0), ("firm", 6.0)):
            pcm, entry = play(name, 1.0, (60, level, 0.05, 0.68))
            entry["dominant_hz"] = pitch(pcm[round(0.11 * RATE) : round(0.58 * RATE)])
            if entry["strikes"] != [60] or not entry["peak_skin_um"] or abs(entry["dominant_hz"] - 261.626) > 2:
                failures.append(f"{name} middle C")
        if (
            report["firm"]["rms"] < 1.8 * report["soft"]["rms"]
            or report["firm"]["hammer_n"] <= report["soft"]["hammer_n"]
        ):
            failures.append("Force response")
        for name, pedals in (("dry", ()), ("sustained", ((sustain, 10, 0, 1.0),))):
            pcm, entry = play(name, 1.35, (60, 4, 0.1, 0.38), *pedals)
            entry["tail_rms"] = rms(pcm[round(0.65 * RATE) : round(0.95 * RATE)])
        if report["sustained"]["tail_rms"] < 10 * report["dry"]["tail_rms"]:
            failures.append("Sustain release")
        # Catch C4, then play and release a higher note under the same sostenuto hold.
        pcm, entry = play("sostenuto", 1.65, (60, 4, 0.04, 0.31), (sostenuto, 10, 0.19, 1.25), (69, 4, 0.44, 0.64))
        tail = pcm[round(0.91 * RATE) : round(1.2 * RATE)].mean(axis=1)
        spectrum = np.abs(np.fft.rfft(tail * np.hanning(len(tail)), n=RATE))
        entry["caught_to_later_db"] = float(20 * np.log10(max(spectrum[262], 1e-12) / max(spectrum[440], 1e-12)))
        if entry["strikes"] != [60, 69] or entry["caught_to_later_db"] < 30 or rms(tail) < 1.0e-4:
            failures.append("Selective sostenuto")
        _, chord = play("chord", 1.2, *[(midi, 3.5, 0.05, 0.75) for midi in (60, 64, 67)])
        if chord["strikes"] != [60, 64, 67]:
            failures.append("Independent polyphony")
    report["compute_ratio"] = seconds / (time.monotonic() - start)
    audio = np.vstack(clips)
    wavfile.write(output / "comparison.wav", RATE, np.rint(32767 * audio).astype("<i2"))
    report["failures"] = failures
    (output / "measurements.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
    if failures:
        raise RuntimeError(", ".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--agile-mjcf", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = config(args.device)
    with launch_simulation(cfg, dict(viz="none")):
        grand = Grand(cfg, args.agile_mjcf)
        try:
            exercise(grand, args.output)
        finally:
            grand.sim.clear_instance()


if __name__ == "__main__":
    main()
