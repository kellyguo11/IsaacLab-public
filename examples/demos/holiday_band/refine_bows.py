# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fit motor corrections from Newton training trials and select them on an independent exercise."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from bowed_film import measure
from scipy.io import wavfile
from train_bow_contact import DESKS, PITCHES


def acoustic_score(audit):
    rewards = []
    for note in audit["notes"]:
        cents, onset = note["pitch_error_cents"], note["half_level_error_ms"]
        rewards.append(0 if cents is None or onset is None else np.exp(-abs(cents) / 50 - abs(onset) / 100))
    return float(np.mean(rewards) * audit["hand_contact"] - min(1.0, audit["peak_shift_mm"] / 250))


def propose(initial, trials, desk):
    """Estimate the zero of the measured pitch error in the stopped string's workspace."""
    with np.load(initial / (desk + "-bow.npz")) as data:
        actor = dict(data)
    selection = json.loads((initial / "bow-training.json").read_text())[desk]["selected"]
    audits = {}
    for trial in sorted(trials.glob("trial-*")):
        if not (trial / (desk + "-mic.wav")).is_file():
            continue
        audit = measure(trial, desk, trial / (desk + "-mic.wav"))
        if audit["hand_contact"] > 0.95 and audit["peak_shift_mm"] < 25:
            with np.load(trial / (desk + "-bow.npz")) as data:
                audits[int(trial.name.split("-")[-1])] = (audit["notes"], data["calibration"][:, 0])
    offsets = np.zeros(5)
    for i, pitch in enumerate(PITCHES):
        if selection[i] not in audits:
            continue
        notes = audits[selection[i]][0]
        delays = [
            n["half_level_error_ms"] for n in notes[1:] if n["midi"] == pitch and n["half_level_error_ms"] is not None
        ]
        if delays:
            offsets[i] = np.clip(-0.0007 * (np.median(delays) + 6), -0.085, 0.085)
        if pitch == notes[0]["midi"] and notes[0]["half_level_error_ms"] is not None:
            offsets[4] = np.clip(-0.0005 * (notes[0]["half_level_error_ms"] + 6), -0.06, 0.06)
        readings = []
        for observations, positions in audits.values():
            cents = [
                n["pitch_error_cents"]
                for n in observations
                if n["midi"] == pitch and n["pitch_error_cents"] is not None and abs(n["pitch_error_cents"]) < 150
            ]
            if cents:
                readings.append((positions[i], np.median(cents)))
        if i and len(readings) >= 3:
            x, y = np.asarray(readings).T
            if np.ptp(x) > 0.001:
                slope, intercept = np.polyfit(x, y, 1)
                if slope > 1000:
                    current = actor["calibration"][i, 0]
                    actor["calibration"][i, 0] += np.clip(-intercept / slope - current, -0.006, 0.006)
    actor["attack_offset_s"] = offsets
    return actor


def validation(work, desk, midi):
    with (work / (desk + ".log")).open("w") as log:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("concert_bows.py")),
                desk,
                "--midi",
                str(midi),
                "--policies",
                str(work),
                "--output",
                str(work),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    rate, dry = wavfile.read(work / (desk + ".wav"))
    recording = work / (desk + "-mic.wav")
    wavfile.write(recording, rate, np.column_stack((dry, dry)))
    return acoustic_score(measure(work, desk, recording))


def train(args):
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    with ThreadPoolExecutor(4) as pool:
        for desk in DESKS:
            candidate = propose(args.initial, args.trials, desk)
            for name in ("base", "proposed"):
                work = args.work / name
                work.mkdir(parents=True, exist_ok=True)
                if name == "base":
                    (work / (desk + "-bow.npz")).write_bytes((args.initial / (desk + "-bow.npz")).read_bytes())
                else:
                    np.savez_compressed(work / (desk + "-bow.npz"), **candidate)
                results[desk, name] = pool.submit(validation, work, desk, args.validation)
    report = {}
    for desk in DESKS:
        values = {name: results[desk, name].result() for name in ("base", "proposed")}
        chosen = max(values, key=values.get)
        report[desk] = dict(validation_reward=values, selected=chosen)
        filename = desk + "-bow.npz"
        (args.output / filename).write_bytes((args.work / chosen / filename).read_bytes())
    (args.output / "motor-refinement.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("initial", "trials", "validation", "work", "output"):
        parser.add_argument(option, type=Path)
    train(parser.parse_args())
