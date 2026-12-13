# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Improve a bow actor by policy search using acoustic and retention rewards in Newton."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from bowed_film import measure
from scipy.io import wavfile

DESKS = ("violin_1", "violin_2")
PITCHES = (62, 64, 65, 67)


def trial(args, desk, index, adjustment):
    work = args.work / f"trial-{index}"
    work.mkdir(parents=True, exist_ok=True)
    with np.load(args.initial / (desk + "-bow.npz")) as data:
        actor = dict(data)
    calibration = np.tile(adjustment, (4, 1))
    calibration[0, :2] = 0
    actor["calibration"] = calibration
    candidate = work / (desk + "-bow.npz")
    score_file = work / (desk + "-score.json")
    repeat = False
    if args.reuse and candidate.is_file() and score_file.is_file() and (work / (desk + ".wav")).is_file():
        from performance_score import read_score

        parts, _, _ = read_score(args.practice)
        observed = json.loads(score_file.read_text())
        with np.load(candidate) as data:
            repeat = (
                set(data) == set(actor)
                and all(np.array_equal(data[k], v) for k, v in actor.items())
                and observed.get("control_source") == "policy"
                and np.allclose(observed["notes"], [[n.start, n.end, n.pitch, n.velocity] for n in parts[desk]])
            )
    if not repeat:
        np.savez_compressed(candidate, **actor)
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("concert_bows.py")),
        desk,
        "--midi",
        str(args.practice),
        "--policies",
        str(work),
        "--output",
        str(work),
    ]
    if not repeat:
        with (work / (desk + ".log")).open("wb") as log:
            outcome = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if outcome.returncode:
            if "Newton returned an invalid joint pose" in (work / (desk + ".log")).read_text():
                return desk, index, calibration, {pitch: -2.0 for pitch in PITCHES}
            raise RuntimeError(f"Bow training trial failed. See {work / (desk + '.log')}")
    rate, audio = wavfile.read(work / (desk + ".wav"))
    wav = work / (desk + "-mic.wav")
    wavfile.write(wav, rate, np.column_stack((audio, audio)))
    audit = measure(work, desk, wav)
    rewards = {}
    for pitch in PITCHES:
        matches = [n for n in audit["notes"] if n["midi"] == pitch]
        if not matches:
            continue
        values = []
        for n in matches:
            cents = n["pitch_error_cents"]
            late = n["half_level_error_ms"]
            acoustic = 0 if cents is None or late is None else np.exp(-abs(cents) / 50 - abs(late) / 90)
            values.append(acoustic)
        rewards[pitch] = float(np.mean(values)) * audit["hand_contact"] - min(1.0, audit["peak_shift_mm"] / 250.0)
    return desk, index, calibration, rewards


def train(args):
    # The candidates change pressure and placement in the instrument frame. Each
    # episode runs the full robot, free tool and vibrating wire on the practice score.
    choices = [
        (0.0, 0.0, 0.0),
        (0.003, -0.0012, 0.08),
        (0.006, -0.0025, 0.16),
        (0.009, -0.0035, -0.08),
        (-0.002, -0.002, 0.22),
    ]
    jobs = [(desk, i, delta) for desk in DESKS for i, delta in enumerate(choices)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(trial, args, *job) for job in jobs]
        results = [f.result() for f in futures]
    args.output.mkdir(exist_ok=True, parents=True)
    report = {}
    for desk in DESKS:
        outcomes = [r for r in results if r[0] == desk]
        top = [
            max(outcomes, key=lambda r: r[3].get(p, -3))
            if any(p in r[3] and r[3][p] > -2 for r in outcomes)
            else outcomes[0]
            for p in PITCHES
        ]
        with np.load(args.initial / (desk + "-bow.npz")) as data:
            actor = dict(data)
        actor["calibration"] = np.stack([r[2][i] for i, r in enumerate(top)])
        np.savez_compressed(args.output / (desk + "-bow.npz"), **actor)
        report[desk] = dict(selected=[r[1] for r in top], episode_rewards=[r[3] for r in outcomes])
    (args.output / "bow-training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("initial", "practice", "work", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--reuse", action="store_true", help="Reuse a completed trial if score and candidate parameters match."
    )
    parser.add_argument("--workers", type=int, default=2)
    train(parser.parse_args())
