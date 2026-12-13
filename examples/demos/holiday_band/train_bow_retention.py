# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Select finger force feedback and wrist motion limits on complete Newton bow performances."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from bowed_film import measure
from refine_bows import acoustic_score
from scipy.io import wavfile
from train_bow_contact import DESKS


def audition(desk, index, settings, args):
    candidate = args.work / f"trial-{index}"
    candidate.mkdir(exist_ok=True, parents=True)
    with np.load(args.initial / (desk + "-bow.npz")) as data:
        actor = dict(data)
    if settings is not None:
        with np.load(args.demonstration / (desk + "-actions.npz")) as demo:
            right = np.array(
                [
                    n.rsplit("/", 1)[-1].startswith(("right_wrist", "right_elbow", "right_shoulder"))
                    for n in demo["joints"]
                ]
            )
            wrist = demo["actions"][:, : len(right)][:, right]
            speed = np.quantile(abs(np.diff(wrist, axis=0)).max(axis=1), 0.9995)
            acceleration = np.quantile(abs(np.diff(wrist, n=2, axis=0)).max(axis=1), 0.9995)
            force = np.median(demo["sensors"][:, -1])
        base, gain, scale = settings
        actor["grip_servo"] = np.array([speed * scale, acceleration * scale, base, gain, max(1.0, force)])
    np.savez_compressed(candidate / (desk + "-bow.npz"), **actor)
    with (candidate / (desk + ".log")).open("w") as log:
        run = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("concert_bows.py")),
                desk,
                "--midi",
                str(args.score),
                "--policies",
                str(candidate),
                "--output",
                str(candidate),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if run.returncode:
        if "Newton returned an invalid joint pose" in (candidate / (desk + ".log")).read_text():
            return dict(complete=False, retained=False, reward=-3.0)
        raise RuntimeError(f"Bow training failed. See {candidate / (desk + '.log')}")
    rate, dry = wavfile.read(candidate / (desk + ".wav"))
    microphone = candidate / (desk + "-mic.wav")
    wavfile.write(microphone, rate, np.column_stack((dry, dry)))
    audit = measure(candidate, desk, microphone)
    return dict(
        complete=True,
        retained=audit["hand_contact"] >= 0.995 and audit["peak_shift_mm"] < 25,
        contact_fraction=audit["hand_contact"],
        max_drift_mm=audit["peak_shift_mm"],
        reward=acoustic_score(audit),
    )


def train(args):
    args.output.mkdir(exist_ok=True, parents=True)
    # Each candidate uses only measured joint targets, hand loads and the score during playback.
    choices = [None, (0.0, 0.0, 1.0), (0.10, 0.30, 1.0), (0.25, 0.40, 0.85), (-0.08, 0.20, 1.1)]
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {
            (desk, index): pool.submit(audition, desk, index, setting, args)
            for index, setting in enumerate(choices)
            for desk in DESKS
        }
    history = {}
    for desk in DESKS:
        episodes = [futures[desk, i].result() for i in range(len(choices))]
        if not any(trial["complete"] for trial in episodes):
            raise RuntimeError(f"Every candidate failed to complete the score for {desk}")
        best = max(range(len(choices)), key=lambda i: (episodes[i]["retained"], episodes[i]["reward"]))
        name = desk + "-bow.npz"
        (args.output / name).write_bytes((args.work / f"trial-{best}" / name).read_bytes())
        history[desk] = dict(selected=best, episodes=episodes)
    (args.output / "retention-training.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("initial", "demonstration", "score", "work", "output"):
        parser.add_argument(option, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    train(parser.parse_args())
