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
from tempfile import TemporaryDirectory

import numpy as np
from bowed_film import measure
from refine_bows import acoustic_score
from scipy.io import wavfile
from train_bow_contact import DESKS


def finger_targets(takes):
    """Estimate the contact centroid for each in-tune stopped pitch from actual recordings."""
    from violin_string import LENGTH

    centers = {p: [] for p in (62, 64, 65, 67)}
    with TemporaryDirectory() as folder:
        mic = Path(folder) / "record.wav"
        for take in takes:
            for desk in DESKS:
                rate, wave = wavfile.read(take / (desk + ".wav"))
                wavfile.write(mic, rate, np.column_stack((wave, wave)))
                for note in measure(take, desk, mic)["notes"]:
                    cents = note["pitch_error_cents"]
                    stop_mm = note["median_stop_mm"]
                    if cents is not None and abs(cents) < 80 and stop_mm is not None:
                        center = LENGTH - (LENGTH - 0.001 * stop_mm) * 2 ** (cents / 1200)
                        centers[note["midi"]].append(center)
    if any(not centers[p] for p in (64, 65, 67)):
        raise ValueError("The bow training takes need a sounded example of every stopped pitch.")
    return np.array([0.0, *(np.median(centers[p]) for p in (64, 65, 67))])


def phase_grasp(actor, settings, args):
    from wuji import motor_names

    blend, gain = settings
    joints = {n.rsplit("/", 1)[-1]: i for i, n in enumerate(actor["names"])}
    fingers = [joints[name] for name in motor_names("right")]
    actor["grip"][fingers] += blend * (args.learned_grip - actor["grip"][fingers])
    actor.pop("attack_offset_s", None)
    if gain:
        actor.update(finger_gain=gain, finger_targets=args.centers)


def audition(desk, index, settings, args):
    candidate = args.work / f"trial-{index}"
    candidate.mkdir(exist_ok=True, parents=True)
    with np.load(args.initial / (desk + "-bow.npz")) as data:
        actor = dict(data)
    if args.phrase_grip and settings is not None:
        phase_grasp(actor, settings, args)
    elif settings is not None:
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
    if args.phrase_grip:
        args.learned_grip = np.array(json.loads(args.phrase_grip.read_text())["finger_rad"])
        choices = [None, (0.0, 0), (0.13, 0), (0.35, 0), (-0.13, 0)]
        if args.finger_takes:
            args.centers = finger_targets(args.finger_takes)
            choices.extend([(0.13, 0.05), (0.13, 0.13), (0.35, 0.06)])
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {
            (desk, index): pool.submit(audition, desk, index, setting, args)
            for index, setting in enumerate(choices)
            for desk in args.desks
        }
    history = {}
    for desk in args.desks:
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
    parser.add_argument("--phrase-grip", type=Path, help="Search stroke grip targets against this trained hand pose.")
    parser.add_argument(
        "--finger-takes", type=Path, nargs="+", help="Calibrate stopped lengths for fingerboard feedback."
    )
    parser.add_argument("--desks", choices=DESKS, default=DESKS, nargs="+")
    parser.add_argument("--workers", type=int, default=2)
    train(parser.parse_args())
