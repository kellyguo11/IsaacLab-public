# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train the soft hi-hat response by comparing physical strokes at randomized dynamics."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import mido
import numpy as np
from free_players import DESKS, FAMILY
from performance_score import read_score, strike_parts
from scipy.optimize import linear_sum_assignment


def exercise(path, seed):
    rng = np.random.default_rng(seed)
    cases = [(candidate, velocity) for velocity in (24, 35, 47, 81) for candidate in range(3)]
    rng.shuffle(cases)
    midi = mido.MidiFile(ticks_per_beat=480)
    track = midi.add_track("drums")
    gap = 0
    for _, velocity in cases:
        track.append(mido.Message("note_on", channel=9, note=42, velocity=velocity, time=gap))
        track.append(mido.Message("note_off", channel=9, note=42, velocity=0, time=90))
        gap = int(rng.choice([200, 270, 350]))
    midi.save(path)
    return cases


def depth_correction(strength, candidate):
    # The bounded action controls how far the compliant head travels on quieter strokes.
    return candidate * 0.0075 * np.clip((0.66 - strength) / 0.43, 0.0, 1.0)


def train(parent, output, seed, device):
    output.mkdir(parents=True, exist_ok=False)
    files = sorted(parent.glob("*.npz"))
    if not all((parent / (desk + ".npz")).is_file() for desk in DESKS):
        raise ValueError("The starting checkpoint must contain six players")
    for path in files:
        with np.load(path, allow_pickle=False) as model:
            if str(model.get("family")) != FAMILY or any(k.startswith("explore") for k in model):
                raise ValueError(f"Expected frozen demonstration-free weights at {path}")
        (output / path.name).write_bytes(path.read_bytes())
    midi = output / "random-dynamics.mid"
    cases = exercise(midi, seed)
    notes = strike_parts(read_score(midi)[0])[1]
    with np.load(parent / "drums.npz") as model:
        actor = dict(model)
    row = actor["voices_1"].tolist().index(notes[0].voice)
    knots = actor["velocity_knots_1"]
    values = actor["velocity_params_1"]
    actions = []
    for stage, velocity in cases:
        strength = velocity / 127
        action = np.array([np.interp(strength, knots, axis) for axis in values[row].T])
        action[1] -= depth_correction(strength, stage)
        actions.append(action)
    np.savez(output / "drums.npz", **actor, explore_1=actions)
    take = output / "newton"
    with (output / "newton.log").open("w") as log:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("play.py")),
                "--viz",
                "none",
                "--midi",
                str(midi),
                "--policies",
                str(output),
                "--learning-rollout",
                "--device",
                device,
                "--output",
                str(take),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    report = json.loads((take / "performance.json").read_text())
    if not report["completed_score"]:
        raise ValueError("The dynamic audition ended before the final stroke")
    hits = [h for h in report["attacks"] if h["voice"] == "hi_hat"]
    distance = np.abs(np.array([n.time for n in notes])[:, None] - np.array([h["mic_arrival_s"] for h in hits]))
    rows, cols = linear_sum_assignment(np.where(distance <= 0.12, distance, len(cases) + 1))
    paired = {r: c for r, c in zip(rows, cols, strict=True) if distance[r, c] <= 0.12}
    observations = []
    for i, (stage, velocity) in enumerate(cases):
        hit = hits[paired[i]] if i in paired else None
        observations.append(
            dict(
                stage=stage,
                velocity=velocity,
                matched=hit is not None,
                offset_ms=round(1000 * (hit["mic_arrival_s"] - notes[i].time), 2) if hit else None,
                mic_rms=hit["mic_rms_100ms"] if hit else None,
            )
        )

    def grade(stage):
        offsets = [o["offset_ms"] for o in observations if o["stage"] == stage and o["matched"]]
        return len(offsets), -sum(map(abs, offsets))

    best = max(range(3), key=grade)
    selected = best if grade(best)[0] > grade(0)[0] else 0
    result = dict(
        seed=seed,
        score_sha256=hashlib.sha256(midi.read_bytes()).hexdigest(),
        candidates_mm=[0, 7.5, 15],
        results=observations,
        selected=selected,
        extras=len(hits) - len(paired),
    )
    (output / "training.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    trained = output / "weights"
    trained.mkdir()
    for path in files:
        (trained / path.name).write_bytes(path.read_bytes())
    if selected:
        new_knots = np.array([0.15, 0.23, 0.35, 0.46, 0.60, 0.66, 0.90])
        new_values = np.stack(
            [np.array([[np.interp(k, knots, axis) for axis in voice.T] for k in new_knots]) for voice in values]
        )
        new_values[row, :, 1] -= depth_correction(new_knots, selected)
        actor.update(velocity_knots_1=new_knots, velocity_params_1=new_values)
        np.savez(trained / "drums.npz", **actor)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=68213)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(train(args.parent, args.output, args.seed, args.device))
