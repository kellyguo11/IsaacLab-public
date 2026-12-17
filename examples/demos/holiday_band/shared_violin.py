# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Learn a single pizzicato policy from randomized Agile violin exercises at both desks."""

import argparse
import json
from pathlib import Path

import numpy as np
from agile_score_policy import VELOCITIES, PlayingArm, grade, run
from performance_score import Note
from posture import OPEN_MIDI

VIOLINS = ("violin_1", "violin_2")
PITCHES = OPEN_MIDI[0]
SNAPSHOTS = (0, 2, 6, 8, 32, 288)


def plucks():
    # Search spatial excursion and temporal width without supplying performer trajectories.
    return np.array(
        [
            [width, 0.0, *(-(0.012 + depth) * np.exp(-0.5 * np.arange(-2, 3) ** 2))]
            for depth in (-0.003, -0.0008, 0.0006, 0.0018, 0.0031, 0.0055)
            for width in (0.020, 0.032, 0.047)
        ]
    )


def collect(xml, desk, rng, actions, directory):
    arm = PlayingArm(xml, desk)
    design = [(p, a) for _ in range(2) for p in PITCHES for a in range(len(actions))]
    rng.shuffle(design)
    starts = 0.55 + np.r_[0.0, np.cumsum(rng.uniform(0.31, 0.61, len(design) - 1))]
    notes = [Note(t, t + 0.13, p, float(rng.choice(VELOCITIES))) for t, (p, _) in zip(starts, design, strict=True)]
    events = run(xml, desk, arm, notes, [actions[a] for _, a in design], notes[-1].end + 0.4, directory, "cuda:0")
    matches, extra = grade(notes, events)
    spill = np.bincount([np.argmin(abs(starts - events[j][1])) for j in extra], minlength=len(notes))
    return [
        dict(
            desk=desk,
            pitch=p,
            action=a,
            extra=int(spill[i]),
            lag=None if hit is None else hit[1] - starts[i],
            impulse=None if hit is None else hit[2],
        )
        for i, ((p, a), hit) in enumerate(zip(design, matches, strict=True))
    ]


def learn(samples, actions):
    # A new policy rests above the strings until an action has evidence for that pitch.
    table = np.zeros((len(PITCHES), len(VELOCITIES), 7))
    table[:, :, 0] = 0.032
    for row, pitch in enumerate(PITCHES):
        observations = {}
        for sample in samples:
            if sample["pitch"] == pitch:
                observations.setdefault(sample["action"], []).append(sample)
        if not observations:
            continue
        returns = []
        leads = []
        for action_index, trials in observations.items():
            score = np.zeros(len(VELOCITIES))
            lags = []
            for trial in trials:
                if trial["lag"] is None:
                    score -= 3
                else:
                    lags.append(trial["lag"])
                    score += (
                        2 - abs(trial["lag"]) / 0.12 - 0.65 * np.abs(np.log(trial["impulse"] / (0.035 * VELOCITIES)))
                    )
                score -= trial["extra"]
            returns.append(score / len(trials))
            leads.append(float(np.median(lags)) if lags else 0.0)
        winners = np.argmax(returns, axis=0)
        for v, winner in enumerate(winners):
            if returns[winner][v] > -3:
                table[row, v] = actions[list(observations)[winner]]
                table[row, v, 1] = np.clip(leads[winner], -0.1, 0.1)
    return table


def train(xml, directory, seed):
    directory.mkdir(parents=True, exist_ok=True)
    actions = plucks()
    batches = [
        collect(xml, desk, rng, actions, directory / "exploration" / desk)
        for desk, rng in zip(VIOLINS, np.random.default_rng(seed).spawn(2), strict=True)
    ]
    # The learner receives one observation per desk alternately, with no score file in training.
    stream = [trial for pair in zip(*batches, strict=True) for trial in pair]
    save_checkpoints(directory, seed, actions, stream)


def save_checkpoints(directory, seed, actions, stream):
    for count in SNAPSHOTS:
        table = learn(stream[:count], actions)
        np.savez(
            directory / f"violin-{count:03}.npz",
            role="violin",
            pitches=PITCHES,
            velocity=VELOCITIES,
            actions=table,
            observations=count,
        )
    (directory / "training.json").write_text(
        json.dumps(dict(seed=seed, snapshots=SNAPSHOTS, actions=actions.tolist(), trials=stream), indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1429)
    args = parser.parse_args()
    train(args.xml, args.output, args.seed)
