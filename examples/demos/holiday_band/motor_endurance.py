# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Select finger and arm responses together over long, randomized free-stick workouts."""

import argparse
from pathlib import Path

import numpy as np
from agile_score_policy import grade
from motor_policy import SCALE, events, reward, time_features
from motor_practice import HZ, Practice
from performance_score import Note


def select(xml, source, output, seed, worlds, length, initial):
    rng = np.random.default_rng(seed)
    station = Practice(xml, "drums", worlds)
    with np.load(source) as f:
        policy = dict(f)
    if policy["role"] != "drums":
        raise ValueError("Expected a drum checkpoint")
    x = np.tile(policy["actions"], (worlds, 1, 1, 1, 1))
    fingers = np.tile(policy["grasp"], (worlds, 1, 1))
    # Explore different hand pressures as well as the choice of strokes that can coexist across a phrase.
    idx = [0, 1, 2, 3] + [4, 5, 6, 7] * 4
    offsets = rng.normal(size=(worlds - 1, 8)) * rng.uniform(0.0, 0.55 if initial else 0.12, (worlds - 1, 1))
    fingers[1:, :, 0] += offsets[:, idx]
    spread = 0.05 if initial else 0.018
    fingers[1:, :, 2] *= rng.uniform(1 - spread, 1 + spread, (worlds - 1, 1))
    # Also compare the unmodified grasp at each combination of the learned striking strengths.
    fingers[:28] = policy["grasp"]
    station.grasp.assign(fingers)
    for j in range(1, worlds):
        for p in range(3):
            choices = rng.integers(3, size=3) if j % 2 else np.full(3, rng.integers(3))
            if j <= 27:
                choices = np.full(3, ((j - 1) // 3**p) % 3)
            elif j % 3 == 0:
                choices = np.arange(3)
            x[j, p] = policy["actions"][p, choices]
    # Perturb effort scales as a group to test whether a stroke still reaches its
    # surface after other strikes have shifted the tool within the fingers.
    if worlds > 28:
        low, high = (1.0, 1.27) if initial else (0.78, 1.18)
        x[28:] *= rng.uniform(low, high, (worlds - 28, 3, 1, 1, 1))
    if initial and worlds > 28:
        # Blend in the single-hit weights. A quieter stroke may help avoid losing the grip.
        with np.load(initial) as before:
            if not np.array_equal(policy["feedback"], before["feedback"]):
                raise ValueError("The two stages must come from the same arm search")
            mix = rng.uniform(0, 1, (worlds - 28, 3, 1, 1, 1))
            x[28:] = mix * x[28:] + (1 - mix) * before["actions"]
    onset = 0.65 + np.r_[0, np.cumsum(rng.uniform(0.31, 0.57, length - 1))]
    clock = np.arange(int(np.ceil(onset[-1] + 0.55)) * HZ) / HZ
    drive = np.zeros((len(clock), worlds, 7), np.float32)
    notes = []
    for t in onset:
        pitch, level = rng.integers(3, size=2)
        notes.append(Note(t, t + 0.15, station.pitches[pitch], policy["anchors"][level]))
        span = slice(*np.searchsorted(clock, (t - 0.16, t + 0.11)))
        drive[span] = np.einsum("tk,nka->tna", time_features(clock[span] - t), x[:, pitch, level])
    force, _, _ = station.run(drive, policy["feedback"], reject_individually=True)
    results = []
    print("Discarded worlds", np.flatnonzero(station.invalid))
    for j in np.flatnonzero(~station.invalid):
        slip = float(station.slip[:, j].max())
        measured = events(force[:, j], station.pitches, False)
        matches, extras = grade(notes, measured)
        values = [
            reward(hit[1] - n.start, hit[2], n.velocity * SCALE["drums"]) if hit is not None else (-1, -1)
            for hit, n in zip(matches, notes, strict=True)
        ]
        points = sum(pair[0] for pair in values) - len(extras)
        score = sum(pair[1] for pair in values) - len(extras)
        results.append((slip < 0.025, points, float(score - 120 * slip), -slip, int(j)))
    if initial:
        results.sort(reverse=True)
    else:
        # After establishing a reliable hold, include dynamic control in the selection.
        results.sort(key=lambda entry: (entry[0], entry[1] + 0.8 * entry[2]), reverse=True)
    print("Top five", results[:5])
    if not results[0][0]:
        raise RuntimeError("No grip survived the full exercise")
    winner = results[0][-1]
    policy.update(grasp=fingers[winner], actions=x[winner], trials=policy["trials"] + worlds * length)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez(output, **policy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--length", type=int, default=48)
    parser.add_argument("--seed", type=int, default=94)
    parser.add_argument("--initial", type=Path)
    args = parser.parse_args()
    select(args.xml, args.source, args.output, args.seed, args.worlds, args.length, args.initial)
