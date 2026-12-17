# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Refine torque responses by repeating notes at randomized intervals in a continuous Newton rollout."""

import argparse
from pathlib import Path

import numpy as np
from agile_score_policy import grade
from motor_policy import SCALE, events, reward, time_features
from motor_practice import HZ, STRIDE, InvalidRollout, Practice
from performance_score import Note


def practice(xml, source, output, rounds, seed):
    with np.load(source) as data:
        ck = dict(data)
    role = str(ck["role"])
    active = np.argwhere(np.any(ck["actions"] != 0, axis=(2, 3)))
    width = 6 if role == "piano" else 16
    count = len(active) * width
    station = Practice(xml, role, count)
    station.grasp.assign(np.broadcast_to(ck["grasp"], (count, 20, 3)).copy())
    rng = np.random.default_rng(seed)
    n = 4
    length = round(HZ * (2.1 if role == "piano" else 2.8))
    clock = np.arange(length) / HZ
    p, v = active.T
    completed = 0
    for iteration in range(rounds):
        center = ck["actions"][p, v]
        low, high = (-8.4, -5.4) if role == "piano" else (-7.2, -4.1)
        sigma = np.exp(rng.uniform(low, high, (len(active), width, 1, 1)))
        candidates = center[:, None] + sigma * (rng.normal(size=(len(active), width, 7, 7)) @ ck["feedback"][:, :7].T)
        candidates[:, 0] = center
        # A successful motor response at another dynamic is a candidate, too.
        candidates[:, 1] = ck["actions"][p, (v + 1 + iteration % 2) % 3]
        start = 0.27 if role == "piano" else rng.uniform(0.65, 0.90)
        onset = start + np.r_[0, np.cumsum(rng.uniform(0.32, 0.51, n - 1))]
        features = sum(time_features(clock - t) for t in onset)
        drive = np.einsum("tk,nka->tna", features, candidates.reshape(-1, 7, 7))
        try:
            force, states, _ = station.run(drive, ck["feedback"], trace=True)
        except InvalidRollout:
            # Never update a policy from a batch with a solver capacity error.
            print("Discarded invalid batch", iteration)
            continue
        cost = 0.015 * np.max(abs(np.diff(states[:, :, :7], axis=0)), axis=(0, 2)) * (HZ / STRIDE)
        if role == "drums":
            cost += 90 * station.slip.max(axis=0) + 25 * np.linalg.norm(station.shaft[-1] - station.shaft[100], axis=1)
        losses = cost.reshape(-1, width)
        for i, (index, level) in enumerate(active):
            pitch = station.pitches[index]
            velocity = ck["anchors"][level]
            notes = [Note(t, t + 0.10, pitch, velocity) for t in onset]
            for j in range(width):
                hits = events(force[:, i * width + j], station.pitches, station.plucked)
                matched, extra = grade(notes, hits)
                losses[i, j] += len(extra) * 2
                for note, hit in zip(notes, matched, strict=True):
                    if hit is None:
                        losses[i, j] += 4
                    else:
                        losses[i, j] -= reward(hit[1] - note.start, hit[2], SCALE[role] * velocity)[1]
        winners = losses.argmin(axis=1)
        ck["actions"][p, v] = candidates[np.arange(len(active)), winners]
        completed += 1
        ck["trials"] += count * n
        print(iteration, losses[:, 0].sum(), losses.min(axis=1).sum())
    if not completed:
        raise InvalidRollout("No valid refinement batches")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **ck)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--seed", type=int, default=442)
    args = parser.parse_args()
    practice(args.xml, args.source, args.output, args.rounds, args.seed)
