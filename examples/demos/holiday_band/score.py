# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The public-domain Jingle Bells refrain, in C major and 4/4."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Stroke:
    time: float
    voice: int
    accent: float


def arrangement(bpm: float) -> tuple[list[list[Stroke]], float]:
    """Return one ordered part per hand, with a lead-in for the first attack."""
    beat = 60.0 / bpm
    phrase = [
        ("E", 1),
        ("E", 1),
        ("E", 2),
        ("E", 1),
        ("E", 1),
        ("E", 2),
        ("E", 1),
        ("G", 1),
        ("C", 1.5),
        ("D", 0.5),
        ("E", 4),
        ("F", 1),
        ("F", 1),
        ("F", 1.5),
        ("F", 0.5),
    ]
    endings = [
        [
            ("F", 1),
            ("E", 1),
            ("E", 1),
            ("E", 0.5),
            ("E", 0.5),
            ("E", 1),
            ("D", 1),
            ("D", 1),
            ("E", 1),
            ("D", 2),
            ("G", 2),
        ],
        [("F", 1), ("E", 1), ("E", 1), ("E", 0.5), ("E", 0.5), ("G", 1), ("G", 1), ("F", 1), ("D", 1), ("C", 4)],
    ]
    melody = []
    count = 0.0
    lead = 0.8
    for ending in endings:
        for note, duration in phrase + ending:
            melody.append(Stroke(lead + count * beat, "CDEFG".index(note), 1.0 if count % 4 == 0 else 0.78))
            count += duration
    low = [Stroke(lead + n * beat, 5, 1.0 if n % 4 == 0 else 0.78) for n in range(0, int(count), 2)]
    high = [Stroke(lead + n * beat, 6, 0.84) for n in range(1, int(count) - 1, 2)]
    high += [Stroke(lead + n * beat, 6, 0.68) for n in (int(count) - 1, int(count) - 0.5)]
    return [melody, low, high], lead + count * beat + 1.4
