# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The public-domain Jingle Bells refrain, in C major and 4/4."""

from dataclasses import dataclass

SNARE, RACK_TOM, FLOOR_TOM, HI_HAT, RIDE, KICK = range(88, 94)
FIRST_STRING = KICK + 1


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
            midi = dict(C=60, D=62, E=64, F=65, G=67)[note]
            melody.append(Stroke(lead + count * beat, midi - 21, accent(count)))
            count += duration

    def hit(n, voice, scale=1.0):
        return Stroke(lead + n * beat, voice, min(1.1, accent(n) * scale))

    left = [hit(n, RACK_TOM if n % 16 in (13, 15) else SNARE) for n in range(1, 64, 2)]
    right = [hit(n, FLOOR_TOM if n % 16 == 14 else RIDE if n % 8 in (4, 6) else HI_HAT) for n in range(0, 64, 2)]
    kick = [hit(n, KICK) for n in range(0, 64, 4)]
    # Open-string pizzicato voicings: fifths and octave doublings, staggered entrances.
    strings = []
    for idx, offset in enumerate((0.5, 1.5, 2.5, 0.0)):
        line = []
        for bar in range(16):
            # Choose one open string (lowest = 0) for each player on I, IV and V.
            harmony = ("I", "I", "I", "V", "IV", "I", "V", "I")[bar % 8]
            lane = {"I": (3, 0, 0, 0), "IV": (2, 2, 3, 0), "V": (1, 0, 1, 1)}[harmony][idx]
            for beat_in_bar in (0, 2) if idx in (0, 3) else (0,):
                line.append(hit(bar * 4 + offset + beat_in_bar, FIRST_STRING + 4 * idx + lane, 0.94))
        strings.append(line)
    return [melody, left, right, kick, *strings], lead + count * beat + 1.4


def accent(beat):
    """Four-bar echo, return and crescendo over the full sixteen bars."""
    bar = int(beat // 4)
    level = (0.27, 0.35, 0.47, 0.60, 0.88, 0.91, 0.98, 0.82, 0.25, 0.35, 0.44, 0.55, 0.70, 0.82, 0.98, 1.07)[
        min(bar, 15)
    ]
    return level * (1.0 if beat % 2 < 0.6 else 0.86)


def pedal_phrases(bpm):
    """Return start and release times for the left sostenuto and right damper pedal."""
    beat = 60.0 / bpm

    def time(b):
        return 0.8 + b * beat

    return [
        [(time(b) - 0.034, time(b + 3.85)) for b in (8, 40)],
        [
            (time(b) - 0.055, time(b + end))
            for b, end in ((4, 3.6), (12, 3.7), (28, 3.6), (44, 3.7), (56, 3.5), (60, 3.95))
        ],
    ]
