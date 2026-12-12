# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The public-domain Jingle Bells refrain, in C major and 4/4."""

from dataclasses import dataclass, replace

SNARE, RACK_TOM, FLOOR_TOM, HI_HAT, RIDE, KICK = range(88, 94)
FIRST_STRING = KICK + 1
CHORDS = ("C", "C", "C", "C", "F", "C", "G", "G", "C", "C", "C", "C", "F", "C", "G", "C")


@dataclass(frozen=True)
class Stroke:
    time: float
    voice: int
    accent: float
    written_dynamic: float | None = None


def arrangement(bpm: float, *, drum_part: str = "fills") -> tuple[list[list[Stroke]], float]:
    """Return one ordered part per hand, with a lead-in for the first attack."""
    if drum_part not in ("backbeat", "fills"):
        raise ValueError("Choose the backbeat or fills drum part.")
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

    def hit(n, voice, scale=1.0):
        return Stroke(lead + n * beat, voice, min(1.1, accent(n) * scale), accent(4 * (n // 4)))

    for ending in endings:
        for note, duration in phrase + ending:
            midi = dict(C=60, D=62, E=64, F=65, G=67)[note]
            melody.append(hit(count, midi - 21))
            count += duration

    # One harmonic rhythm for all four string desks. The upper strings answer
    # sustained melody notes. Bass and kick establish the same bar line.
    voicing = {"C": (3, 0, 0, 0), "F": (2, 2, 0, 0), "G": (1, 0, 1, 1)}
    strings = [[] for _ in range(4)]
    left, right, kick = [], [], []
    for bar, chord in enumerate(CHORDS):
        first = 4 * bar
        last = bar == 15
        kick.append(hit(first, KICK))
        for beat_in_bar in range(1 if last else 4):
            at = first + beat_in_bar
            if beat_in_bar % 2 == 0:
                if bar in (3, 7, 11, 14, 15):
                    right.append(hit(at, RIDE, 0.76))
                else:
                    left.append(hit(at, HI_HAT, 0.76))
            elif beat_in_bar == 3 and bar in (3, 7, 11, 14):
                left.append(hit(at, RACK_TOM, 0.78))
                if bar in (7, 14):
                    right.append(hit(at, FLOOR_TOM, 0.70))
            else:
                right.append(hit(at, SNARE, 0.78))
        # Give the melody space in the first phrase, then let the whole quartet
        # accent beat three together. Everyone resolves on the last downbeat.
        entries = (
            (0,) if last else (2,),
            (0,) if last or bar % 4 in (0, 2) else (2,),
            (0,) if last else (2,),
            (0,) if last or bar % 4 != 3 else (0, 2),
        )
        for desk, beats in enumerate(entries):
            for b in beats:
                lane = voicing[chord][desk]
                strings[desk].append(hit(first + b, FIRST_STRING + 4 * desk + lane, 0.78 if desk != 3 else 0.90))
    if drum_part == "backbeat":
        left = [replace(stroke, voice=HI_HAT) for stroke in left]
        right = [replace(stroke, voice=SNARE) for stroke in right]
    return [melody, left, right, kick, *strings], lead + count * beat + 1.4


def bowed_notes(desk, bpm):
    """Support the pianist's refrain with paired bow attacks and a lighter middle beat on repeated bells."""
    parts, duration = arrangement(bpm)
    melody = parts[0]
    beat = 60.0 / bpm
    # Double E and F in the first desk, and G in the second. On the low piano C,
    # complete the C-major triad. Open D supplies the lower voice under F or G.
    harmony = {60: (64, 67), 62: (62, 67), 64: (64, 67), 65: (65, 62), 67: (62, 67)}
    voice = ("violin_1", "violin_2").index(desk)
    notes = []
    for i, key in enumerate(melody):
        half_beats = round(2 * (key.time - melody[0].time) / beat)
        bar, subdivision = divmod(half_beats, 8)
        if subdivision not in (0, 4) and not (bar % 8 in (0, 1) and subdivision == 2):
            continue
        written = (melody[i + 1].time - key.time) / beat if i + 1 < len(melody) else 4.0
        length = min(2.0, written * (0.48 if written <= 1.01 else 0.76))
        weight = 0.55 if subdivision == 2 else 0.72
        notes.append((key.time, key.time + length * beat, harmony[key.voice + 21][voice], key.accent * weight))
    for i, following in enumerate(notes[1:]):
        start, end, midi, level = notes[i]
        spacing = following[0] - start
        rest = 0.45 if spacing >= 1.8 * beat else 0.18
        notes[i] = (start, min(end, following[0] - rest), midi, level)
    return notes, duration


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
