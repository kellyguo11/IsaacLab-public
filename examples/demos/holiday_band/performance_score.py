# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Read conductor time and instrument parts from a standard MIDI performance score."""

from collections import defaultdict, deque
from dataclasses import dataclass

import mido
import numpy as np
from posture import OPEN_MIDI, QUARTET
from score import FIRST_STRING, FLOOR_TOM, HI_HAT, KICK, RACK_TOM, RIDE, SNARE, Stroke

LANES = ("piano_right", "drums_left", "drums_right", "drums_foot", *QUARTET)
PERCUSSION = {36: KICK, 38: SNARE, 42: HI_HAT, 45: FLOOR_TOM, 48: RACK_TOM, 51: RIDE}
LEAD = 0.8


@dataclass(frozen=True)
class Note:
    start: float
    end: float
    pitch: int
    velocity: float


def read_score(path, *, selected_part=None):
    """Apply the conductor tempo map and retain note ends, rests, and simultaneous parts.

    Channels 1–5 carry piano and the quartet. General MIDI percussion uses channel 10.
    An optional (zero-based MIDI channel, lane) selects just one part from an external score.
    """
    if selected_part is not None and (selected_part[0] not in range(16) or selected_part[1] not in LANES):
        raise ValueError("Select a MIDI channel from 0 through 15 and a known effector lane")
    score = mido.MidiFile(path)
    if score.type == 2 or score.ticks_per_beat <= 0:
        raise ValueError("Use a synchronous MIDI file with metrical time.")
    time = LEAD
    sounding = defaultdict(deque)
    parts = {role: [] for role in LANES}
    pedals = [[], []]
    down = {}
    for message in score:
        time += message.time
        if selected_part is not None and getattr(message, "channel", None) != selected_part[0]:
            continue
        if message.type == "pitchwheel" and message.pitch:
            raise ValueError(f"Continuous pitch bends are outside the trained range on channel {message.channel + 1}.")
        piano_channel = selected_part[0] if selected_part and selected_part[1] == "piano_right" else 0
        piano_part = selected_part is None or selected_part[1] == "piano_right"
        if (
            piano_part
            and message.type == "control_change"
            and message.channel == piano_channel
            and message.control in (64, 66)
        ):
            pedal = int(message.control == 64)
            if message.value >= 64:
                down.setdefault(pedal, time)
            elif pedal in down:
                pedals[pedal].append((down.pop(pedal), time))
        if message.type not in ("note_on", "note_off"):
            continue
        key = (message.channel, message.note)
        if message.type == "note_on" and message.velocity:
            sounding[key].append((time, message.velocity / 127))
            continue
        if not sounding[key]:
            raise ValueError(f"Unpaired note-off on channel {key[0] + 1}, pitch {key[1]}")
        start, strength = sounding[key].popleft()
        channel, pitch = key
        if selected_part is not None:
            lane = selected_part[1]
        elif channel == 9 and pitch in PERCUSSION:
            lane = "drums_foot" if pitch == 36 else "drums_left" if pitch in (42, 48) else "drums_right"
        elif channel in range(5):
            lane = ("piano_right", *QUARTET)[channel]
        else:
            raise ValueError(f"Unassigned MIDI channel or percussion voice {key}")
        parts[lane].append(Note(start, time, pitch, strength))
    if any(sounding.values()):
        raise ValueError("Unreleased MIDI notes at end of score")
    for pedal, start in down.items():
        pedals[pedal].append((start, time))
    for role, notes in parts.items():
        notes.sort(key=lambda n: n.start)
        if any(a.end > b.start + 1e-7 for a, b in zip(notes, notes[1:])):
            raise ValueError(f"Overlapping notes on single effector {role}")
    if any(note.end <= note.start for notes in parts.values() for note in notes):
        raise ValueError("Every scored note needs positive duration")
    return parts, pedals, time + 0.6


def tempo_map(path):
    time = 0.0
    changes = {0.0: 120.0}
    for msg in mido.MidiFile(path):
        time += msg.time
        if msg.type == "set_tempo":
            changes[time] = mido.tempo2bpm(msg.tempo)
    return [{"score_s": t, "bpm": bpm} for t, bpm in changes.items()]


def strike_parts(parts, bowed=False):
    """Map a plucked ensemble score to actual key, drum and string ports."""
    result = []
    for role, notes in parts.items():
        strokes = []
        for n in notes:
            if bowed and role in QUARTET[:2]:
                continue
            if role == "piano_right" and 21 <= n.pitch <= 108:
                voice = n.pitch - 21
            elif role.startswith("drums"):
                voice = PERCUSSION[n.pitch]
            elif role in QUARTET and n.pitch in OPEN_MIDI[QUARTET.index(role)]:
                i = QUARTET.index(role)
                voice = FIRST_STRING + 4 * i + OPEN_MIDI[i].index(n.pitch)
            else:
                raise ValueError(f"{role} cannot strike MIDI {n.pitch} in the open-string ensemble")
            strokes.append(Stroke(n.start, voice, n.velocity, n.velocity))
        result.append(strokes)
    return result


def write_recital(path, bowed, pedals):
    """Export the existing sixteen-bar concert arrangement as notation for a learned performance."""
    from score import arrangement, bowed_notes, pedal_phrases

    bpm = 112
    beat = 60 / bpm
    mid = mido.MidiFile(ticks_per_beat=960)

    def tick(t):
        return round((t - LEAD) / beat * mid.ticks_per_beat)

    def add_track(name, events):
        track = mid.add_track(name)
        previous = 0
        for at, _, msg in sorted(events, key=lambda item: item[:2]):
            track.append(msg.copy(time=at - previous))
            previous = at

    parts, duration = arrangement(bpm)
    add_track(
        "Jingle Bells",
        [
            (0, 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm))),
            (tick(duration - 0.6), 0, mido.MetaMessage("end_of_track")),
        ],
    )
    drum_pitches = {v: k for k, v in PERCUSSION.items()}
    for index, (lane, part) in enumerate(zip(LANES, parts, strict=True)):
        channel = 0 if index == 0 else 9 if index < 4 else index - 3
        events = []
        if bowed and lane in QUARTET[:2]:
            notes, _ = bowed_notes(lane, bpm)
        else:
            notes = []
            for j, stroke in enumerate(part):
                if index == 0:
                    pitch = stroke.voice + 21
                    end = part[j + 1].time if j + 1 < len(part) else LEAD + 64 * beat
                elif index < 4:
                    pitch = drum_pitches[stroke.voice]
                    end = stroke.time + 0.15 * beat
                else:
                    pitch = OPEN_MIDI[index - 4][(stroke.voice - FIRST_STRING) % 4]
                    end = stroke.time + 0.50 * beat
                notes.append((stroke.time, end, pitch, stroke.accent))
        for start, end, pitch, accent in notes:
            velocity = int(np.clip(round(127 * accent), 1, 127))
            events.extend(
                [
                    (tick(start), 1, mido.Message("note_on", channel=channel, note=pitch, velocity=velocity)),
                    (tick(end), 0, mido.Message("note_off", channel=channel, note=pitch, velocity=0)),
                ]
            )
        add_track(lane, events)
    if pedals:
        events = []
        for control, windows in zip((66, 64), pedal_phrases(bpm), strict=True):
            for start, end in windows:
                for t, value in [(start, 127), (end, 0)]:
                    events.append(
                        (
                            tick(t),
                            int(value > 0),
                            mido.Message("control_change", channel=0, control=control, value=value),
                        )
                    )
        add_track("Piano pedals", events)
    mid.save(path)


def write_example(path, title, seed=0, bars=4, bowed=False, pedals=False):
    """Write an arrangement or randomized training exercise, with independent instrument tracks."""
    if title == "jingle-bells":
        write_recital(path, bowed, pedals)
        return
    rng = np.random.default_rng(seed)
    melodies = {
        "ode": ([64, 64, 65, 67, 67, 65, 64, 62, 60, 60, 62, 64, 64, 62, 62], [1] * 12 + [1.5, 0.5, 2]),
        "frere-jacques": ([60, 62, 64, 60, 60, 62, 64, 60, 64, 65, 67, 64, 65, 67], [1] * 8 + [1, 1, 2, 1, 1, 2]),
        "mary": ([64, 62, 60, 62, 64, 64, 64, 62, 62, 62, 64, 67, 67], [1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 1, 1, 2]),
        "hot-cross-buns": (
            [64, 62, 60, 64, 62, 60, 60, 60, 60, 60, 62, 62, 62, 62, 64, 62, 60],
            [1, 1, 2, 1, 1, 2, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1, 1, 2],
        ),
    }
    meter = 480
    mid = mido.MidiFile(ticks_per_beat=meter)
    bpm = {"ode": 104, "frere-jacques": 100, "mary": 112, "hot-cross-buns": 92}.get(title, int(rng.integers(92, 119)))
    conductor = mid.add_track("Conductor")
    conductor.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    if title == "frere-jacques":
        conductor.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(110), time=8 * meter))
    if title == "practice":
        beats = np.arange(bars * 4)
        melody = list(zip(beats, rng.choice([60, 62, 64, 65, 67], len(beats)), np.full(len(beats), 0.72), strict=True))
    else:
        pitches, durations = melodies[title]
        melody = list(zip(np.cumsum([0, *durations[:-1]]), pitches, np.asarray(durations) * 0.78, strict=True))
        bars = 4
    tracks = [melody]
    harmony = [[62, 69, 76], [55, 69], [48, 55], [36, 43]]
    if bowed:
        harmony[:2] = [[62, 64, 65, 67], [67, 62, 64, 65]]
    for i, options in enumerate(harmony):
        notes = []
        for a in np.arange(i % 2, 4 * bars, 2):
            p = int(rng.choice(options)) if title == "practice" else options[(int(a) // 4 + i) % len(options)]
            notes.append((a, p, 1.15 if bowed and i < 2 else 0.50))
        tracks.append(notes)
    kit = []
    for i in range(4 * bars):
        if i % 2 == 0:
            kit.extend([(i, 36, 0.25), (i, 42 if i % 8 != 6 else 48, 0.25)])
        else:
            kit.append((i, 38 if i % 4 == 1 else 51 if i % 8 == 3 else 45, 0.25))
    if title == "frere-jacques":
        # Leave space around the melody, then answer its second phrase in the violins.
        for i, options in enumerate(harmony):
            starts = ([0, 3, 5, 8, 10, 13, 15], [2, 4, 7, 9, 12, 14], [0, 4, 6, 8, 12, 14], [0, 4, 8, 10, 12])[i]
            tracks[i + 1] = [
                (a, options[(j + i) % len(options)], 0.85 if bowed and i < 2 else 0.5) for j, a in enumerate(starts)
            ]
        kit = [(a, 36, 0.25) for a in (0, 3, 4, 8, 10, 12, 15)]
        kit.extend((a, 42, 0.20) for a in (0, 2, 4, 6, 8, 10, 12, 14))
        kit.extend((a, p, 0.20) for a, p in ((1, 38), (3, 51), (5, 38), (7, 45), (9, 38), (11, 51), (13, 38), (15, 45)))
    tracks.append(kit)
    for role, channel, notes in zip(("Piano", *QUARTET, "Drum kit"), (0, 1, 2, 3, 4, 9), tracks, strict=True):
        track = mid.add_track(role)
        events = []
        for a, p, d in notes:
            velocity = int(rng.integers(55, 113)) if title == "practice" else 94 if a % 4 == 0 else 76
            events.extend([(round(a * meter), 1, int(p), velocity), (round((a + d) * meter), 0, int(p), 0)])
        previous = 0
        for tick, on, p, v in sorted(events):
            track.append(
                mido.Message("note_on" if on else "note_off", channel=channel, note=p, velocity=v, time=tick - previous)
            )
            previous = tick
    if pedals:
        pedal_track = mid.add_track("Piano pedals")
        previous = 0
        for beat, control, value in (
            (0, 64, 127),
            (3.5, 64, 0),
            (4.3, 66, 127),
            (7.5, 66, 0),
            (8, 64, 127),
            (11.5, 64, 0),
        ):
            tick = round(beat * meter)
            pedal_track.append(
                mido.Message("control_change", channel=0, control=control, value=value, time=tick - previous)
            )
            previous = tick
    mid.save(path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("title", choices=("practice", "ode", "mary", "hot-cross-buns", "frere-jacques", "jingle-bells"))
    parser.add_argument("output")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bowed", action="store_true")
    parser.add_argument("--pedals", action="store_true")
    parser.add_argument("--bars", type=int, default=4)
    args = parser.parse_args()
    write_example(args.output, args.title, args.seed, args.bars, args.bowed, args.pedals)
