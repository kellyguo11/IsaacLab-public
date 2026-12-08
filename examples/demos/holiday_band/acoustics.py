# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Listen to measured forces through damped stiff-string and circular-membrane modes."""

import math

import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter

RATE = 48000


def velocity(force, hz, frequency, decay, mass):
    """Exact underdamped velocity response to a piecewise-constant contact force."""
    ratio = RATE // hz
    if RATE % hz:
        raise ValueError("Audio rate must be a multiple of physics rate.")
    deltas = np.zeros(len(force) * ratio)
    deltas[::ratio] = np.diff(force, prepend=0)
    omega = math.sqrt((2 * math.pi * frequency) ** 2 - decay**2)
    pole = math.exp(-decay / RATE)
    angle = omega / RATE
    return lfilter([0, pole * math.sin(angle) / (mass * omega)], [1, -2 * pole * math.cos(angle), pole * pole], deltas)


def sound(voice, force, contact_xyz, hz):
    dry = np.zeros(len(force) * (RATE // hz))
    modes = voice.modes
    if modes.string:
        drive = modes.drive
    else:
        radius = np.linalg.norm(contact_xyz[:, :2] - np.asarray(voice.source[:2]), axis=1) / voice.size
        drive = modes.membrane_shape(np.clip(radius, 0.0, 1.0))
    for i, freq in enumerate(modes.frequency):
        dry += modes.radiation[i] * velocity(force * drive[..., i], hz, freq, modes.decay[i], modes.mass[i])
    if modes.string:
        dry = 2.6 * (dry + 16 * velocity(dry, RATE, 195, 45, 0.35) + 28 * velocity(dry, RATE, 475, 72, 0.24))
    else:
        dry *= 0.0055
    return dry


def receive(mix, dry, source, listener):
    """Direct, stage-reflected and rear-wall paths to two microphones separated by 18 cm."""
    source = np.asarray(source)
    for side, offset in enumerate((-0.09, 0.09)):
        ear = np.asarray(listener) + [0, offset, 0]
        for location, reflection in (
            (source, 1.0),
            (source * [1, 1, -1], 0.31),
            ([-2.60 - source[0], source[1], source[2]], 0.22),
        ):
            distance = np.linalg.norm(location - ear)
            delay = distance / 343.0 * RATE
            tick = math.floor(delay)
            fraction = delay - tick
            for start, weight in ((tick, 1 - fraction), (tick + 1, fraction)):
                count = min(len(dry), len(mix) - start)
                if count > 0:
                    mix[start : start + count, side] += reflection * weight * dry[:count] / max(distance, 0.08)


def attacks(voices, forces, hz):
    """Group successive contacts within one rebound into measured physical strikes."""
    hits = []
    for i, voice in enumerate(voices):
        active = np.flatnonzero(forces[:, i] > 0.035)
        if not len(active):
            continue
        for group in np.split(active, np.flatnonzero(np.diff(active) > 0.085 * hz) + 1):
            impulse = forces[group, i].sum() / hz
            if impulse > 0.00008:
                hits.append(dict(voice=voice.name, time_s=group[0].item() / hz, impulse_Ns=impulse))
    return sorted(hits, key=lambda event: event["time_s"])


def render(output, voices, forces, positions, hz, listener, parts):
    # Keep a fixed gain for every layout and allow the measured response to decay after the last tick.
    forces_tail = np.pad(forces, ((0, 2 * hz), (0, 0)))
    xyz = np.pad(positions, ((0, 2 * hz), (0, 0), (0, 0)))
    mix = np.zeros((len(forces_tail) * (RATE // hz), 2))
    for i, voice in enumerate(voices):
        if np.any(forces[:, i]):
            receive(mix, sound(voice, forces_tail[:, i], xyz[:, i], hz), voice.source, listener)
    peak = np.abs(mix).max()
    # Floating-point WAV preserves linear gain even for a near-field microphone.
    wavfile.write(output / "jingle-bells.wav", RATE, mix.astype(np.float32))
    hits = attacks(voices, np.abs(forces), hz)
    used = set()
    results = {}
    for part in parts:
        expected = [s for s in part if s.time < len(forces) / hz]
        errors = []
        for s in expected:
            candidates = [
                (abs(h["time_s"] - s.time), j)
                for j, h in enumerate(hits)
                if h["voice"] == voices[s.voice].name and j not in used and abs(h["time_s"] - s.time) <= 0.12
            ]
            if candidates:
                error, hit = min(candidates)
                used.add(hit)
                errors.append(error)
        results[voices[part[0].voice].name if len(set(s.voice for s in part)) == 1 else "piano"] = {
            "matched": len(errors),
            "expected": len(expected),
            "max_onset_error_ms": round(1000 * max(errors), 2) if errors else None,
        }
    return dict(score=results, extra_attacks=len(hits) - len(used), audio_peak=float(peak), attacks=hits)
