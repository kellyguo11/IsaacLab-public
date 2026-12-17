# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Audio-rate modal radiation from hammer impulses, drum strikes and string releases."""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

RATE = 48000
DECAY_RATES = np.array([1.5, 3.5, 8, 18, 40, 90, 210, 480])
# Reference impulse (N s) and relative radiating pressure at that impulse.
RESPONSE = {
    "grand": (0.007, 0.16),
    "snare": (0.85, 0.19),
    "rack_tom": (0.75, 0.16),
    "floor_tom": (1.1, 0.19),
    "hi_hat": (0.04, 0.10),
    "ride": (0.90, 0.15),
    "kick": (0.55, 0.27),
    "violin": (0.055, 0.12),
    "viola": (0.075, 0.14),
    "cello": (0.045, 0.17),
}


@lru_cache(maxsize=1)
def profiles():
    return json.loads(Path(__file__).with_name("radiation_modes.json").read_text())


@lru_cache(maxsize=64)
def impulse_response(profile_name, pitch_hz, variant, pluck_loss=0.0):
    """Sum damped oscillators. Only resonance parameters are loaded from the fitted bank."""
    model = profiles()[profile_name]
    t = np.arange(round(model["tail_s"] * RATE)) / RATE
    from waves import radiation_blocks

    rng = np.random.default_rng(153 + variant)
    result = np.zeros_like(t)
    frequency, decay, phase, weight = [], [], [], []
    groups = []
    for band in model["bands"]:
        f = np.asarray(band["frequencies"], dtype=float)
        if band["harmonic"]:
            f *= pitch_hz
        f = f[f < RATE * 0.47]
        if not len(f):
            continue
        phi = rng.uniform(-np.pi, np.pi, len(f))
        rise = round(band["rise_s"] * RATE)
        residues = np.asarray(band["residues"]) * np.sqrt(2 / len(f))
        if pluck_loss and band["harmonic"] and band["frequencies"] == [1.0]:
            # Close solo microphone mix. Preserve the fundamental when a strong body
            # resonance at the second partial competes with the new release.
            residues *= 1.65
        if rise:
            groups.append((len(weight), 0, rise))
            frequency.extend(f)
            phase.extend(phi)
            decay.extend(np.zeros(len(f)))
            weight.extend(np.full(len(f), residues.sum()))
        groups.append((len(weight), rise, len(t)))
        for residue, loss in zip(residues, DECAY_RATES, strict=True):
            if residue:
                frequency.extend(f)
                phase.extend(phi + 2 * np.pi * f * rise / RATE)
                decay.extend(np.full(len(f), loss))
                weight.extend(np.full(len(f), residue))
    # Unit-pressure responses are integrated in Newton. Convolution and the two
    # microphone propagation paths use linearity to reuse each physical response.
    groups = [g for i, g in enumerate(groups) if g[0] < (groups[i + 1][0] if i + 1 < len(groups) else len(weight))]
    starts = [g[0] for g in groups]
    for first, values in radiation_blocks(frequency, decay, phase, RATE, len(t)):
        bands = np.add.reduceat(values * np.asarray(weight), starts, axis=1)
        for i, (_, offset, end) in enumerate(groups):
            a = first + offset
            b = min(end, a + len(values))
            if b > a:
                pressure = bands[: b - a, i]
                if end < len(t):
                    pressure = pressure * np.sin(np.pi / 2 * np.arange(a, b) / end) ** 2
                result[a:b] += pressure
    # The finite rise also starts every causal response at zero pressure.
    result *= -np.expm1(-t / model["rise_s"]) * np.exp(-pluck_loss * t)
    result[-480:] *= np.linspace(1, 0, 480)
    return result / max(np.linalg.norm(result[:4800]) / math.sqrt(4800), 1e-12)


def contact_groups(force, dt, threshold=0.035, gap=0.055):
    """Group contact ticks into a single audible and scoreable mechanical event."""
    active = np.flatnonzero(np.abs(force) > threshold)
    for group in np.split(active, np.flatnonzero(np.diff(active) * dt > gap) + 1):
        if len(group):
            impulse = float(np.abs(force[group]).sum() * dt)
            if impulse >= 0.00008:
                yield group, impulse


def render_voice(voice, force, hz, closed=None, surface_velocity=None, positions=None, *, gap=0.085, pluck_loss=0.0):
    """Excite the radiating modes at measured contacts. A pluck speaks on release."""
    dry = np.zeros(len(force) * (RATE // hz))
    active = np.flatnonzero(np.abs(force) > 0.035)
    if not len(active):
        return dry
    plucked = voice.family.startswith("violin") or voice.family in ("viola", "cello")
    family = "violin" if voice.family.startswith("violin") else voice.family if voice.modes.string else voice.name
    pitch = voice.modes.frequency[0] if plucked or family == "grand" else 0.0
    midi = round(69 + 12 * np.log2(pitch / 440)) if pitch else None
    profile = f"{family}_{midi}" if plucked else family
    variant = int(voice.family == "violin_2")
    response = impulse_response(profile, round(float(pitch), 4), variant, pluck_loss if plucked else 0.0)
    impulse_scale, pressure = RESPONSE[family]
    for group, impulse in contact_groups(force, 1 / hz, gap=gap):
        first, last = group[0], group[-1]
        strength = impulse / impulse_scale
        if plucked and surface_velocity is not None:
            # Recover the change in deflection while the finger holds the string.
            displacement = np.cumsum(surface_velocity[first : last + 2]) / hz
            excursion = np.ptp(np.r_[0, displacement])
            # Bridge pressure scales with the initial displacement of a released string.
            strength = excursion / 0.0025
        start = round((last + 1 if plucked else first) * RATE / hz)
        count = min(len(response), len(dry) - start)
        if count <= 0:
            continue
        block = response[:count]
        if closed is not None:
            ticks = start // (RATE // hz) + np.arange(count) // (RATE // hz)
            loss = np.cumsum(closed[np.minimum(ticks, len(closed) - 1)], dtype=float)
            block = block * np.exp(-33.0 / RATE * loss)
        # A finite contact duration rolls off the shortest bending waves.
        # The harder the strike, the shorter the contact. The strike radius also
        # changes the high-frequency participation on a drum or plate.
        brightness = 1.0
        if positions is not None and not voice.modes.string:
            center = voice.target if family == "kick" else voice.source
            delta = np.delete(positions[group[np.argmax(np.abs(force[group]))]] - center, voice.axis)
            brightness = 0.75 + 0.5 * min(np.linalg.norm(delta) / voice.size, 1)
        cutoff = min(21000.0, 14500.0 * max(strength, 0.003) ** 0.16 * brightness)
        pole = np.exp(-2 * np.pi * cutoff / RATE)
        # The grand's linear modal response scales with the measured hammer impulse.
        amplitude = strength if family == "grand" else strength**0.72
        dry[start : start + count] += pressure * amplitude * lfilter([1 - pole], [1, -pole], block)
    return dry
