# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Listen to measured forces through damped stiff-string and circular-membrane modes."""

import math

import numpy as np
from resonance import transition
from scipy.io import wavfile
from scipy.signal import lfilter, resample_poly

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


def damped_velocity(force, hz, frequency, decay, mass, closed):
    """Carry position and velocity across felt contact transitions at the audio rate."""
    ratio = RATE // hz
    cuts = np.r_[0, np.flatnonzero(closed[1:] != closed[:-1]) + 1, len(force)]
    out = np.empty(len(force) * ratio)
    q, v = 0.0, 0.0
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        a, b, c, d, e, f = transition(frequency, decay + 33 * closed[lo], mass, RATE)
        u = np.r_[np.repeat(force[lo:hi], ratio), 0.0]
        denom = (1.0, -(a + d), a * d - b * c)
        vs, _ = lfilter((0.0, f, c * e - a * f), denom, u, zi=(v, c * q - a * v))
        qs, _ = lfilter((0.0, e, b * f - d * e), denom, u, zi=(q, b * v - d * q))
        out[lo * ratio : hi * ratio] = vs[:-1]
        q, v = qs[-1], vs[-1]
    return out


def sound(voice, force, contact_xyz, hz, closed=None):
    dry = np.zeros(len(force) * (RATE // hz))
    modes = voice.modes
    if modes.string:
        drive = modes.drive
    else:
        center = voice.target if voice.family == "kick" else voice.source
        radius = np.linalg.norm(np.delete(contact_xyz - center, voice.axis, axis=1), axis=1) / voice.size
        drive = modes.membrane_shape(np.clip(radius, 0.0, 1.0))
    for i, freq in enumerate(modes.frequency):
        if freq < RATE * 0.46:
            args = (force * drive[..., i], hz, freq, modes.decay[i], modes.mass[i])
            vel = velocity(*args) if closed is None else damped_velocity(*args, closed)
            dry += modes.radiation[i] * vel
    if modes.string and voice.family != "grand":
        body_hz = {"violin_1": 285, "violin_2": 274, "viola": 220, "cello": 98}[voice.family]
        dry = 0.20 * (
            dry + 40 * velocity(dry, RATE, body_hz, 38, 0.23) + 58 * velocity(dry, RATE, body_hz * 1.8, 55, 0.20)
        )
    elif modes.string:
        # One soundboard radiation gain for every course and dynamic in the concert mix.
        dry = 2.0 * (dry + 16 * velocity(dry, RATE, 195, 45, 0.35) + 28 * velocity(dry, RATE, 475, 72, 0.24))
    else:
        dry *= {"ride": 0.68, "hat": 1.35, "kick": 0.025, "snare": 0.10}.get(voice.family, 0.046)
    return dry


def snare_wires(surface_velocity, radius, hz):
    """Transfer batter-head motion through cavity air to the snare-side head and wires."""
    head_area = math.pi * radius**2
    effective_area = 0.12 * head_area
    depth = 0.16
    displacement = -np.cumsum(surface_velocity, dtype=float) / hz
    air_force = 1.2 * 343**2 * effective_area**2 / (head_area * depth) * displacement
    lower_velocity = velocity(air_force, hz, 214.0, 39.0, 0.009)
    lower_position = np.cumsum(lower_velocity) / RATE
    # Different strand adjustments leave 30–85 micrometers of gap at the snare bed.
    radiation = np.zeros_like(lower_position)
    for frequency, gap in zip((716, 913, 1223, 1637, 2153, 2837), (30, 41, 52, 63, 74, 85), strict=True):
        interference = np.maximum(lower_position - gap * 1e-6, 0)
        wire_force = 2.0e5 * interference**1.5
        radiation += velocity(wire_force, RATE, frequency, 80.0 + frequency * 0.027, 0.00030)
    # Each representative mode stands for three strands of an eighteen-wire set.
    return 3 * radiation


def receive(mix, dry, source, listener, source_hz=30):
    """Direct, stage-reflected and rear-wall paths to two microphones separated by 18 cm."""
    source = np.asarray(source)
    for side, offset in enumerate((-0.09, 0.09)):
        ear = np.asarray(listener) + [0, offset, 0]
        for location, reflection in (
            (source, 1.0),
            (source * [1, 1, -1], 0.31),
            (source * [-1, 1, 1] + [-2.60, 0, 0], 0.22),
        ):
            distance = np.linalg.norm(location - ear, axis=-1)
            if source.ndim == 2:
                # Invert each path's emission-to-arrival timeline at the microphone sample clock.
                emission = np.r_[-1, np.arange(len(source)) * RATE / source_hz, len(dry)]
                distances = np.r_[distance[0], distance, distance[-1]]
                arrival = emission + distances * RATE / 343
                samples = np.arange(len(dry))
                times = np.interp(samples, arrival, emission, left=-1)
                received = np.interp(times, np.r_[-1, samples], np.r_[0, dry], left=0, right=0)
                mix[:, side] += reflection * received / np.maximum(np.interp(times, emission, distances), 0.08)
                continue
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


def describe_touch(report, feedback, resolved, hz):
    """Associate raw sensor observations with measured attacks on each player's instrument."""
    roles = ("piano", "drums_left", "drums_right", "kick", "violin_1", "violin_2", "viola", "cello")[
        : feedback.shape[1]
    ]
    result = {role: {"strikes": 0, "with_resolved_touch": 0} for role in roles}
    for event in report["attacks"]:
        role = event.get("role")
        if role not in result:
            continue
        channel = roles.index(role)
        at = round(hz * event["time_s"])
        # The finger starts moving the key before hammer-string impact.
        window = slice(max(0, at - round(0.08 * hz)), min(len(feedback), at + round(0.07 * hz)))
        event["peak_touch_N"] = float(feedback[window, channel].max())
        result[role]["strikes"] += 1
        result[role]["with_resolved_touch"] += int(resolved[window, channel].any())
    report["tactile_coverage"] = result
    for name, comparison in report["dynamics"].items():
        hits = [e for e in report["attacks"] if e["voice"] == name and "peak_touch_N" in e]
        soft = [e["peak_touch_N"] for e in hits if e["score_accent"] < 0.42]
        strong = [e["peak_touch_N"] for e in hits if e["score_accent"] > 0.72]
        if soft and strong:
            comparison["median_peak_touch_N"] = [float(np.median(soft)), float(np.median(strong))]


def render(
    output,
    voices,
    forces,
    positions,
    hz,
    listener,
    parts,
    dampers,
    transmitted,
    surface_velocity=None,
    moving_sources=None,
):
    # Keep a fixed gain for every layout and allow the measured response to decay after the last tick.
    forces_tail = np.pad(transmitted, ((0, 2 * hz), (0, 0)))
    xyz = np.pad(positions, ((0, 2 * hz), (0, 0), (0, 0)))
    mix = np.zeros((len(forces_tail) * (RATE // hz), 2))
    hits = attacks(voices, np.abs(forces), hz)
    excerpts = {}
    for i, voice in enumerate(voices):
        if np.max(np.abs(forces[:, i])) > 1e-7:
            closed = np.pad(dampers[:, i], (0, 2 * hz), constant_values=True) if i < dampers.shape[1] else None
            if not voice.modes.string:
                # Preserve the last contact radius while the surface rings freely.
                active = np.abs(forces[:, i]) > 1e-8
                previous = np.maximum.accumulate(np.where(active, np.arange(len(active)), 0))
                xyz[: len(active), i] = positions[previous, i]
                xyz[: np.argmax(active), i] = voice.target if voice.family == "kick" else voice.source
                xyz[len(active) :, i] = xyz[len(active) - 1, i]
            dry = sound(voice, forces_tail[:, i], xyz[:, i], hz, closed)
            if not voice.modes.string and surface_velocity is not None:
                # Low-frequency pressure of the moving surface (compact baffled radiator).
                # Air density times effective radiating area times acceleration / (2 pi).
                velocity_trace = np.pad(surface_velocity[:, i].astype(float), (0, 2 * hz))
                if voice.family == "snare":
                    dry += snare_wires(velocity_trace, voice.size, hz)
                acceleration = np.diff(velocity_trace, prepend=0) * hz
                dry += (1.20 * 0.12 * voice.size**2 / 2) * resample_poly(acceleration, RATE // hz, 1)
            stereo = np.zeros_like(mix)
            # Fixed recorder gain preserves contrasts between seats, voices and takes.
            radiation_source = (moving_sources or {}).get(voice.name, voice.source)
            receive(stereo, 0.32 * dry, radiation_source, listener)
            mix += stereo
            for hit in (h for h in hits if h["voice"] == voice.name):
                center = radiation_source
                if np.ndim(center) == 2:
                    center = center[min(round(hit["time_s"] * 30), len(center) - 1)]
                delay = np.linalg.norm(np.asarray(listener) - center) / 343
                j = round((hit["time_s"] + delay) * RATE)
                if voice.name in ("E4", "snare", "hi_hat", "kick"):
                    excerpts[voice.name, hit["time_s"]] = stereo[max(0, j - RATE // 50) : j + RATE // 3].copy()
                hit["mic_rms_100ms"] = (
                    float(np.sqrt(np.mean(stereo[j : j + RATE // 10] ** 2))) if j < len(stereo) else 0.0
                )
    peak = np.abs(mix).max()
    # Floating-point WAV preserves linear gain even for a near-field microphone.
    wavfile.write(output / "jingle-bells.wav", RATE, mix.astype(np.float32))
    used = set()
    results = {}
    for role, part in zip(
        ("piano", "drums_left", "drums_right", "kick", "violin_1", "violin_2", "viola", "cello"), parts, strict=True
    ):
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
                hits[hit]["score_accent"] = s.accent
                hits[hit]["role"] = role
                used.add(hit)
                errors.append(error)
        results[role] = {
            "matched": len(errors),
            "expected": len(expected),
            "max_onset_error_ms": round(1000 * max(errors), 2) if errors else None,
        }
    contrasts = {}
    comparison = []
    cursor = 0
    for name in ("E4", "snare", "hi_hat", "kick"):
        events = [h for h in hits if h["voice"] == name and "score_accent" in h]
        soft = [h for h in events if h["score_accent"] < 0.42]
        loud = [h for h in events if h["score_accent"] > 0.72]
        if soft and loud:
            rms = [float(np.median([h["mic_rms_100ms"] for h in group])) for group in (soft, loud)]
            impulses = [float(np.median([h["impulse_Ns"] for h in group])) for group in (soft, loud)]
            contrasts[name] = dict(
                soft_strikes=len(soft),
                strong_strikes=len(loud),
                median_impulse_Ns=impulses,
                median_mic_rms=rms,
                strong_minus_soft_dB=20 * math.log10(max(rms[1], 1e-15) / max(rms[0], 1e-15)),
            )
            pair_starts = []
            for group, level in zip((soft, loud), rms, strict=True):
                sample = min(group, key=lambda h: abs(h["mic_rms_100ms"] - level))
                clip = excerpts[name, sample["time_s"]]
                fade = min(RATE // 150, len(clip) // 2)
                if fade:
                    clip[:fade] *= np.linspace(0, 1, fade)[:, None]
                    clip[-fade:] *= np.linspace(1, 0, fade)[:, None]
                pair_starts.append(cursor / RATE)
                gap = np.zeros((RATE // 4, 2))
                comparison.extend([clip, gap])
                cursor += len(clip) + len(gap)
            contrasts[name]["comparison_starts_s"] = pair_starts
    if comparison:
        wavfile.write(output / "soft-and-strong.wav", RATE, np.concatenate(comparison).astype(np.float32))
    return dict(
        score=results, extra_attacks=len(hits) - len(used), audio_peak=float(peak), attacks=hits, dynamics=contrasts
    )


def describe_pedals(active, latched, key_open, toe_force, hz):
    """Measure hinge crossings, captured dampers and toe loads from the take."""
    result = {}
    for i, name in enumerate(("sostenuto", "sustain")):
        crossings = np.flatnonzero(np.diff(np.r_[False, active[:, i], False]))
        phrases = []
        for start, end in crossings.reshape(-1, 2):
            held = latched[start] if i == 0 else np.ones(key_open.shape[1], dtype=bool)
            # Count time holding a released *played* key, even for all-damper sustain.
            played = np.logical_or.accumulate(key_open[start:end], axis=0)
            unkeyed = (held & played & ~key_open[start:end]).any(axis=1)
            phrases.append(
                dict(
                    start_s=float(start / hz),
                    end_s=float(end / hz),
                    captured_midi=(np.flatnonzero(held) + 21).tolist() if i == 0 else [],
                    seconds_holding_released_keys=float(unkeyed.sum() / hz),
                    peak_toe_N=float(toe_force[start:end, i].max()),
                )
            )
        result[name] = phrases
    return result


def pedal_comparison(output, voices, excitation, xyz, closed, key_open, phrases, listener, hz):
    """Replay the same measured hammer loads through keyed-only and performed damper states."""
    clips, entries = [], []
    cursor = 0
    for name in ("sostenuto", "sustain"):
        eligible = [p for p in phrases[name] if p["seconds_holding_released_keys"] > 0.3]
        if not eligible:
            continue
        phrase = eligible[0]
        start = max(0, round((phrase["start_s"] - 0.18) * hz))
        end = min(len(closed), round((phrase["end_s"] + 0.18) * hz))
        sources = np.flatnonzero(np.any(np.abs(excitation[start:end, : closed.shape[1]]) > 1e-7, axis=0))
        if not len(sources):
            continue
        pair = []
        for dampers in (~key_open, closed):
            mix = np.zeros(((end - start) * (RATE // hz), 2))
            for i in sources:
                dry = sound(voices[i], excitation[start:end, i], xyz[start:end, i], hz, dampers[start:end, i])
                receive(mix, 0.32 * dry, voices[i].source, listener)
            fade = min(RATE // 100, len(mix) // 2)
            if fade:
                mix[:fade] *= np.linspace(0, 1, fade)[:, None]
                mix[-fade:] *= np.linspace(1, 0, fade)[:, None]
            pair.append(mix)
        entry = dict(pedal=name, concert_start_s=start / hz, concert_end_s=end / hz, clip_starts_s=[])
        for mix in pair:
            entry["clip_starts_s"].append(cursor / RATE)
            gap = np.zeros((RATE // 3, 2))
            clips.extend((mix, gap))
            cursor += len(mix) + len(gap)
        entries.append(entry)
    path = output / "piano-pedals.wav"
    if clips:
        wavfile.write(path, RATE, np.concatenate(clips).astype(np.float32))
    else:
        path.unlink(missing_ok=True)
    return entries
