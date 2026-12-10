# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Listen to measured forces through damped stiff-string and circular-membrane modes."""

import math

import numpy as np
from radiation import RATE, render_voice
from scipy.io import wavfile

DYNAMIC_VOICES = ("E4", "snare", "hi_hat", "kick", "violin_1_76", "violin_2_55", "viola_48", "cello_36")


def dynamic_groups(events):
    """Group strokes by the ensemble phrase marking, before individual part and beat accents."""
    soft, strong = [], []
    for event in events:
        marking = event.get("written_dynamic", event["score_accent"])
        if marking < 0.42:
            soft.append(event)
        elif marking > 0.72:
            strong.append(event)
    return soft, strong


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
                onset = group[-1] + 1 if voice.modes.string and voice.family != "grand" else group[0]
                hits.append(
                    dict(
                        voice=voice.name,
                        time_s=group[0].item() / hz,
                        emission_time_s=float(onset) / hz,
                        impulse_Ns=impulse,
                    )
                )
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
        soft, strong = dynamic_groups(hits)
        if soft and strong:
            comparison["median_peak_touch_N"] = [
                float(np.median([e["peak_touch_N"] for e in g])) for g in (soft, strong)
            ]


def ensemble_timing(events):
    """Measure how tightly the audience hears attacks intended for the same beat."""
    groups = {}
    for event in events:
        if "beat_time_s" in event:
            groups.setdefault(round(event["beat_time_s"], 6), []).append(event)
    spread = []
    errors = []
    for beat, chord in groups.items():
        arrivals = [e["mic_arrival_s"] for e in chord]
        errors.extend(1000 * (np.asarray(arrivals) - beat))
        if len(chord) > 1:
            spread.append(1000 * np.ptp(arrivals))
    return dict(
        shared_beats=len(spread),
        median_shared_spread_ms=float(np.median(spread)) if spread else None,
        p90_shared_spread_ms=float(np.percentile(spread, 90)) if spread else None,
        median_abs_audible_error_ms=float(np.median(np.abs(errors))) if errors else None,
        p90_abs_audible_error_ms=float(np.percentile(np.abs(errors), 90)) if errors else None,
    )


def render(
    output,
    voices,
    forces,
    positions,
    hz,
    listener,
    parts,
    dampers,
    surface_velocity=None,
    moving_sources=None,
):
    # Keep a fixed gain for every layout and allow the measured response to decay after the last tick.
    mix = np.zeros(((len(forces) + 2 * hz) * (RATE // hz), 2))
    hits = attacks(voices, np.abs(forces), hz)
    excerpts = {}
    stems = {}
    for i, voice in enumerate(voices):
        if np.max(np.abs(forces[:, i])) > 1e-7:
            closed = np.pad(dampers[:, i], (0, 2 * hz), constant_values=True) if i < dampers.shape[1] else None
            impact = np.pad(forces[:, i], (0, 2 * hz))
            surface = np.pad(surface_velocity[:, i], (0, 2 * hz)) if surface_velocity is not None else None
            dry = render_voice(voice, impact, hz, closed, surface_velocity=surface, positions=positions[:, i])
            stereo = np.zeros_like(mix)
            # Fixed recorder gain preserves contrasts between seats, voices and takes.
            radiation_source = (moving_sources or {}).get(voice.name, voice.source)
            receive(stereo, 0.32 * dry, radiation_source, listener)
            mix += stereo
            instrument = voice.family if voice.modes.string else voice.name
            if instrument not in stems:
                stems[instrument] = np.zeros_like(mix, dtype=np.float32)
            stems[instrument] += stereo
            for hit in (h for h in hits if h["voice"] == voice.name):
                center = radiation_source
                if np.ndim(center) == 2:
                    center = center[min(round(hit["emission_time_s"] * 30), len(center) - 1)]
                delay = np.linalg.norm(np.asarray(listener) - center) / 343
                hit["mic_arrival_s"] = hit["emission_time_s"] + delay
                j = round(hit["mic_arrival_s"] * RATE)
                if voice.name in DYNAMIC_VOICES:
                    excerpts[voice.name, hit["time_s"]] = stereo[max(0, j - RATE // 50) : j + RATE // 3].copy()
                hit["mic_rms_100ms"] = (
                    float(np.sqrt(np.mean(stereo[j : j + RATE // 10] ** 2))) if j < len(stereo) else 0.0
                )
    stem_dir = output / "stems"
    stem_dir.mkdir(exist_ok=True)
    for instrument, stem in stems.items():
        wavfile.write(stem_dir / (instrument + ".wav"), RATE, stem)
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
                (abs(h["emission_time_s"] - s.time), j)
                for j, h in enumerate(hits)
                if h["voice"] == voices[s.voice].name and j not in used and abs(h["emission_time_s"] - s.time) <= 0.12
            ]
            if candidates:
                error, hit = min(candidates)
                hits[hit]["score_accent"] = s.accent
                hits[hit]["written_dynamic"] = s.written_dynamic if s.written_dynamic is not None else s.accent
                hits[hit]["role"] = role
                hits[hit]["beat_time_s"] = s.time
                hits[hit]["audible_error_ms"] = 1000 * (hits[hit]["mic_arrival_s"] - s.time)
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
    for name in DYNAMIC_VOICES:
        events = [h for h in hits if h["voice"] == name and "written_dynamic" in h]
        soft, loud = dynamic_groups(events)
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
        score=results,
        extra_attacks=len(hits) - len(used),
        audio_peak=float(peak),
        attacks=hits,
        dynamics=contrasts,
        ensemble_timing=ensemble_timing(hits),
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


def pedal_comparison(output, voices, excitation, closed, key_open, phrases, listener, hz):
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
                dry = render_voice(voices[i], excitation[start:end, i], hz, dampers[start:end, i])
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
