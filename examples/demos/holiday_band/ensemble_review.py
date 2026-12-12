# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compare audible violin attacks with piano, drum and bass attacks on the same written beat."""

import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from bowed_film import DESKS, RATE, measure
from scipy.io import wavfile


def microphone_attacks(accompaniment, performance):
    """Locate transient growth in the accompaniment stems near each measured physical strike."""
    groups = {}
    for event in performance["attacks"]:
        role = event.get("role")
        if role not in ("piano", "drums_left", "drums_right", "cello", "kick") or "beat_time_s" not in event:
            continue
        stem = {"piano": "grand", "cello": "cello"}.get(role, event["voice"])
        groups.setdefault(stem, []).append(event)
    beats = {}
    for stem, events in groups.items():
        rate, stereo = wavfile.read(accompaniment / "stems" / f"{stem}.wav", mmap=True)
        if rate != RATE:
            raise ValueError(f"Unexpected microphone rate for {stem}: {rate}")
        mono = stereo.mean(axis=1, dtype=float)
        window, hop = 768, 96
        taper = np.hanning(window)
        bins = np.fft.rfftfreq(window, 1 / rate)
        audible = (bins >= 45) & (bins <= 9000)
        for event in events:
            # A 90 ms search around the contact-derived arrival keeps another
            # strike or a previous note's decay from being assigned to this beat.
            center = round(event["mic_arrival_s"] * rate)
            offsets = np.arange(-round(0.045 * rate), round(0.045 * rate), hop)
            indices = center + offsets
            frames = mono[indices[:, None] + np.arange(window) - window // 2]
            spectrum = np.abs(np.fft.rfft(frames * taper))[:, audible]
            growth = np.maximum(0.0, spectrum[3:] - spectrum[:-3]).sum(axis=1)
            if growth.max() == 0:
                continue
            at = indices[3 + growth.argmax()] / rate
            beats.setdefault(round(event["beat_time_s"], 6), {})[stem] = round(at, 6)
    return beats


def evaluate(section, stage, accompaniment, references, downbeat, bar_duration):
    notes = []
    grand = wavfile.read(accompaniment / "stems" / "grand.wav", mmap=True)[1]
    duet = np.zeros(grand.shape, np.float32)
    for desk in DESKS:
        microphone = stage / f"{desk}-stereo.wav"
        review = measure(section, desk, microphone)
        duet += wavfile.read(microphone, mmap=True)[1]
        for note in review["notes"]:
            cue = note["start_s"]
            refs = references.get(round(cue, 6), {})
            error = note["half_level_error_ms"]
            arrival = cue + error / 1000 if error is not None else None
            notes.append(
                dict(
                    desk=desk,
                    bar=1 + int(np.floor((cue - downbeat) / bar_duration + 1e-6)),
                    cue_s=round(cue, 6),
                    midi=note["midi"],
                    half_level_s=round(arrival, 6) if arrival is not None else None,
                    accompaniment_s=refs,
                    violin_minus_ms={
                        stem: round(1000 * (arrival - t), 1) for stem, t in refs.items() if arrival is not None
                    },
                )
            )
    by_half = {}
    for half, subset in (
        ("bars_1_8", [n for n in notes if n["bar"] <= 8]),
        ("bars_9_16", [n for n in notes if n["bar"] > 8]),
    ):
        piano = [abs(n["violin_minus_ms"]["grand"]) for n in subset if "grand" in n["violin_minus_ms"]]
        ensemble = []
        bow_arrivals = {}
        for n in subset:
            if n["half_level_s"] is not None:
                bow_arrivals.setdefault(n["cue_s"], []).append(n["half_level_s"])
            e = n["violin_minus_ms"]
            if e:
                # Give the kit one vote even when two surfaces strike together.
                kit = [v for stem, v in e.items() if stem not in ("grand", "cello")]
                players = [e[stem] for stem in ("grand", "cello") if stem in e]
                if kit:
                    players.append(np.median(kit))
                ensemble.append(abs(np.median(players)))
        bow_gaps = [1000 * abs(t[0] - t[1]) for t in bow_arrivals.values() if len(t) == 2]
        start = downbeat if half == "bars_1_8" else downbeat + 8 * bar_duration
        frames = slice(round(RATE * start), round(RATE * (start + 8 * bar_duration)))
        by_half[half] = dict(
            violin_pair_to_piano_rms_db=round(
                float(10 * np.log10(np.mean(duet[frames] ** 2) / np.mean(grand[frames] ** 2))), 2
            ),
            written=len(subset),
            detected=sum(n["half_level_s"] is not None for n in subset),
            distinct_cues=len({n["cue_s"] for n in subset}),
            cues_shared_by_bows=len(subset) - len({n["cue_s"] for n in subset}),
            measured_bow_pairs=len(bow_gaps),
            median_abs_bow_pair_ms=round(float(np.median(bow_gaps)), 1) if bow_gaps else None,
            with_piano=len(piano),
            median_abs_piano_ms=round(float(np.median(piano)), 1) if piano else None,
            p90_abs_piano_ms=round(float(np.percentile(piano, 90)), 1) if piano else None,
            median_abs_ensemble_ms=round(float(np.median(ensemble)), 1) if ensemble else None,
            p90_abs_ensemble_ms=round(float(np.percentile(ensemble, 90)), 1) if ensemble else None,
        )
    return dict(summary=by_half, notes=notes)


def compare(accompaniment, previous_section, previous_stage, revised_section, revised_stage):
    performance = json.loads((accompaniment / "performance.json").read_text())
    references = microphone_attacks(accompaniment, performance)
    downbeat = min(references)
    bar_duration = 4 * 60 / performance["tempo_bpm"]
    report = {
        "measurement": (
            "The violin threshold is 50% of the stroke level for 15 ms. For piano, kit and cello, "
            "the strongest spectral rise within 45 ms of the contact-derived microphone arrival marks the attack. "
            "Comparisons use shared written beats. The ensemble reference is the median of piano, cello and kit "
            "arrivals, with one vote per player present. Summary errors are absolute. Per-note errors are signed."
        )
    }
    for name, section, stage in (
        ("previous", previous_section, previous_stage),
        ("revised", revised_section, revised_stage),
    ):
        report[name] = evaluate(section, stage, accompaniment, references, downbeat, bar_duration)
    return report


def opening_comparison(previous_stage, revised_stage, output):
    """Put the first eight bars of both full mixes on one playback gain."""
    meta = json.loads((revised_stage / "performance.json").read_text())
    # Include the original count-in, and cut at the start of the next refrain.
    first = min(n["start_s"] for desk in DESKS for n in meta["bowed_parts"][desk]["notes"])
    end = round(RATE * (first + 32 * 60 / meta["tempo_bpm"]))
    excerpts = []
    for stage in (previous_stage, revised_stage):
        rate, audio = wavfile.read(stage / "jingle-bells.wav", mmap=True)
        if rate != RATE or len(audio) < end or audio.ndim != 2 or audio.shape[1] != 2:
            raise ValueError(f"Unexpected full mix duration, rate or channels in {stage}")
        clip = audio[:end].astype(float)
        fade = round(0.012 * rate)
        clip[-fade:] *= np.linspace(1.0, 0.0, fade)[:, None]
        excerpts.append(clip)
    comparison = np.concatenate((excerpts[0], np.zeros((RATE, 2)), excerpts[1]))
    pcm = np.rint(comparison * (0.92 * 32767 / np.max(np.abs(comparison)))).astype("<i2")
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-y",
            "-f",
            "s16le",
            "-ar",
            str(RATE),
            "-ac",
            "2",
            "-i",
            "-",
            "-c:a",
            "flac",
            str(output),
        ],
        input=pcm.tobytes(),
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accompaniment", type=Path)
    parser.add_argument("previous_section", type=Path)
    parser.add_argument("previous_stage", type=Path)
    parser.add_argument("revised_section", type=Path)
    parser.add_argument("revised_stage", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--opening-comparison", type=Path, help="Write a lossless full-band A/B of bars 1–8.")
    args = parser.parse_args()
    report = compare(
        args.accompaniment, args.previous_section, args.previous_stage, args.revised_section, args.revised_stage
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.opening_comparison:
        opening_comparison(args.previous_stage, args.revised_stage, args.opening_comparison)
