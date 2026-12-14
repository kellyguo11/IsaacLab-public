# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Grade a frozen performance using Newton instrument excitations and recorded bow sound."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from acoustics import receive
from bowed_film import bow_source, measure
from performance_score import LANES, read_score, strike_parts
from posture import QUARTET
from scipy.io import wavfile
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation


def match_attacks(strokes, hits, voices):
    """Maximize the number of distinct, same-voice microphone arrivals within 120 ms."""
    pairs = []
    for voice in {s.voice for s in strokes}:
        expected = np.asarray([s.time for s in strokes if s.voice == voice])
        played = np.asarray([h["mic_arrival_s"] for h in hits if h["voice"] == voices[voice]])
        if len(played):
            distance = np.abs(expected[:, None] - played)
            rows, cols = linear_sum_assignment(np.where(distance <= 0.12, distance, 1.0 + len(strokes)))
            pairs.extend(
                (float(expected[i]), float(played[j]))
                for i, j in zip(rows, cols, strict=True)
                if distance[i, j] <= 0.12
            )
    return pairs


def review(take, midi, bows=None):
    r = json.loads((take / "performance.json").read_text())
    if r.get("solver_failure") or not r["completed_score"]:
        raise ValueError("Incomplete physics rollout")
    plan = json.loads((take / "controller.json").read_text())
    if plan.get("control_source") != "policy":
        raise ValueError("Only policy performances can be graded")
    notation, pedals, _ = read_score(midi)
    for role, windows in zip(("piano_sostenuto", "piano_sustain"), pedals, strict=True):
        recorded = plan["hands"][role].get("windows_s", [])
        if len(recorded) != len(windows) or not np.allclose(recorded, windows, rtol=0, atol=1e-6):
            raise ValueError(f"Different written pedal markings for {role}")
    authored = strike_parts(notation, bowed=bool(bows))
    for lane, strokes in zip(LANES, authored, strict=True):
        if bows and lane in QUARTET[:2]:
            continue
        recorded = plan["hands"][lane]["strokes"]
        if len(strokes) != len(recorded) or any(
            abs(a.time - b["time"]) > 1e-6 or a.voice != b["voice"] or abs(a.accent - b["accent"]) > 1e-6
            for a, b in zip(strokes, recorded, strict=True)
        ):
            raise ValueError(f"Different written score for {lane}")
    with np.load(take / "telemetry.npz") as z:
        names = z["voices"].tolist()
        grip = (z["stick_hand_contact_N"] > 0.01).mean(axis=0)
        dt = float(z["dt"])
        poses = z["stick_and_wrist_xyzw"]
        slips = []
        for side, local in enumerate(z["stick_grip_local_m"]):
            tool, palm = poses[:, side], poses[:, side + 2]
            tool_point = tool[:, :3] + Rotation.from_quat(tool[:, 3:]).apply(local)
            hand_point = palm[:, :3] + Rotation.from_quat(palm[:, 3:]).apply(local)
            slips.append(round(float(1000 * np.max(np.linalg.norm(tool_point - hand_point, axis=1))), 2))
        tread_down = z["pedal_down"]
        times = np.arange(len(tread_down)) * dt
        pedal_report = {}
        for i, windows in enumerate(pedals):
            if windows:
                requested = np.logical_or.reduce([(times >= a) & (times < b) for a, b in windows])
                measured = tread_down[:, i]
                pedal_report[("sostenuto", "sustain")[i]] = dict(
                    windows=len(windows),
                    pressed_fraction_during_mark=float(measured[requested].mean()) if requested.any() else None,
                    pressed_fraction_outside_mark=float(measured[~requested].mean()) if (~requested).any() else None,
                )
    kit = set(names[88:94])

    def owner(voice):
        if voice in kit:
            return "drums"
        return next((d for d in QUARTET if voice.startswith(d + "_")), "piano")

    results = {}
    arrivals = {}
    correct_arrivals = {}
    events = {}
    for desk in ("piano", "drums", *QUARTET):
        if bows and desk in QUARTET[:2]:
            continue
        expected = sum(len(v) for k, v in notation.items() if k.startswith(desk))
        hits = [h for h in r["attacks"] if owner(h["voice"]) == desk]
        strikes = [s for lane, part in zip(LANES, authored, strict=True) if lane.startswith(desk) for s in part]
        events[desk] = dict(
            written=[
                dict(voice=names[n.voice], onset_s=round(n.time, 6), velocity=round(n.accent, 4))
                for n in sorted(strikes, key=lambda n: n.time)
            ],
            heard=[
                dict(voice=h["voice"], audience_s=round(h["mic_arrival_s"], 6), rms_100ms=h["mic_rms_100ms"])
                for h in hits
            ],
        )
        pairs = match_attacks(strikes, hits, names)
        for start, actual in pairs:
            arrivals.setdefault(round(start, 5), {}).setdefault(desk, []).append(actual)
            correct_arrivals.setdefault(round(start, 5), {}).setdefault(desk, []).append(actual)
        errors = [1000 * abs(start - actual) for start, actual in pairs]
        results[desk] = dict(
            expected=expected,
            matched=len(pairs),
            missed=expected - len(pairs),
            extra=len(hits) - len(pairs),
            median_abs_onset_ms=round(float(np.median(errors)), 1) if errors else None,
        )
    output = dict(
        score_sha256=hashlib.sha256(midi.read_bytes()).hexdigest(),
        take=take.name,
        duration_s=r["duration_s"],
        physics_dt=dt,
        stick_contact_fraction=grip.tolist(),
        stick_max_grip_drift_mm=slips,
        instruments=results,
        piano_pedals=pedal_report,
        strike_dynamics=r.get("dynamics", {}),
        acoustic_events=events,
    )
    if bows:
        for desk in QUARTET[:2]:
            bow_plan = json.loads((bows / (desk + "-score.json")).read_text())
            if bow_plan.get("control_source") != "policy":
                raise ValueError(f"The {desk} recording must use a learned actor")
            notes = bow_plan["notes"]
            if len(notes) != len(notation[desk]) or not np.allclose(
                notes, [[n.start, n.end, n.pitch, n.velocity] for n in notation[desk]], rtol=0, atol=1e-6
            ):
                raise ValueError(f"Different written score for {desk}")
            rate, audio = wavfile.read(bows / (desk + ".wav"))
            with TemporaryDirectory() as work:
                wav = Path(work) / "microphone.wav"
                # The same two direct and reflected microphone paths used by the concert.
                mic = np.zeros((len(audio) + rate, 2), np.float32)
                source = bow_source(bows, desk, plan["fixture_frames"])
                receive(mic, audio, source, r["listener_xyz_m"])
                wavfile.write(wav, rate, mic)
                audit = measure(bows, desk, wav)
            measured_notes = audit["notes"]
            events[desk] = dict(
                notes=[
                    {
                        k: n[k]
                        for k in (
                            "start_s",
                            "end_s",
                            "midi",
                            "half_level_error_ms",
                            "measured_hz",
                            "pitch_error_cents",
                            "frames",
                            "in_tune_frames",
                        )
                    }
                    for n in measured_notes
                ]
            )
            for note in measured_notes:
                offset = note["half_level_error_ms"]
                if offset is not None:
                    start = note["start_s"]
                    arrivals.setdefault(round(start, 5), {}).setdefault(desk, []).append(start + offset / 1000)
                    cents = note["pitch_error_cents"]
                    if abs(offset) <= 120 and cents is not None and abs(cents) <= 50:
                        correct_arrivals.setdefault(round(start, 5), {}).setdefault(desk, []).append(
                            start + offset / 1000
                        )
            timing = [abs(n["half_level_error_ms"]) for n in measured_notes if n["half_level_error_ms"] is not None]
            pitched = [
                n for n in measured_notes if n["pitch_error_cents"] is not None and abs(n["pitch_error_cents"]) <= 50
            ]
            good = int(
                sum(n["half_level_error_ms"] is not None and abs(n["half_level_error_ms"]) <= 120 for n in pitched)
            )
            results[desk] = dict(
                expected=len(measured_notes),
                matched=good,
                missed=len(measured_notes) - good,
                extra=None,
                voiced_majority=sum(n["frames"] > 0 and n["voiced_frames"] > 0.5 * n["frames"] for n in measured_notes),
                in_tune_majority=sum(
                    n["frames"] > 0 and n["in_tune_frames"] > 0.5 * n["frames"] for n in measured_notes
                ),
                half_level_detected=len(timing),
                correct_pitch=len(pitched),
                hand_contact_fraction=audit["hand_contact"],
                max_frog_slip_mm=audit["peak_shift_mm"],
                median_abs_onset_ms=round(float(np.median(timing)), 1) if timing else None,
            )
    spreads = [1000 * np.ptp([np.median(a) for a in chord.values()]) for chord in arrivals.values() if len(chord) > 1]
    written = {}
    for lane, notes in notation.items():
        desk = "piano" if lane.startswith("piano") else "drums" if lane.startswith("drums") else lane
        for note in notes:
            group = written.setdefault(round(note.start, 5), {})
            group[desk] = group.get(desk, 0) + 1
    shared = {at: group for at, group in written.items() if len(group) > 1}
    complete = []
    spans = []
    for at, group in shared.items():
        played = correct_arrivals.get(at, {})
        if all(len(played.get(d, [])) == n for d, n in group.items()):
            complete.append(1000 * np.ptp([np.median(played[d]) for d in group]))
            spans.append(1000 * np.ptp([t for d in group for t in played[d]]))
    output["shared_attacks"] = dict(
        written_groups=len(shared),
        complete_correct_groups=len(complete),
        complete_within_50ms=int(np.count_nonzero(np.asarray(spans) <= 50)),
        complete_p90_all_arrivals_ms=round(float(np.percentile(spans, 90)), 1) if spans else None,
        complete_median_spread_ms=round(float(np.median(complete)), 1) if complete else None,
        complete_p90_spread_ms=round(float(np.percentile(complete, 90)), 1) if complete else None,
        detected_groups=len(spreads),
        median_spread_ms=round(float(np.median(spreads)), 1) if spreads else None,
        p90_spread_ms=round(float(np.percentile(spreads, 90)), 1) if spreads else None,
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    parser.add_argument("midi", type=Path)
    parser.add_argument("--bows", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(review(args.take, args.midi, args.bows), indent=2) + "\n")
