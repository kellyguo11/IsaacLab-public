# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Assemble two Newton violin section takes with the four accompanying concert players."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from acoustics import receive
from scipy.io import wavfile
from scipy.signal import butter, correlate, find_peaks, sosfilt, windows
from scipy.spatial.transform import Rotation
from violin_scene import AXES, CROWN, ORIGIN, Y, dress_fingerboard
from violin_string import RATE, radiate

DESKS = ("violin_1", "violin_2")
# One static balance for the harmony section in the audience mix. The room
# paths, dynamic range, bow sound and sample times are preserved.
VIOLIN_SECTION_TRIM_DB = -9.0


def fundamental(frame):
    """Estimate periodicity independently of the written pitch, from 80 Hz to 1.1 kHz."""
    x = frame.astype(float) - frame.mean()
    x *= windows.tukey(len(x), 0.12)
    energy = np.r_[0.0, np.cumsum(x * x)]
    if energy[-1] < 1e-18:
        return None
    lags = np.arange(RATE // 1100 - 1, RATE // 80 + 2)
    covariance = correlate(x, x, mode="full", method="fft")[len(x) - 1 + lags]
    norm = np.sqrt(energy[len(x) - lags] * (energy[-1] - energy[lags]))
    similarity = covariance / np.maximum(norm, 1e-18)
    peaks = find_peaks(similarity)[0]
    if not len(peaks):
        return None
    # Prefer the first strong repeat. Counting periods twice would report an octave low.
    strong = peaks[similarity[peaks] >= max(0.70, 0.92 * similarity[peaks].max())]
    if not len(strong):
        return None
    k = strong[0]
    a, b, c = similarity[k - 1 : k + 2]
    return RATE / (lags[k] + 0.5 * (a - c) / (a - 2 * b + c))


def attack_error(times, rms, start, threshold):
    """Locate a rise from the preceding rest that lasts at least three 5 ms bins."""
    active = rms >= threshold
    crossings = np.flatnonzero(~active[:-3] & active[1:-2] & active[2:-1] & active[3:]) + 1
    if len(crossings):
        return round(1000 * (times[crossings[0]] - start), 1)
    return None


def measure(take, desk, microphone):
    """Measure attacks and periodic pitch in the isolated audience recording of each stroke."""
    score = json.loads((take / f"{desk}-score.json").read_text())
    with np.load(take / f"{desk}.npz") as data:
        obs = data["telemetry"]
        hand = data["bow_and_hand"]
        contacts = data["hand_contact_N"]
    rate, audio = wavfile.read(microphone)
    if rate != RATE:
        raise ValueError(f"Unexpected microphone rate {rate}")
    audio = sosfilt(butter(3, [120, 5500], fs=RATE, btype="bandpass", output="sos"), audio.mean(axis=1))
    hop = RATE // 200
    rms = np.sqrt(np.mean(audio[: len(audio) // hop * hop].reshape(-1, hop) ** 2, axis=1))
    times = (np.arange(len(rms)) + 0.5) * hop / RATE

    notes = []
    previous_end = 0.0
    for start, end, midi, _ in score["notes"]:
        span_s = end - start
        core = obs[(obs[:, 0] >= start + min(0.10, 0.25 * span_s)) & (obs[:, 0] < end - min(0.04, 0.15 * span_s))]
        stroke = obs[(obs[:, 0] >= start) & (obs[:, 0] < end)]
        margin = min(0.10, 0.25 * span_s)
        interior = rms[(times > start + margin) & (times < end - margin)]
        level = np.percentile(interior, 90) if len(interior) else 0.0
        gate = max(1e-8, 0.15 * level)
        # Search from the intervening rest. A decaying previous note must fall below
        # threshold before its successor can register a fresh attack.
        span = np.flatnonzero((times >= max(start - 0.30, (previous_end + start) / 2)) & (times < end))
        previous_end = end

        frequencies = []
        centers = np.arange(start + 0.03, end - 0.03, 0.02)
        for center in centers:
            if rms[int(center * RATE / hop)] >= gate:
                i = round(center * RATE)
                hz = fundamental(audio[i - 1440 : i + 1440])
                if hz is not None:
                    frequencies.append(hz)
        target = 440 * 2 ** ((midi - 69) / 12)
        cents = 1200 * np.log2(np.asarray(frequencies) / target)
        notes.append(
            dict(
                start_s=start,
                end_s=end,
                midi=midi,
                onset_error_ms=attack_error(times[span], rms[span], start, gate),
                half_level_error_ms=attack_error(times[span], rms[span], start, max(1e-8, 0.5 * level)),
                measured_hz=float(np.median(frequencies)) if frequencies else None,
                pitch_error_cents=round(float(np.median(cents)), 1) if frequencies else None,
                frames=len(centers),
                voiced_frames=len(frequencies),
                in_tune_frames=int((abs(cents) <= 50).sum()),
                median_stop_mm=round(1000 * float(np.median(stroke[:, 5])), 2) if len(stroke) else None,
                min_adjacent_clearance_mm=round(1000 * float(np.min(stroke[:, 13])), 3) if len(stroke) else None,
                hair_contact=float(np.mean(core[:, 9] > 0.01)) if len(core) else None,
                median_speed_m_s=float(np.median(core[:, 11])) if len(core) else None,
            )
        )
    return dict(
        notes=notes,
        physics_steps=len(contacts),
        hand_contact=float(np.mean(contacts > 0.01)),
        peak_shift_mm=float(1000 * np.max(np.linalg.norm(hand[:, :3] - hand[:, 3:6], axis=1))),
    )


def photograph_desks(section, stage, motion, geometry, assets):
    """Register the measured poses at each pelvis and the wire at its measured 49 points."""
    extras = []
    sources = {}
    names = stage["bodies"]
    for desk in DESKS:
        score = json.loads((section / f"{desk}-score.json").read_text())
        with np.load(section / f"{desk}-poses.npz") as take:
            local = take["world_xyzw"]
            index = {name: i for i, name in enumerate(take["names"])}
        with np.load(section / f"{desk}.npz") as take:
            wire = take["string_xyz_m"]
        if len(local) != len(motion) or len(wire) != len(motion):
            raise ValueError(f"{desk} and the concert have different camera clocks.")
        ids = {n.rsplit("/", 1)[-1]: i for i, n in enumerate(names) if n.startswith(desk + "/")}
        translation = motion[0, ids["pelvis"], :3] - local[0, index["pelvis"], :3]
        local[:, :, :3] += translation
        for name, i in ids.items():
            if name in index:
                motion[:, i] = local[:, index[name]]
            elif name == "instrument_case" or name.startswith("wire_"):
                motion[:, i] = motion[0, i]
            elif any(s["body"] == i for s in stage["shapes"]):
                raise ValueError(f"Missing measured {desk} link {name}.")
        origin = ORIGIN + translation
        case = ids["instrument_case"]
        motion[:, case] = np.r_[origin, Rotation.from_matrix(AXES).as_quat()]
        sources[desk] = origin
        n = len(names)
        names.append(f"{desk}/free_bow")
        extras.append(local[:, index["study_bow"]])
        stage["shapes"].extend(dict(s, body=n) for s in score["bow"])
        for s in list(stage["shapes"]):
            if s["body"] != case:
                continue
            if s["label"] == f"{desk}_fingerboard":
                key = s["mesh"] + "_v"
                v = assets[key].copy()
                dress_fingerboard(v)
                geometry[key] = v
            if "speaking_string" not in s["label"]:
                continue
            if "_62_" in s["label"]:
                stage["shapes"].remove(s)
                continue
            s.pop("vibrating_voice", None)
            y = float(assets[s["mesh"] + "_v"][:, 1].mean())
            s["pose"][2] += (Y**2 - y**2) / (2 * CROWN)
        # Each cylinder spans two recorded material points of the vibrating D string.
        ends = wire @ AXES.T + origin
        delta = np.diff(ends, axis=1)
        length = np.linalg.norm(delta, axis=-1)
        axis = delta / length[:, :, None]
        quat = np.stack([-axis[:, :, 1], axis[:, :, 0], np.zeros_like(length), 1 + axis[:, :, 2]], axis=-1)
        quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
        segments = np.concatenate([(ends[:, 1:] + ends[:, :-1]) / 2, quat], axis=-1)
        for i in range(segments.shape[1]):
            idx = len(names)
            names.append(f"{desk}/string_sample_{i}")
            extras.append(segments[:, i])
            stage["shapes"].append(
                dict(
                    body=idx,
                    kind="CYLINDER",
                    label=f"{desk}_bowed_D",
                    color=[0.76, 0.77, 0.8],
                    scale=[0.00043, float(np.median(length[:, i])) / 2, 0],
                    pose=[0, 0, 0, 0, 0, 0, 1],
                )
            )
    return np.concatenate([motion, np.stack(extras, axis=1)], axis=1), sources


def bow_source(section, desk, fixtures):
    """Register a section microphone source from its measured initial pelvis transform."""
    with np.load(section / (desk + "-poses.npz")) as poses:
        pelvis = poses["world_xyzw"][0, poses["names"].tolist().index("pelvis"), :3]
    return ORIGIN + np.asarray(fixtures[desk]["pelvis_world_xyzw"][:3]) - pelvis


def mix_ensemble(accompaniment, section, output, report, sources):
    """Use the same recorder gain, listener and reflected paths as the accompaniment."""
    sr, original = wavfile.read(accompaniment / "jingle-bells.wav", mmap=True)
    mix = np.zeros(original.shape, np.float32)
    if sr != RATE:
        raise ValueError("The accompaniment and violin clocks differ.")
    stems = sorted((accompaniment / "stems").glob("*.wav"))
    total = np.zeros_like(mix)
    for stem in stems:
        stem_rate, signal = wavfile.read(stem, mmap=True)
        if stem_rate != RATE or signal.shape != mix.shape:
            raise ValueError(f"{stem} has a different clock or channel layout.")
        total += signal
        if stem.stem not in DESKS:
            mix += signal
    if not np.allclose(total, original, rtol=1e-5, atol=3e-7):
        raise ValueError("Accompaniment stems do not reconstruct the recorded microphone signal.")
    for desk in DESKS:
        score = json.loads((section / f"{desk}-score.json").read_text())
        if score["bpm"] != report["tempo_bpm"]:
            raise ValueError("The section was recorded at a different tempo.")
        with np.load(section / f"{desk}.npz") as recording:
            dry = radiate(recording["bridge_N"], chamber_body=True)
        stereo = np.zeros_like(mix)
        receive(stereo, 0.32 * dry, sources[desk], report["listener_xyz_m"])
        stereo *= 10 ** (VIOLIN_SECTION_TRIM_DB / 20)
        mix += stereo
        wavfile.write(output / f"{desk}-stereo.wav", RATE, stereo)
    wavfile.write(output / "jingle-bells.wav", RATE, mix)
    return float(np.abs(mix).max())


def assemble(accompaniment, section, output, *, audio_only=False):
    output.mkdir(exist_ok=True, parents=True)
    if output.resolve() in (accompaniment.resolve(), section.resolve()):
        raise ValueError("Choose a separate output directory for the assembled stage.")
    report = json.loads((accompaniment / "performance.json").read_text())
    if not report["completed_score"]:
        raise ValueError("The accompaniment ended before the last bar.")
    if audio_only:
        fixtures = json.loads((accompaniment / "controller.json").read_text())["fixture_frames"]
        sources = {desk: bow_source(section, desk, fixtures) for desk in DESKS}
    else:
        stage = json.loads((accompaniment / "stage.json").read_text())
        with np.load(accompaniment / "body-poses.npz") as recording, np.load(accompaniment / "geometry.npz") as assets:
            poses = dict(recording)
            geom = dict(assets)
            poses["world_xyzw"], sources = photograph_desks(section, stage, poses["world_xyzw"], geom, assets)
        np.savez_compressed(output / "body-poses.npz", **poses)
        np.savez_compressed(output / "geometry.npz", **geom)
        (output / "stage.json").write_text(json.dumps(stage))
        for name in ("surface-motion.npz", "telemetry.npz"):
            shutil.copyfile(accompaniment / name, output / name)
    peak = mix_ensemble(accompaniment, section, output, report, sources)
    reviews = {desk: measure(section, desk, output / f"{desk}-stereo.wav") for desk in DESKS}
    plan = (
        json.loads((accompaniment / "controller.json").read_text())
        if report.get("score_file", "").endswith(".mid")
        else None
    )
    printed_score = (
        dict(
            score_file=report["score_file"],
            tempo_map=report["tempo_map"],
            piano_notation=plan["hands"]["piano_right"]["strokes"],
        )
        if plan
        else {}
    )
    percussion = {p: report["score"][p] for p in ("drums_left", "drums_right", "kick")}
    (output / "performance.json").write_text(
        json.dumps(
            dict(
                **printed_score,
                audio_peak=peak,
                duration_s=report["duration_s"],
                tempo_bpm=report["tempo_bpm"],
                listener_xyz_m=report["listener_xyz_m"],
                recording="Newton section takes",
                violin_section_trim_db=VIOLIN_SECTION_TRIM_DB,
                percussion=percussion,
                bowed_parts=reviews,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accompaniment", type=Path)
    parser.add_argument("section", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--audio-only", action="store_true", help="Mix a complete performance without a stage capture.")
    args = parser.parse_args()
    assemble(args.accompaniment, args.section, args.output, audio_only=args.audio_only)
