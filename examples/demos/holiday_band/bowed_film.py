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
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation
from violin_scene import AXES, CROWN, ORIGIN, Y, dress_fingerboard
from violin_string import RATE, radiate

DESKS = ("violin_1", "violin_2")


def measure(take, desk):
    score = json.loads((take / f"{desk}-score.json").read_text())
    with np.load(take / f"{desk}.npz") as data:
        audio = radiate(data["bridge_N"], chamber_body=True)
        obs = data["telemetry"]
        hand = data["bow_and_hand"]
        contacts = data["hand_contact_N"]
    notes = []
    for start, end, midi, _ in score["notes"]:
        core = obs[(obs[:, 0] >= start + 0.10) & (obs[:, 0] < end - 0.04)]
        frequencies = []
        for center in np.linspace(start + 0.15, end - 0.12, 5):
            i = round(center * RATE)
            x = audio[i - 1920 : i + 1920].astype(float)
            x -= x.mean()
            spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=16384))
            freqs = np.fft.rfftfreq(16384, 1 / RATE)
            peaks = find_peaks(spectrum, height=max(1e-8, 0.012 * spectrum.max()))[0]
            # A violin's third harmonic can be stronger than its fundamental. Require a
            # low-frequency spectral line and corroboration from its upper partials.
            candidates = peaks[(freqs[peaks] >= 255) & (freqs[peaks] <= 465)]
            if len(candidates):
                evidence = [
                    sum(np.max(spectrum[abs(freqs - h * freqs[k]) < 12]) for h in (1, 2, 3, 4)) for k in candidates
                ]
                k = candidates[np.argmax(evidence)]
                a, b, c = np.log(np.maximum(spectrum[k - 1 : k + 2], 1e-15))
                frequencies.append((k + 0.5 * (a - c) / (a - 2 * b + c)) * RATE / 16384)
        hz = float(np.median(frequencies)) if frequencies else None
        notes.append(
            dict(
                start_s=start,
                midi=midi,
                measured_hz=hz,
                pitch_error_cents=(round(1200 * np.log2(hz / (440 * 2 ** ((midi - 69) / 12))), 1) if hz else None),
                hair_contact=float(np.mean(core[:, 9] > 0.01)),
                median_speed_m_s=float(np.median(core[:, 11])),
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


def mix_ensemble(accompaniment, section, output, report, sources):
    """Use the same recorder gain, listener and reflected paths as the accompaniment."""
    sr, original = wavfile.read(accompaniment / "jingle-bells.wav", mmap=True)
    mix = np.zeros(original.shape, np.float32)
    if sr != RATE:
        raise ValueError("The accompaniment and violin clocks differ.")
    stems = sorted((accompaniment / "stems").glob("*.wav"))
    required = {"grand", "hi_hat", "snare", "kick", "viola", "cello"}
    if report["drum_part"] == "fills":
        required.update(("ride", "rack_tom", "floor_tom"))
    missing = required.difference(stem.stem for stem in stems)
    if missing:
        raise ValueError(f"Missing accompaniment stems: {sorted(missing)}")
    for stem in stems:
        if stem.stem not in DESKS:
            stem_rate, signal = wavfile.read(stem, mmap=True)
            if stem_rate != RATE or signal.shape != mix.shape:
                raise ValueError(f"{stem} has a different clock or channel layout.")
            mix += signal
    for desk in DESKS:
        score = json.loads((section / f"{desk}-score.json").read_text())
        if score["bpm"] != report["tempo_bpm"]:
            raise ValueError("The section was recorded at a different tempo.")
        with np.load(section / f"{desk}.npz") as recording:
            dry = radiate(recording["bridge_N"], chamber_body=True)
        stereo = np.zeros_like(mix)
        receive(stereo, 0.32 * dry, sources[desk], report["listener_xyz_m"])
        mix += stereo
        wavfile.write(output / f"{desk}-stereo.wav", RATE, stereo)
    wavfile.write(output / "jingle-bells.wav", RATE, mix)
    return float(np.abs(mix).max())


def assemble(accompaniment, section, output):
    output.mkdir(exist_ok=True, parents=True)
    if output.resolve() in (accompaniment.resolve(), section.resolve()):
        raise ValueError("Choose a separate output directory for the assembled stage.")
    report = json.loads((accompaniment / "performance.json").read_text())
    if not report["completed_score"]:
        raise ValueError("The accompaniment ended before the last bar.")
    reviews = {desk: measure(section, desk) for desk in DESKS}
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
    percussion = {p: report["score"][p] for p in ("drums_left", "drums_right", "kick")}
    (output / "performance.json").write_text(
        json.dumps(
            dict(
                audio_peak=peak,
                duration_s=report["duration_s"],
                tempo_bpm=report["tempo_bpm"],
                listener_xyz_m=report["listener_xyz_m"],
                recording="Newton section takes",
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
    args = parser.parse_args()
    assemble(args.accompaniment, args.section, args.output)
