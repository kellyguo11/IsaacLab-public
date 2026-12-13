# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Score-conditioned joint policies and offline advantage-weighted training on Newton performances."""

import argparse
import json
from pathlib import Path

import numpy as np
from performance_score import LANES
from posture import QUARTET
from scipy.linalg import solve

DESKS = ("piano", "drums", *QUARTET)
GROUPS = {"piano": (0,), "drums": (1, 2, 3), **{s: (4 + i,) for i, s in enumerate(QUARTET)}}
CENTERS = np.arange(-0.39, 0.231, 0.012)


def score_features(strokes, vocabulary, times, motor_lag=None):
    """Encode neighbouring note tokens, accents and relative times on a conductor clock."""
    onset = np.array([s.time for s in strokes])
    if not len(onset):
        return np.zeros((len(times), len(vocabulary) * (2 * len(CENTERS) + 6)), np.float32)
    pitches = np.array([s.voice for s in strokes])
    if not set(pitches) <= set(vocabulary):
        raise ValueError(f"Untrained instrument voices {sorted(set(pitches) - set(vocabulary))}")
    if motor_lag is not None:
        gaps = np.diff(onset)
        limit = 0.4 * np.minimum(np.r_[np.inf, gaps], np.r_[gaps, np.inf])
        onset = onset + np.clip(motor_lag[np.searchsorted(vocabulary, pitches)], -limit, limit)
    velocity = np.array([s.accent for s in strokes])
    future = np.searchsorted(onset, times, side="right")
    past = np.maximum(future - 1, 0)
    future = np.minimum(future, len(onset) - 1)
    fraction = np.clip((times - onset[past]) / np.maximum(onset[future] - onset[past], 1e-5), 0, 1)
    mix = fraction * fraction * (3 - 2 * fraction)
    x = np.zeros((len(times), len(vocabulary), 2 * len(CENTERS) + 6), np.float32)
    rows = np.arange(len(times))
    for indices, weight in [(past, 1 - mix), (future, mix)]:
        voice = np.searchsorted(vocabulary, pitches[indices])
        phase = times - onset[indices]
        kernel = np.exp(-0.5 * ((phase[:, None] - CENTERS) / 0.012) ** 2)
        # At either end the same note appears in both slots.
        active = 0.5 + (past != future) * 0.5
        x[rows, voice, : len(CENTERS)] += kernel * active[:, None]
        x[rows, voice, len(CENTERS) : 2 * len(CENTERS)] += kernel * ((velocity[indices] - 0.65) * active)[:, None]
        x[rows, voice, -6] += weight
        x[rows, voice, -5] += weight * (velocity[indices] - 0.65)
        x[rows, voice, -4:] += weight[:, None] * np.exp(-0.5 * ((fraction[:, None] - [0.2, 0.4, 0.6, 0.8]) / 0.15) ** 2)
    return x.reshape(len(times), -1)


def sensor_features(force):
    return np.log1p(np.clip(force, 0, 100))[:, None]


def fit(x, y, w, penalty):
    matrix = x.T @ (w[:, None] * x)
    matrix.flat[:: len(matrix) + 1] += penalty
    return solve(matrix, x.T @ (w[:, None] * y), assume_a="pos")


def take_data(path, all_contacts=False):
    from score import Stroke

    plan = json.loads((path / "controller.json").read_text())
    report = json.loads((path / "performance.json").read_text())
    with np.load(path / "telemetry.npz") as z:
        stride = round(1 / float(z["dt"]) / plan["control_hz"])
        targets = z["commanded_rad"][::stride]
        grip = z["stick_finger_command_rad"]
        grip_load = z["stick_hand_contact_N"]
        forces = np.column_stack(
            (z["index_feedback_force_N"], z["mallet_feedback_N"], z["beater_feedback_N"], z["pick_feedback_N"])
        )
        # The action sees peak force from the preceding control interval only.
        sensed = np.vstack(
            (np.zeros((1, 8)), forces[: (len(targets) - 1) * stride].reshape(len(targets) - 1, stride, 8).max(axis=1))
        )
        times = np.arange(len(targets)) / plan["control_hz"]
        voices = z["voices"].tolist()
    result = []
    offset = 0
    for i, lane in enumerate(LANES):
        hand = plan["hands"][lane]
        strokes = [Stroke(**s) for s in hand["strokes"]]
        width = len(hand["joints"])
        y = targets[:, offset : offset + width]
        offset += width
        if i in (1, 2):
            y = np.column_stack((y, grip[:, 20 * (i - 1) : 20 * i]))
        # Score a note by unique measured physical excitation of the correct voice.
        # Attribute unmatched physical attacks to their closest written note within this effector.
        onset = np.array([s.time for s in strokes])
        if not len(onset):
            result.append((strokes, times, sensed[:, i], y, np.zeros(len(times)), hand["joints"]))
            continue
        slot = np.argmin(np.abs(times[:, None] - onset[None, :]), axis=1)
        notes = np.full(len(strokes), -1.0)
        relevant = {voices[s.voice] for s in strokes}
        if all_contacts and i >= 4:
            relevant.update(voice for voice in voices if voice.startswith(lane + "_"))
        if all_contacts and i == 0:
            relevant.update(voices[:88])
        role = ("piano", "drums_left", "drums_right", "kick", *QUARTET)[i]
        for h in report["attacks"]:
            if h["voice"] not in relevant:
                continue
            if h.get("role") == role:
                j = np.argmin(np.abs(onset - h["beat_time_s"]))
                notes[j] = np.exp(-abs(h["mic_arrival_s"] - onset[j]) / 0.050)
        for h in report["attacks"]:
            if h["voice"] in relevant and "role" not in h:
                notes[np.argmin(np.abs(onset - h["mic_arrival_s"]))] -= 0.5
        reward = notes[slot]
        if i in (1, 2):
            reward = reward - 1.0 * (grip_load[::stride, i - 1] <= 0.01)
        result.append((strokes, times, sensed[:, i], y, reward, hand["joints"]))
    return result


PEDALS = ("piano_sostenuto", "piano_sustain")


def pedal_features(windows, times):
    """Encode pedal down/up tokens around each ankle command on the conductor clock."""
    scales = np.arange(-0.12, 0.20, 0.015)
    features = np.zeros((len(times), 2 * len(scales) + 2))
    features[:, 0] = 1
    for start, end in windows:
        features[:, 1] += (times >= start) & (times < end)
        for edge, event in enumerate((start, end)):
            phase = times - event
            active = abs(phase) < 0.30
            block = slice(2 + edge * len(scales), 2 + (edge + 1) * len(scales))
            features[active, block] += np.exp(-0.5 * ((phase[active, None] - scales) / 0.017) ** 2)
    return features


def train_pedals(paths):
    """Learn score-conditioned ankle commands from recorded targets and loaded tread travel."""
    samples = [[], []]
    for path in paths:
        plan = json.loads((path / "controller.json").read_text())
        if not all("windows_s" in plan["hands"][name] for name in PEDALS):
            continue
        with np.load(path / "telemetry.npz") as data:
            stride = round(1 / float(data["dt"]) / plan["control_hz"])
            commands = data["commanded_rad"][::stride, -2:]
            down = data["pedal_down"][::stride]
        times = np.arange(len(commands)) / plan["control_hz"]
        for i, name in enumerate(PEDALS):
            windows = plan["hands"][name]["windows_s"]
            x = pedal_features(windows, times)
            samples[i].append((x, commands[:, i : i + 1], np.where(x[:, 1] == down[:, i], 1.0, 0.35)))
    params = {}
    for i, records in enumerate(samples):
        if not records:
            continue
        x, y, w = [np.concatenate(column) for column in zip(*records, strict=True)]
        if np.any(x[:, 1]):
            params[f"pedal_{i}"] = fit(x, y, w, 0.001).ravel()
    return params


def motor_timing(paths):
    """Estimate typical time from the written onset to the sound produced by each physical voice."""
    residuals = {}
    for path in paths:
        with np.load(path / "telemetry.npz") as data:
            names = data["voices"].tolist()
        for hit in json.loads((path / "performance.json").read_text())["attacks"]:
            if "beat_time_s" in hit:
                residuals.setdefault(names.index(hit["voice"]), []).append(hit["mic_arrival_s"] - hit["beat_time_s"])
    # Shrink sparse estimates and preserve room for physical variation between performances.
    return {voice: -0.8 * np.median(errors) * len(errors) / (len(errors) + 2) for voice, errors in residuals.items()}


def train(paths, destination, grips=None, grasp_blend=0.25, opening=0.15, acoustic_feedback=False):
    """Fit a value baseline and regress actions weighted by empirical note advantages."""
    data = [take_data(p, acoustic_feedback) for p in paths]
    timing = motor_timing(paths) if acoustic_feedback else {}
    destination.mkdir(parents=True, exist_ok=True)
    for role, indices in GROUPS.items():
        blob = {}
        for i in indices:
            records = [take[i] for take in data]
            vocabulary = np.unique([s.voice for strokes, *_ in records for s in strokes])
            if acoustic_feedback:
                blob[f"{i}_lag"] = np.array([timing.get(v, 0.0) for v in vocabulary])
            batches = []
            for strokes, t, f, y, r, _ in records:
                x = score_features(strokes, vocabulary, t)
                batches.append((np.column_stack((x, sensor_features(f))), y, r))
            x, y, returns = [np.concatenate(col).astype(float) for col in zip(*batches, strict=True)]
            home = y[0].copy()
            center = np.median(y, axis=0)
            baseline = fit(x, returns[:, None], np.ones(len(x)), 2.0).ravel()
            weight = np.exp(np.clip((returns - x @ baseline) / 0.5, -3, 3))
            coeff = fit(x, y - center, weight, 0.015)
            blob.update(
                {
                    f"{i}_{key}": value
                    for key, value in dict(
                        vocab=vocabulary,
                        coeff=coeff.astype(np.float32),
                        center=center,
                        home=home,
                        low=y.min(axis=0) - 0.01,
                        high=y.max(axis=0) + 0.01,
                        joints=records[0][-1],
                    ).items()
                }
            )
        if role == "piano":
            blob.update(train_pedals(paths))
        if role == "drums" and grips:
            for i, side in [(1, "left"), (2, "right")]:
                searched = np.array(json.loads((grips / f"stick-{side}.json").read_text())["finger_rad"])
                demonstrated = blob[f"{i}_center"][-20:]
                blob[f"{i}_grasp"] = demonstrated + grasp_blend * (searched - demonstrated)
                blob[f"{i}_opening"] = opening
        np.savez_compressed(destination / (role + ".npz"), **blob)


class Players:
    """Six independent frozen actors. Only score features can be prepared ahead of playback."""

    def __init__(self, directory, parts, duration, rate, pedals=((), ())):
        self.lanes = {}
        self.ankles = {}
        times = np.arange(int(np.ceil(duration * rate)) + 1) / rate
        for role, indices in GROUPS.items():
            with np.load(directory / (role + ".npz"), allow_pickle=False) as blob:
                if role == "piano":
                    for i, windows in enumerate(pedals):
                        if windows:
                            key = f"pedal_{i}"
                            if key not in blob:
                                raise ValueError(f"Missing trained ankle policy for {PEDALS[i]}")
                            self.ankles[i] = pedal_features(windows, times) @ blob[key]
                for i in indices:
                    p = {key.removeprefix(f"{i}_"): blob[key] for key in blob if key.startswith(f"{i}_")}
                    p["score"] = score_features(parts[i], p["vocab"], times, p.get("lag"))
                    self.lanes[i] = p

    def home(self, i, names):
        if list(names) != self.lanes[i]["joints"].tolist():
            raise ValueError(f"Joint order differs from the trained {LANES[i]} actor")
        return self.lanes[i]["home"]

    def command(self, i, tick, force):
        p = self.lanes[i]
        if p["score"][tick].any():
            q = p["center"] + p["score"][tick] @ p["coeff"][:-1] + np.log1p(np.clip(force, 0, 100)) * p["coeff"][-1]
            q = np.clip(q, p["low"], p["high"])
        else:
            q = p["home"].copy()
        if "grasp" in p:
            q[-20:] = p["grasp"]
        return q


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("takes", nargs="+", type=Path)
    parser.add_argument("--grasp-blend", type=float, default=0.25)
    parser.add_argument("--opening", type=float, default=0.15)
    parser.add_argument(
        "--acoustic-feedback",
        action="store_true",
        help="Learn per-voice timing and penalize contact with unscored strings or keys.",
    )
    parser.add_argument("--grips", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    train(args.takes, args.output, args.grips, args.grasp_blend, args.opening, args.acoustic_feedback)
