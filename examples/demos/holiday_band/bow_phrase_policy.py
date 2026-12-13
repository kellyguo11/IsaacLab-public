# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Learn bow excursions and their timing with the previous stroke's endpoint as motor memory."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from violin_scene import BOW_AXIS, BRIDGE, HAIR_GAP, NORMAL, Y, world


def duration_features(length):
    return np.r_[1.0, np.exp(-0.5 * ((length - np.linspace(0.14, 1.24, 15)) / 0.10) ** 2)]


def demonstration(notes, duration):
    from bow_servo import Cartesian
    from concert_bows import BowPart

    part = BowPart("violin_1", 112, nominal_timing=True, score=(notes, duration))
    _, right = part.paths(Cartesian())
    t, positions = zip(*right, strict=True)
    delta = np.asarray(positions) - [BRIDGE - 0.044, Y, 0]
    cues = np.column_stack((t, delta @ BOW_AXIS, delta @ NORMAL - HAIR_GAP))
    strokes = cues[3:-2].reshape(len(notes), -1, 3)
    return cues[:3], strokes, cues[-2:]


def pressure_features(notes, times):
    starts, ends, _, accents = np.asarray(notes).T
    idx = np.clip(np.searchsorted(starts, times, side="right") - 1, 0, len(starts) - 1)
    nxt = np.minimum(idx + 1, len(starts) - 1)
    return np.column_stack(
        (
            times - starts[idx],
            times - ends[idx],
            times - starts[nxt],
            accents[idx],
            accents[nxt],
            times - starts[0],
            times - ends[-1],
        )
    )


def pressure_model(examples):
    from concert_bows import BowPart
    from sklearn.tree import DecisionTreeRegressor

    features, labels = [], []
    for notes, duration in examples:
        part = BowPart("violin_1", 112, nominal_timing=True, score=(notes, duration))
        t = np.arange(0, duration, 0.01)
        features.append(pressure_features(notes, t))
        labels.extend(part.loads(tick)[1] for tick in t)
    tree = DecisionTreeRegressor(max_depth=16, min_samples_leaf=3, random_state=901)
    tree.fit(np.vstack(features), labels)
    fit = tree.tree_
    return np.column_stack((fit.children_left, fit.children_right, fit.feature, fit.threshold, fit.value.ravel()))


def bow_pressure(notes, times, tree):
    inputs = pressure_features(notes, times)
    indices = np.zeros(len(inputs), dtype=int)
    while (active := tree[indices, 0] >= 0).any():
        left, right, feature, threshold, _ = tree[indices[active]].T
        indices[active] = np.where(inputs[active, feature.astype(int)] <= threshold, left, right)
    return tree[indices, -1]


def train(initial, takes, output):
    output.mkdir(exist_ok=True, parents=True)
    for desk in ("violin_1", "violin_2"):
        rng = np.random.default_rng(901)
        examples = []
        for take in takes:
            notes = json.loads((take / (desk + "-score.json")).read_text())["notes"]
            examples.append((notes, notes[-1][1] + 1.0))
        for _ in range(96):
            notes = []
            t = 0.8
            for _ in range(24):
                length = rng.uniform(0.16, 1.2)
                notes.append((t, t + length, int(rng.choice([62, 64, 65, 67])), rng.uniform(0.10, 0.95)))
                t += length + rng.uniform(0.22, 0.55)
            examples.append((notes, t + 0.6))
        training = [(notes, *demonstration(notes, duration)) for notes, duration in examples]
        all_travel = np.concatenate([stroke[:, :, 1].ravel() for _, _, stroke, _ in training])
        low, high = all_travel.min(), all_travel.max()
        parameters = {"phrase_range": np.array([low, high]), "force_tree": pressure_model(examples)}
        for direction in range(3):
            origins = []
            timing = []
            velocity = []
            heights = []
            phases = []
            travel_shapes = []
            for notes, _, strokes, _ in training:
                for idx, (note, stroke) in enumerate(zip(notes, strokes, strict=True)):
                    role = 2 if idx == 0 else idx % 2
                    if role != direction:
                        continue
                    start, end, _, accent = note
                    start_t, start_y, _ = stroke[0]
                    end_t, end_y, _ = stroke[-1]
                    origins.append(duration_features(end - start))
                    timing.append(start_t - start)
                    heights.append(stroke[:, 2])
                    phases.append((stroke[:, 0] - start_t) / (end_t - start_t))
                    if abs(end_y - start_y) > 1e-6:
                        travel_shapes.append((stroke[:, 1] - start_y) / (end_y - start_y))
                    if low + 1e-5 < end_y < high - 1e-5:
                        velocity.append((accent, (end_y - start_y) / (end_t - start_t)))
            velocity = np.asarray(velocity)
            parameters[f"phrase_time_{direction}"] = np.linalg.lstsq(origins, timing, rcond=1e-6)[0]
            parameters[f"phrase_speed_{direction}"] = np.linalg.lstsq(
                np.column_stack((np.ones(len(velocity)), velocity[:, 0])), velocity[:, 1], rcond=None
            )[0]
            parameters[f"phrase_curve_{direction}"] = np.column_stack(
                (np.mean(phases, axis=0), np.mean(travel_shapes, axis=0), np.mean(heights, axis=0))
            )
        notes, prefix, _, tail = training[0]
        parameters["phrase_setup"] = prefix.copy()
        parameters["phrase_setup"][1:, 0] -= notes[0][0]
        parameters["phrase_release"] = np.array([tail[0, 0] - notes[-1][1], tail[0, 2]])
        with np.load(initial / (desk + "-bow.npz")) as data:
            actor = dict(data)
        np.savez_compressed(output / (desk + "-bow.npz"), **actor, **parameters)


def plan(player, notes, duration, actor):
    """Infer knot times, positions and heights, then solve only the arm's inverse kinematics."""
    notes = np.asarray(notes, dtype=float).copy()
    notes[:-1, 1] = np.minimum(notes[:-1, 1], notes[1:, 0])
    if (notes[:, 1] - notes[:, 0] < 2e-5).any():
        raise ValueError("Bow note duration is too short to resolve consecutive stroke endpoints.")
    prefix = actor["phrase_setup"].copy()
    prefix[1:, 0] += notes[0][0]
    knots = list(prefix)
    travel = prefix[-1, 1]
    for i, (start, end, _, accent) in enumerate(notes):
        role = 2 if i == 0 else i % 2
        offset = duration_features(end - start) @ actor[f"phrase_time_{role}"]
        draw = np.clip(start + offset, knots[-1][0] + 1e-5, end - 1e-6)
        speed = np.array([1.0, accent]) @ actor[f"phrase_speed_{role}"]
        finish = np.clip(travel + speed * (end - draw), *actor["phrase_range"])
        phase, fraction, height = actor[f"phrase_curve_{role}"].T
        knots.extend(np.column_stack((draw + phase * (end - draw), travel + fraction * (finish - travel), height)))
        travel = finish
    release, height = actor["phrase_release"]
    knots.extend([(min(notes[-1][1] + release, duration - 1e-5), travel, height), (duration, travel, height)])
    seed = player.rest.copy()
    targets = []
    for _, along, normal in knots:
        xyz = np.array([BRIDGE - 0.044, Y, 0.0]) + along * BOW_AXIS + (normal + HAIR_GAP) * NORMAL
        seed = player.solve("right", world(xyz), seed)
        targets.append(seed.copy())
    return PchipInterpolator(np.asarray(knots)[:, 0], np.stack(targets), axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("takes", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train(args.initial, args.takes, args.output)
