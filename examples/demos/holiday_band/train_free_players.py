# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Optimize six instrument-space policies from randomized scores and measured Newton attacks."""

import argparse
import hashlib
import io
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import mido
import numpy as np
from free_players import DESKS, FAMILY, OWNERS
from performance_score import read_score, strike_parts
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

# Task-space exploration limits in metres, seconds, and (for the kick and pedals) radians.
PITCHES = [[60, 62, 64, 65, 67], [42, 48], [38, 45, 51], [36], [62, 69, 76], [55, 69], [48, 55], [36, 43]]
BOUNDS = [
    [[0.015, 0.044], [-0.021, -0.004], [-0.10, 0.03], [0.031, 0.085], [-0.003, 0.003], [-0.003, 0.003]],
    [[0.025, 0.080], [-0.014, 0.005], [-0.12, 0.04], [0.04, 0.10], [-0.006, 0.006], [-0.004, 0.004]],
    [[-0.62, -0.38], [0.04, 0.24], [-0.08, 0.10], [0.04, 0.11], [0, 0], [0, 0]],
    [[0.015, 0.046], [-0.011, 0.003], [-0.14, 0.03], [0.035, 0.095], [-0.010, 0.007], [-0.013, 0.013]],
]
GROUP = [0, 1, 1, 2, 3, 3, 3, 3]
PEDAL_LIMITS = np.array([[-0.61, -0.39], [-0.32, -0.10], [-0.14, 0.03]])


def exercise(path, rng, count):
    """Balance every physical voice in each batch without using a recital arrangement."""
    midi = mido.MidiFile(ticks_per_beat=480)
    starts = np.r_[0, np.cumsum(rng.choice([340, 450, 550, 680], count - 1))]
    for i, pitches in enumerate(PITCHES):
        track = midi.add_track(OWNERS[i])
        ch = [0, 9, 9, 9, 1, 2, 3, 4][i]
        choices = np.concatenate([rng.permutation(pitches) for _ in range(count)])[:count]
        prev = 0
        for j, pitch in enumerate(choices):
            tick = int(starts[j]) + (int(rng.integers(0, 65)) if i and j % 2 else 0)
            track.append(
                mido.Message(
                    "note_on", channel=ch, note=int(pitch), velocity=int(rng.integers(38, 119)), time=tick - prev
                )
            )
            track.append(mido.Message("note_off", channel=ch, note=int(pitch), velocity=0, time=160))
            prev = tick + 160
    pedal = midi.add_track("pedals")
    for i in range(2):
        pedal.append(mido.Message("control_change", control=[64, 66][i], value=127, time=400))
        pedal.append(mido.Message("control_change", control=[64, 66][i], value=0, time=650))
    stream = io.BytesIO()
    midi.save(file=stream)
    payload = stream.getvalue()
    if path.exists() and path.read_bytes() != payload:
        raise ValueError(f"Existing exercise differs from these training settings: {path}")
    path.write_bytes(payload)


def save(directory, actors, *, immutable=False):
    directory.mkdir(parents=True, exist_ok=True)
    for desk, data in actors.items():
        path = directory / (desk + ".npz")
        if immutable and path.exists():
            with np.load(path, allow_pickle=False) as previous:
                if set(previous) != set(data) or any(not np.array_equal(previous[k], v) for k, v in data.items()):
                    raise ValueError(f"Stored rollout used different actions: {path}")
        else:
            np.savez(path, **data)


def shared_entrances(parts, attacks, voices):
    """Collect per-desk arrivals on common written beats for the ensemble timing reward."""
    heard = defaultdict(list)
    for hit in attacks:
        heard[hit["voice"]].append(hit["mic_arrival_s"])
    groups = defaultdict(lambda: defaultdict(list))
    for desk, part in zip(OWNERS, parts, strict=True):
        for note in part:
            errors = np.asarray(heard[voices[note.voice]]) - note.time
            if len(errors) and min(abs(errors)) < 0.22:
                groups[round(note.time, 6)][desk].append(float(errors[np.argmin(abs(errors))]))
    return groups


def handover_errors(telemetry):
    """Measure radial displacement of each grip point on the independent tool from its palm."""
    poses = telemetry["stick_and_wrist_xyzw"]
    result = []
    for side, grip in enumerate(telemetry["stick_grip_local_m"]):
        tool, palm = poses[:, side], poses[:, side + 2]
        a = tool[:, :3] + Rotation.from_quat(tool[:, 3:]).apply(grip)
        b = palm[:, :3] + Rotation.from_quat(palm[:, 3:]).apply(grip)
        result.append(np.linalg.norm(a - b, axis=1))
    return np.stack(result)


def train(args):
    rng = np.random.default_rng(args.seed)
    actors = {desk: dict(family=FAMILY, seed=args.seed) for desk in DESKS}
    data = []
    for i, kind in [(1, "stick-left"), (2, "stick-right")]:
        grip = json.loads((args.grips / (kind + ".json")).read_text())
        if grip["search_initialization"] != "joint limits" or grip["opening_fraction"] != 1:
            raise ValueError("A demonstration-free grasp is required")
        actors["drums"][f"grip_{i}"] = grip["finger_rad"]
        actors["drums"][f"grip_initial_{i}"] = grip.get("initial_fraction", 0.0)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    history = []
    pedal = np.tile(PEDAL_LIMITS.mean(axis=1), (2, 1))
    pedal_best = np.full(2, -np.inf)
    for gen in range(args.generations):
        run = root / f"round-{gen:02}"
        run.mkdir(exist_ok=args.resume)
        mid = run / "exercise.mid"
        exercise(mid, rng, args.notes)
        notation, windows, _ = read_score(mid)
        parts = strike_parts(notation)
        if not data:
            for i, notes in enumerate(parts):
                voices = sorted({n.voice for n in notes})
                if len(voices) != len(PITCHES[i]):
                    raise ValueError("Include every voice at least once in each exercise")
                limits = np.array(BOUNDS[GROUP[i]])
                if i in (1, 2) and args.track_sticks:
                    limits = np.vstack([limits, [0.01, 0.12]])
                if i >= 4 and args.tactile_release:
                    limits = np.vstack([limits, [0.016, 0.14]])
                mean = np.tile(limits.mean(axis=1), (len(voices), 1))
                if args.parent:
                    with np.load(args.parent / (OWNERS[i] + ".npz"), allow_pickle=False) as parent:
                        if (
                            str(parent.get("family")) != FAMILY
                            or f"explore_{i}" in parent
                            or parent[f"voices_{i}"].tolist() != voices
                        ):
                            raise ValueError("A compatible frozen demonstration-free parent is required")
                        previous = parent[f"params_{i}"]
                        columns = min(mean.shape[1], previous.shape[1])
                        mean[:, :columns] = np.clip(previous[:, :columns], *limits[:columns].T)
                data.append((voices, limits, mean, {}))
        samples = []
        for i, (voices, limits, mean, pool) in enumerate(data):
            a = actors[OWNERS[i]]
            params = []
            for j, note in enumerate(parts[i]):
                center = mean[voices.index(note.voice)]
                width = (limits[:, 1] - limits[:, 0]) * (
                    0.36 if gen == 0 or note.voice not in pool else max(0.085, 0.31 / (1 + gen * 0.3))
                )
                candidate = rng.uniform(*limits.T) if not gen and not args.parent else rng.normal(center, width)
                params.append(np.clip(candidate, *limits.T))
            a[f"voices_{i}"] = voices
            a[f"params_{i}"] = mean.copy()
            a[f"explore_{i}"] = np.stack(params)
            samples.append(np.stack(params))
        probe = np.clip(rng.normal(pedal, np.ptp(PEDAL_LIMITS, axis=1) * 0.24), *PEDAL_LIMITS.T)
        actors["piano"]["pedals"] = probe
        save(run / "actors", actors, immutable=True)
        take = run / "newton"
        if not (args.resume and (take / "performance.json").is_file()):
            with (run / "newton.log").open("w") as log:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(Path(__file__).with_name("play.py")),
                        "--learning-rollout",
                        "--viz",
                        "none",
                        "--midi",
                        str(mid),
                        "--policies",
                        str(run / "actors"),
                        "--output",
                        str(take),
                        "--device",
                        args.device,
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if result.returncode and not (take / "performance.json").is_file():
                raise RuntimeError(f"Rollout failed during setup. See {run}")
        report = json.loads((take / "performance.json").read_text())
        terminal = report["duration_s"] if report.get("solver_failure") else np.inf
        with np.load(take / "telemetry.npz") as z:
            names = z["voices"].tolist()
            drift = handover_errors(z) if args.track_sticks else None
            time = np.arange(len(z["pedal_down"])) * float(z["dt"])
            for p, marks in enumerate(windows):
                wanted = np.logical_or.reduce([(time >= a) & (time < b) for a, b in marks])
                down = z["pedal_down"][:, p]
                if not wanted.any() or not (~wanted).any():
                    continue
                reward = down[wanted].mean() - down[~wanted].mean()
                if reward > pedal_best[p]:
                    pedal_best[p], pedal[p] = reward, probe[p]
        shared = shared_entrances(parts, report["attacks"], names)
        grade = []
        for i, (voices, limits, mean, pool) in enumerate(data):
            strokes = parts[i]
            matched = extra = 0
            for v in voices:
                rows = [j for j, s in enumerate(strokes) if s.voice == v and s.time + 0.24 < terminal]
                hits = np.array([a["mic_arrival_s"] for a in report["attacks"] if a["voice"] == names[v]])
                extra += len(hits)
                if not rows or not len(hits):
                    continue
                error = hits[None, :] - np.array([strokes[j].time for j in rows])[:, None]
                rr, cc = linear_sum_assignment(np.minimum(abs(error), 0.29))
                for r, c in zip(rr, cc, strict=True):
                    lag = error[r, c]
                    if abs(lag) > 0.27:
                        continue
                    matched += int(abs(lag) <= 0.12)
                    extra -= int(abs(lag) <= 0.12)
                    collisions = (abs(error[r]) < 0.24).sum() - 1
                    neighbor = [
                        a
                        for a in report["attacks"]
                        if (
                            a["voice"] in names[94 + (i - 4) * 4 : 98 + (i - 4) * 4]
                            if i >= 4
                            else a["voice"] in [names[vv] for vv in voices]
                        )
                        and a["voice"] != names[v]
                        and abs(a["mic_arrival_s"] - strokes[rows[r]].time) < 0.24
                    ]
                    event = next(
                        a for a in report["attacks"] if a["voice"] == names[v] and a["mic_arrival_s"] == hits[c]
                    )
                    score = (
                        1
                        - 1.5 * abs(lag)
                        - 0.45 * (collisions + len(neighbor))
                        - 0.05 * max(0, np.log(max(0.001, event["impulse_Ns"])))
                    )
                    if i in (1, 2) and drift is not None:
                        start = strokes[rows[r]].time
                        window = drift[
                            i - 1, max(0, int((start - 0.16) * 30)) : min(drift.shape[1], int((start + 0.28) * 30) + 1)
                        ]
                        if len(window):
                            score -= min(3.0, float(np.maximum(0, window - 0.015).max()) / 0.025)
                        score -= 0.40 * np.log1p(event["impulse_Ns"] / 0.12)
                    partners = shared[round(strokes[rows[r]].time, 6)]
                    ensemble = [np.median(offsets) for desk, offsets in partners.items() if desk != OWNERS[i]]
                    if ensemble:
                        score += 0.35 * np.exp(-abs(lag - np.median(ensemble)) / 0.055)
                    target = samples[i][rows[r]].copy()
                    target[2] = np.clip(target[2] - 0.85 * lag, *limits[2])
                    if i >= 4 and neighbor:
                        # Infer a lateral correction from which adjacent bridge actually sounded.
                        foreign = np.asarray([names.index(a["voice"]) - v for a in neighbor])
                        target[4] = np.clip(target[4] + 0.0025 * np.sign(foreign).mean(), *limits[4])
                        target[1] = np.clip(target[1] + 0.0015, *limits[1])
                    pool.setdefault(v, []).append((score, target))
                if v in pool:
                    elite = sorted(pool[v], key=lambda e: e[0], reverse=True)[:3]
                    mean[voices.index(v)] = np.average(
                        np.stack([p for _, p in elite]), axis=0, weights=np.arange(len(elite), 0, -1)
                    )
            actors[OWNERS[i]].pop(f"explore_{i}")
            actors[OWNERS[i]][f"params_{i}"] = mean
            grade.append(dict(lane=i, matched=matched, expected=len(strokes), extra=extra))
        actors["piano"]["pedals"] = pedal.copy()
        save(root / "weights", actors)
        history.append(
            dict(
                round=gen,
                score_sha256=hashlib.sha256(mid.read_bytes()).hexdigest(),
                lanes=grade,
                pedal_return=[float(value) if np.isfinite(value) else None for value in pedal_best],
                duration_s=report["duration_s"],
                completed=report["completed_score"],
                solver_failure=report.get("solver_failure"),
            )
        )
        (root / "training.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
        print(f"Round {gen}: {[(s['matched'], s['extra']) for s in grade]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume", action="store_true", help="Reuse the existing same-seed Newton exercises and continue."
    )
    parser.add_argument(
        "--track-sticks",
        action="store_true",
        help="Learn rebound impulse and servo the measured striking head during cross-kit travel.",
    )
    parser.add_argument(
        "--tactile-release", action="store_true", help="Learn a contact impulse for releasing each plucked string."
    )
    parser.add_argument("--parent", type=Path, help="Initialize from an earlier demonstration-free search.")
    parser.add_argument("--grips", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=813)
    parser.add_argument("--notes", type=int, default=10)
    parser.add_argument("--generations", type=int, default=6)
    train(parser.parse_args())
