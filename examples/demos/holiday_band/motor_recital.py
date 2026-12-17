# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Run frozen direct-torque policies on a continuous MIDI clock and grade each measured sound."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from agile_score_policy import grade
from motor_policy import LANE, SCALE, events, reward, time_features
from motor_practice import DIRECTORY, HZ, ROLES, STRIDE, Practice
from performance_score import read_score, tempo_map


def judge(notes, sounds, role):
    matched, extra = grade(notes, sounds)
    rows = []
    for note, hit in zip(notes, matched, strict=True):
        if hit is None:
            rows.append(dict(time=note.start + 0.12, pitch=note.pitch, status="MISS", points=-1, reward=-1.0))
            continue
        pitch, time, impulse = hit
        lag = time - note.start
        point, value = reward(lag, impulse, SCALE[role] * note.velocity)
        status = "HIT" if point > 0 else "EARLY" if lag < 0 else "LATE"
        rows.append(
            dict(
                time=time,
                pitch=pitch,
                status=status,
                points=point,
                reward=value,
                ms=1000 * lag,
                impulse=impulse,
                target=note.start,
            )
        )
    for i in extra:
        pitch, time, impulse = sounds[i]
        rows.append(dict(time=time, pitch=pitch, status="EXTRA", points=-1, reward=-1.0, impulse=impulse))
    return sorted(rows, key=lambda row: row["time"])


def perform(env, checkpoint, score, output, channel=None, limit=None):
    lane = LANE.get(env.role, env.role)
    parts, _, duration = read_score(score, selected_part=None if channel is None else (channel - 1, lane))
    notes = parts[lane]
    if not notes:
        raise ValueError(f"No notes for {lane} in {score.name}. Choose a part with --channel.")
    if limit and len(notes) > limit:
        notes = notes[:limit]
        duration = notes[-1].start + 0.85
    with np.load(checkpoint) as ck:
        if ck["role"] != env.role or ck["pitches"].tolist() != env.pitches:
            raise ValueError("Policy and instrument differ")
        feedback, actions, anchors = ck["feedback"], ck["actions"], ck["anchors"]
        generation = int(ck["generation"])
        trials = int(ck["trials"])
        if env.role == "drums":
            env.grasp.assign(ck["grasp"][None].astype(np.float32))
    count = int(np.ceil(duration * HZ / STRIDE)) * STRIDE
    clock = np.arange(count) / HZ
    drive = np.zeros((count, 1, 7))
    for note in notes:
        if note.pitch not in env.pitches:
            raise ValueError(f"MIDI {note.pitch} is outside {env.role}'s range {env.pitches}")
        pitch = env.pitches.index(note.pitch)
        if (
            env.role == "piano"
            and generation > 0
            and note.pitch % 12 in (1, 3, 6, 8, 10)
            and not np.any(actions[pitch])
        ):
            raise ValueError(f"No trained black-key strike for MIDI {note.pitch}")
        dynamic = np.argmin(abs(note.velocity - anchors))
        window = np.searchsorted(clock, (note.start - 0.16, note.start + 0.11))
        span = slice(*window)
        drive[span, 0] += time_features(clock[span] - note.start) @ actions[pitch, dynamic]
    loads, states, torque = env.run(drive, feedback, trace=True)
    force, q = loads[:, 0], states[:, 0]
    sounds = events(force, env.pitches, env.plucked)
    rows = judge(notes, sounds, env.role)
    slip = env.slip[:, 0] if env.role == "drums" else np.zeros(len(q))
    if slip.max() > 0.05:
        raise RuntimeError(f"Drumstick lost during {score.name} at {np.argmax(slip > 0.05) * STRIDE / HZ:.3f}s")
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "trace.npz",
        force=force,
        q=q,
        torque=torque[:, 0],
        home=env.home,
        ids=env.ids,
        pitches=env.pitches,
        slip=slip,
        hz=HZ,
        stride=STRIDE,
    )
    report = dict(
        role=env.role,
        generation=generation,
        trials=trials,
        score=score.name,
        tempo=tempo_map(score),
        channel=channel,
        notes=[asdict(n) for n in notes],
        judgments=rows,
        written=len(notes),
        hits=sum(r["points"] == 1 for r in rows),
        extras=sum(r["status"] == "EXTRA" for r in rows),
        points=sum(r["points"] for r in rows),
        reward=sum(r["reward"] for r in rows),
        max_slip_mm=float(1000 * slip.max()),
        peak_rad_s=float(np.max(abs(np.diff(q[:, :7], axis=0))) * HZ / STRIDE),
    )
    (output / "performance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        checkpoint.name,
        score.name,
        report["hits"],
        len(notes),
        report["extras"],
        round(report["reward"], 2),
        round(report["max_slip_mm"], 1),
        round(report["peak_rad_s"], 2),
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("xml", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", nargs="+", type=Path)
    parser.add_argument("--scores", nargs="+", type=Path, required=True)
    parser.add_argument("--channel", type=int, choices=range(1, 17))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.weights is None:
        args.weights = [DIRECTORY / "motor" / args.role / "final.npz"]
    station = Practice(args.xml, args.role, 1)
    for score in args.scores:
        for weights in args.weights:
            perform(station, weights, score, args.output / score.stem / weights.stem, args.channel, args.limit)
