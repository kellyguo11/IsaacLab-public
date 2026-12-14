# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Improve a frozen instrument policy using returns from its own random Newton exercises."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from free_players import DESKS, FAMILY, OWNERS
from performance_score import read_score, strike_parts
from scipy.optimize import linear_sum_assignment
from train_free_players import save


def collect(root, pool, provenance, actors):
    for folder in sorted(root.glob("round-*")):
        report_path = folder / "newton/performance.json"
        if not report_path.exists():
            continue
        report = json.loads(report_path.read_text())
        midi = folder / "exercise.mid"
        notes, _, _ = read_score(midi)
        with np.load(folder / "newton/telemetry.npz") as data:
            names = data["voices"].tolist()
        provenance.append(
            dict(
                experiment=root.name,
                episode=folder.name,
                score_sha256=hashlib.sha256(midi.read_bytes()).hexdigest(),
                completed=report["completed_score"],
                duration_s=report["duration_s"],
            )
        )
        for lane, strokes in enumerate(strike_parts(notes)):
            with np.load(folder / "actors" / (OWNERS[lane] + ".npz"), allow_pickle=False) as actor:
                if str(actor.get("family")) != FAMILY or f"explore_{lane}" not in actor:
                    raise ValueError("Only exploratory episodes from demonstration-free policies are accepted")
                actions = actor[f"explore_{lane}"].copy()
            if lane in (1, 2) or actions.shape[1] != actors[OWNERS[lane]][f"params_{lane}"].shape[1]:
                # Transferring a retained tool depends on the specific handover and approach path.
                continue
            expected = np.array([s.time for s in strokes])
            desk_voices = (
                set(names[94 + (lane - 4) * 4 : 98 + (lane - 4) * 4])
                if lane >= 4
                else {names[s.voice] for s in strokes}
            )
            heard = [h for h in report["attacks"] if h["voice"] in desk_voices]
            hit_times = np.array([h["mic_arrival_s"] for h in heard])
            for voice in {s.voice for s in strokes}:
                rows = [j for j, s in enumerate(strokes) if s.voice == voice and s.time + 0.23 <= report["duration_s"]]
                cols = [j for j, h in enumerate(heard) if h["voice"] == names[voice]]
                diff = hit_times[cols][None, :] - expected[rows, None]
                rr, cc = linear_sum_assignment(np.where(abs(diff) < 0.22, abs(diff), 10 + len(strokes)))
                pairs = {rows[r]: cols[c] for r, c in zip(rr, cc, strict=True) if abs(diff[r, c]) < 0.22}
                for j in rows:
                    action = actions[j].copy()
                    hit = pairs.get(j)
                    spurious = sum(abs(t - expected[j]) < 0.23 and k != hit for k, t in enumerate(hit_times))
                    lag = (hit_times[hit] - expected[j]) if hit is not None else None
                    reward = (1.4 * np.exp(-abs(lag) / 0.11) if hit is not None else -1.2) - 0.48 * spurious
                    if lag is not None:
                        action[2] -= np.clip(lag, -0.16, 0.16) * 0.85
                    pool[lane, voice].append((strokes[j].accent, action, reward))


def fit(parent, episodes, output, kit=None):
    actors = {}
    for desk in DESKS:
        with np.load(parent / (desk + ".npz"), allow_pickle=False) as data:
            if str(data.get("family")) != FAMILY or any(k.startswith("explore_") for k in data):
                raise ValueError("A frozen demonstration-free parent is required")
            actors[desk] = dict(data)
    pool = defaultdict(list)
    provenance = []
    for path in episodes:
        collect(path, pool, provenance, actors)
    dynamics = np.array([0.30, 0.60, 0.90])
    counts = {}
    for lane, desk in enumerate(OWNERS):
        if lane in (1, 2):
            continue
        actor = actors[desk]
        predicted = []
        for voice, base in zip(actor[f"voices_{lane}"], actor[f"params_{lane}"], strict=True):
            trials = pool[lane, int(voice)]
            if not trials:
                raise ValueError(f"No self-training experience for lane {lane} voice {voice}")
            counts[f"{lane}/{voice}"] = len(trials)
            strength, actions, returns = zip(*trials, strict=True)
            actions, returns = np.array(actions), np.array(returns)
            at_dynamics = []
            for accent in dynamics:
                quality = returns - 0.9 * abs(np.asarray(strength) - accent)
                indices = np.argsort(quality)[-max(2, int(0.16 * len(trials))) :]
                positive = indices[returns[indices] > 0]
                adjusted = base.copy()
                if len(positive):
                    adjusted[:] = np.average(actions[positive], axis=0, weights=np.exp(2 * quality[positive]))
                at_dynamics.append(adjusted)
            predicted.append(at_dynamics)
        actor[f"velocity_knots_{lane}"] = dynamics
        actor[f"velocity_params_{lane}"] = predicted
    calibration = {}
    if kit:
        calibration = fit_stationary_kit(actors, *kit, parent)
    save(output, actors)
    (output / "reward-fit.json").write_text(
        json.dumps(dict(episodes=provenance, observations=counts, kit_calibration=calibration), indent=2) + "\n"
    )


def verify_inputs(take, midi, policy):
    """Verify the score and all six frozen actors against the actual Newton take."""
    data = json.loads((take / "inputs.json").read_text())
    same_score = data["midi_sha256"] == hashlib.sha256(midi.read_bytes()).hexdigest()
    same_actors = all(
        data["actors"].get(d + ".npz") == hashlib.sha256((policy / (d + ".npz")).read_bytes()).hexdigest()
        for d in DESKS
    )
    if data["family"] != FAMILY or not same_score or not same_actors:
        raise ValueError(f"Audition input hashes or policy family differ from {take}")


def fit_stationary_kit(actors, midi, take, parent):
    """Fit approach depth by velocity from a physical stationary-tool calibration exercise."""
    from policy_review import review

    review(take, midi)
    score, _, _ = read_score(midi)
    report = json.loads((take / "performance.json").read_text())
    verify_inputs(take, midi, parent)
    if not report["completed_score"] or report.get("control_source") != "policy":
        raise ValueError("Kit calibration requires a complete policy rollout")
    with np.load(take / "telemetry.npz") as data:
        names = data["voices"].tolist()
        held = (data["stick_hand_contact_N"] > 0.01).mean(axis=0)
    parts = strike_parts(score)
    actor = actors["drums"]
    observations = {}
    for lane in (1, 2):
        notes = parts[lane]
        if len(set(n.voice for n in notes)) != 1 or held[lane - 1] < 0.98:
            continue
        voice = notes[0].voice
        times = np.asarray([n.time for n in notes])
        strengths = np.asarray([n.accent for n in notes])
        heard = np.array([h["mic_arrival_s"] for h in report["attacks"] if h["voice"] == names[voice]])
        distance = abs(times[:, None] - heard)
        rr, cc = linear_sum_assignment(np.where(distance <= 0.12, distance, 1 + len(notes)))
        matched = np.zeros(len(notes), dtype=bool)
        matched[rr[distance[rr, cc] <= 0.12]] = True
        knots = np.array([0.3, 0.6, 0.9])
        original = np.asarray(actor[f"params_{lane}"])
        values = np.asarray(
            actor.get(f"velocity_params_{lane}", np.repeat(original[:, None, :], len(knots), axis=1))
        ).copy()
        row = actor[f"voices_{lane}"].tolist().index(voice)
        for j, accent in enumerate(knots):
            nearby = np.exp(-0.5 * ((strengths - accent) / 0.18) ** 2)
            miss = np.average(~matched, weights=nearby)
            # A fraction of the compliant striking head radius, learned only from observed misses.
            values[row, j, 1] = max(-0.014, values[row, j, 1] - 0.006 * miss)
        actor[f"velocity_knots_{lane}"] = knots
        actor[f"velocity_params_{lane}"] = values
        observations[names[voice]] = dict(
            expected=len(notes), matched=int(matched.sum()), hand_contact=float(held[lane - 1])
        )
    return observations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--kit",
        nargs=2,
        type=Path,
        metavar=("SYNTHETIC_MIDI", "TAKE"),
        help="Calibrate strike depth using self-generated stationary kit trials.",
    )
    args = parser.parse_args()
    fit(args.parent, args.episodes, args.output, args.kit)
