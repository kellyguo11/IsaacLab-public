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


def fit(parent, episodes, output):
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
    save(output, actors)
    (output / "reward-fit.json").write_text(json.dumps(dict(episodes=provenance, observations=counts), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fit(args.parent, args.episodes, args.output)
