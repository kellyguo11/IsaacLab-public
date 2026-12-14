# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Learn bowing and left-hand stopping by auditioning randomized notes in Newton."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import mido
import numpy as np
from bowed_film import measure
from free_bow import LIMITS, PITCHES
from free_players import FAMILY
from scipy.io import wavfile


def exercise(path, desk, rng, count, *, phrases=False):
    midi = mido.MidiFile(ticks_per_beat=480)
    track = midi.add_track(desk)
    # Independently cover both draw directions for each pitch.
    pitches = np.stack([rng.permutation(PITCHES) for _ in range(2)], axis=1).ravel().tolist()
    while len(pitches) < count:
        pitches.extend(rng.permutation(PITCHES))
    if phrases:
        # Repetition, rests and large interval changes are independent of any recital score.
        motifs = []
        while len(motifs) < count:
            motifs.extend(np.repeat(rng.permutation(PITCHES), rng.integers(1, 4, 4)))
        pitches = motifs[:count]
    for p in pitches[:count]:
        track.append(
            mido.Message(
                "note_on",
                channel=1 if desk == "violin_1" else 2,
                note=int(p),
                velocity=int(rng.integers(18 if phrases else 60, 116)),
                time=int(rng.integers(100 if phrases else 210, 500 if phrases else 400)),
            )
        )
        track.append(
            mido.Message(
                "note_off",
                channel=1 if desk == "violin_1" else 2,
                note=int(p),
                velocity=0,
                time=int(rng.integers(190 if phrases else 350, 720 if phrases else 660)),
            )
        )
    midi.save(path)
    return pitches[:count]


def train(args):
    grip = json.loads(args.grip.read_text())
    if grip["search_initialization"] != "joint limits" or grip["opening_fraction"] != 1:
        raise ValueError("Train a new grasp from joint limits before training the bow")
    rng = np.random.default_rng(args.seed)
    params = np.tile(LIMITS.mean(axis=1), (len(PITCHES), 2, 1))
    if args.parent:
        with np.load(args.parent, allow_pickle=False) as parent:
            if str(parent.get("family")) != FAMILY or "explore" in parent:
                raise ValueError("Specify a frozen demonstration-free parent")
            params = parent["params"].copy()
    pool = {}
    log = []
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    weights = dict(
        family=FAMILY,
        grip=grip["finger_rad"],
        initial_fraction=grip.get("initial_fraction", float(grip.get("initial_fingers") == "candidate")),
        seed=args.seed,
        stop_gain=args.stop_gain,
        hold_gap=args.hold_gap,
    )
    for gen in range(args.generations):
        run = root / f"round-{gen:02}"
        run.mkdir()
        midi = run / "exercise.mid"
        pitches = exercise(midi, args.desk, rng, args.notes, phrases=args.phrases)
        candidates = []
        for j, pitch in enumerate(pitches):
            key = (PITCHES.index(pitch), j % 2)
            # Explore around all current pitch/direction pairs. Give the physical pitch formula a wide residual.
            width = np.ptp(LIMITS, axis=1) * (0.26 / (1 + 0.20 * gen) if key in pool else 0.32)
            candidates.append(np.clip(rng.normal(params[key], width), *LIMITS.T))
        file = args.desk + "-bow.npz"
        np.savez(run / file, **weights, params=params, explore=candidates)
        with (run / "newton.log").open("w") as output:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).with_name("concert_bows.py")),
                    args.desk,
                    "--midi",
                    str(midi),
                    "--policies",
                    str(run),
                    "--output",
                    str(run),
                    "--device",
                    args.device,
                ],
                check=True,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        rate, dry = wavfile.read(run / (args.desk + ".wav"))
        mic = run / "stereo.wav"
        wavfile.write(mic, rate, np.column_stack([dry, dry]))
        audit = measure(run, args.desk, mic)
        for j, (m, action) in enumerate(zip(audit["notes"], candidates, strict=True)):
            key = (PITCHES.index(m["midi"]), j % 2)
            voiced = m["in_tune_frames"] / max(1, m["frames"])
            cents = m["pitch_error_cents"]
            lag = m["half_level_error_ms"]
            reward = 2 * voiced + m["hair_contact"] + (0.6 * np.exp(-abs(lag) / 80) if lag is not None else 0)
            update = action.copy()
            if lag is not None:
                update[3] = np.clip(update[3] - 0.0007 * lag, *LIMITS[3])
            if cents is not None and abs(cents) < 175 and key[0]:
                length = 0.328 * 2 ** (-(m["midi"] - 62) / 12)
                update[0] = np.clip(update[0] - length * (1 - 2 ** (-cents / 1200)), *LIMITS[0])
            if voiced > 0:
                pool.setdefault(key, []).append((reward, update))
            elif m["hair_contact"] > 0.2 and key not in pool:
                params[key] = update
        for key, items in pool.items():
            elite = sorted(items, key=lambda x: x[0], reverse=True)[:2]
            params[key] = np.mean([p for _, p in elite], axis=0)
        np.savez(root / file, **weights, params=params)
        log.append(audit)
        (root / "training.json").write_text(json.dumps(log, indent=2) + "\n")
        in_tune = sum(m["in_tune_frames"] for m in audit["notes"])
        print(
            f"{args.desk} round {gen}: {in_tune} in-tune frames, slip {audit['peak_shift_mm']:.1f} mm",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("desk", choices=("violin_1", "violin_2"))
    parser.add_argument("--grip", type=Path, required=True)
    parser.add_argument(
        "--parent", type=Path, help="Continue a previously trained instrument policy with a new handover."
    )
    parser.add_argument(
        "--phrases", action="store_true", help="Randomize repeated pitches, soft dynamics and varied note lengths."
    )
    parser.add_argument("--stop-gain", type=float, default=0.0)
    parser.add_argument(
        "--hold-gap",
        type=float,
        default=0.0,
        help="Retain a repeated left-hand fingering across rests up to this duration.",
    )
    parser.add_argument("--seed", type=int, default=829)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--notes", type=int, default=8)
    parser.add_argument("--generations", type=int, default=6)
    train(parser.parse_args())
