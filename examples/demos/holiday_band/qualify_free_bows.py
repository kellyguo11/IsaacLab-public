# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Select a moving bow handover using held-out synthetic notes, sound and measured slip."""

import argparse
import hashlib
import json
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np
from bowed_film import measure
from free_players import FAMILY
from scipy.io import wavfile
from train_free_bows import exercise


def audition(args, run, midi, take):
    take.mkdir(exist_ok=True)
    if not (take / (args.desk + "-poses.npz")).is_file():
        with (take / "newton.log").open("w") as out:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("concert_bows.py")),
                    args.desk,
                    "--midi",
                    str(midi),
                    "--policies",
                    str(run),
                    "--output",
                    str(take),
                    "--device",
                    args.device,
                ],
                stdout=out,
                stderr=subprocess.STDOUT,
                check=True,
            )
    rate, dry = wavfile.read(take / (args.desk + ".wav"))
    mic = take / "stereo.wav"
    wavfile.write(mic, rate, np.column_stack((dry, dry)))
    audit = measure(take, args.desk, mic)
    matched = sum(
        n["pitch_error_cents"] is not None
        and abs(n["pitch_error_cents"]) <= 50
        and n["half_level_error_ms"] is not None
        and abs(n["half_level_error_ms"]) <= 120
        for n in audit["notes"]
    )
    matched = int(matched)
    contact = audit["hand_contact"]
    slip = audit["peak_shift_mm"]
    return dict(
        matched=matched,
        notes=len(audit["notes"]),
        tuned_frames=sum(n["in_tune_frames"] for n in audit["notes"]),
        peak_shift_mm=slip,
        contact=contact,
    )


def qualify(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.scores:
        scores = []
        for i, source in enumerate(args.scores):
            midi = root / f"qualification-{i:02}.mid"
            data = source.read_bytes()
            if midi.exists() and midi.read_bytes() != data:
                raise ValueError("Existing qualification uses a different exercise")
            midi.write_bytes(data)
            scores.append(midi)
    else:
        midi = root / "qualification.mid"
        previous = midi.read_bytes() if midi.exists() else None
        exercise(midi, args.desk, np.random.default_rng(args.seed), args.notes, phrases=args.phrases)
        if previous is not None and previous != midi.read_bytes():
            midi.write_bytes(previous)
            raise ValueError("Existing qualification uses a different exercise")
        scores = [midi]
    manifest = [hashlib.sha256(m.read_bytes()).hexdigest() for m in scores]
    previous = root / "qualification.json"
    if previous.is_file():
        prior = json.loads(previous.read_text()).get("score_sha256")
        if prior != manifest and (prior is not None or args.scores):
            raise ValueError("Stored rollouts were collected on a different score set")
    file = args.desk + "-bow.npz"
    with np.load(args.actor, allow_pickle=False) as data:
        if str(data.get("family")) != FAMILY or "explore" in data:
            raise ValueError("Use a frozen demonstration-free actor")
        actor = dict(data)
    candidates = []
    for path in args.grips:
        grip = json.loads(path.read_text())
        if grip["search_initialization"] != "joint limits":
            raise ValueError("Use a demonstration-free grasp")
        for fraction, gain, normal_gain in product(args.fractions, args.stop_gains, args.normal_gains):
            run = root / f"trial-{len(candidates):02}"
            run.mkdir(exist_ok=True)
            actor.update(grip=grip["finger_rad"], initial_fraction=fraction, stop_gain=gain)
            if normal_gain:
                actor["normal_gain"] = normal_gain
            else:
                actor.pop("normal_gain", None)
            if (run / file).is_file():
                with np.load(run / file, allow_pickle=False) as old:
                    if set(old) != set(actor) or any(not np.array_equal(old[k], v) for k, v in actor.items()):
                        raise ValueError("Existing qualification uses different actions")
            else:
                np.savez(run / file, **actor)
            observations = [
                audition(args, run, midi, run if len(scores) == 1 else run / f"score-{i:02}")
                for i, midi in enumerate(scores)
            ]
            contact = min(obs["contact"] for obs in observations)
            slip = max(obs["peak_shift_mm"] for obs in observations)
            matched = sum(obs["matched"] for obs in observations)
            grade = (slip <= 25 and contact >= 0.98, matched, sum(obs["tuned_frames"] for obs in observations), -slip)
            candidates.append(
                dict(
                    source_seed=grip["seed"],
                    stop_gain=gain,
                    normal_gain=normal_gain,
                    initial_fraction=fraction,
                    matched=matched,
                    peak_shift_mm=slip,
                    contact=contact,
                    grade=grade,
                    observations=observations,
                )
            )
            best = max(range(len(candidates)), key=lambda i: candidates[i]["grade"])
            (root / file).write_bytes((root / f"trial-{best:02}" / file).read_bytes())
            (root / "qualification.json").write_text(
                json.dumps(
                    dict(
                        seed=args.seed if not args.scores else None,
                        score_sha256=manifest,
                        selected=best,
                        trials=candidates,
                    ),
                    indent=2,
                )
                + "\n"
            )
            print(args.desk, candidates[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("desk", choices=("violin_1", "violin_2"))
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--grips", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--stop-gains",
        type=float,
        nargs="+",
        default=[0.0],
        help="Audition fingertip feedback gains on the same physical exercise.",
    )
    parser.add_argument(
        "--normal-gains",
        type=float,
        nargs="+",
        default=[0.0],
        help="Audition integral gains for measured fingerboard force.",
    )
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.9, 0.96, 1.0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--notes", type=int, default=8)
    parser.add_argument(
        "--phrases", action="store_true", help="Qualify on repeated pitches, soft dynamics and varied lengths."
    )
    parser.add_argument(
        "--scores", type=Path, nargs="+", help="Audition every candidate on the same set of MIDI exercises."
    )
    parser.add_argument("--seed", type=int, default=3829)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not all(0 <= f <= 1 for f in args.fractions):
        parser.error("Handover fractions must be between zero and one")
    qualify(args)
