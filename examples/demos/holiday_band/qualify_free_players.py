# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Select each desk on a common synthetic audition and estimate its physical attack latency."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from free_players import DESKS, FAMILY, OWNERS
from performance_score import read_score, strike_parts
from policy_review import match_attacks, review
from refine_free_players import fit_stationary_kit, verify_inputs
from train_free_players import save


def select(midi, candidates, output, calibrate_kit=False, cross_kit=None, bows=()):
    notes, _, _ = read_score(midi)
    parts = strike_parts(notes)
    records = []
    for policy, take in candidates:
        report = json.loads((take / "performance.json").read_text())
        if not report["completed_score"]:
            continue
        verify_inputs(take, midi, policy)
        audit = review(take, midi)
        with np.load(take / "telemetry.npz") as z:
            names = z["voices"].tolist()
        records.append((policy, take, report, audit, names))
    if not records:
        raise ValueError("No complete audition")
    actors = {}
    selection = {}
    for desk in DESKS:

        def grade(record):
            _, _, _, audit, _ = record
            d = audit["instruments"][desk]
            held = (
                desk != "drums"
                or min(audit["stick_contact_fraction"]) >= 0.98
                and max(audit["stick_max_grip_drift_mm"]) <= 25.0
            )
            return (
                held,
                d["matched"],
                -d["extra"],
                -(d["median_abs_onset_ms"] if d["median_abs_onset_ms"] is not None else 1000.0),
            )

        policy, take, report, audit, names = max(records, key=grade)
        file = policy / (desk + ".npz")
        with np.load(file, allow_pickle=False) as z:
            if str(z.get("family")) != FAMILY or any(k.startswith("explore") for k in z):
                raise ValueError("Audition requires frozen demonstration-free candidates")
            actor = dict(z)
        selection[desk] = dict(
            candidate=policy.name,
            actor_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            results=audit["instruments"][desk],
            latencies_s={},
        )
        for i, part in enumerate(parts):
            if OWNERS[i] != desk:
                continue
            for row, voice in enumerate(actor[f"voices_{i}"].tolist()):
                pairs = match_attacks([s for s in part if s.voice == voice], report["attacks"], names)
                if not pairs:
                    continue
                offset = float(
                    np.clip(np.median([b - a for a, b in pairs]) * len(pairs) / (len(pairs) + 2), -0.055, 0.055)
                )
                selection[desk]["latencies_s"][names[voice]] = offset
                actor[f"params_{i}"][row, 2] -= offset
                if f"velocity_params_{i}" in actor:
                    actor[f"velocity_params_{i}"][row, :, 2] -= offset
        actors[desk] = actor
        if desk == "drums" and calibrate_kit:
            selection[desk]["physical_depth_calibration"] = fit_stationary_kit(actors, midi, take, policy)
    if cross_kit:
        with np.load(cross_kit, allow_pickle=False) as tool:
            if str(tool.get("family")) != FAMILY or "explore_1" in tool or tool["params_1"].shape[1] != 7:
                raise ValueError("Cross-kit playback requires a frozen head-tracking drummer")
            if not np.array_equal(tool["voices_1"], actors["drums"]["voices_1"]):
                raise ValueError("The cross-kit action and destination voices differ")
            for key, target in (
                ("params_1", "transfer_params_1"),
                ("grip_1", "transfer_grip_1"),
                ("grip_initial_1", "transfer_fraction_1"),
            ):
                actors["drums"][target] = tool[key]
            selection["drums"]["cross_kit_actor_sha256"] = hashlib.sha256(cross_kit.read_bytes()).hexdigest()
    save(output, actors)
    for desk, path in zip(("violin_1", "violin_2") if bows else (), bows, strict=True):
        with np.load(path, allow_pickle=False) as bow:
            if str(bow.get("family")) != FAMILY or "explore" in bow:
                raise ValueError("Use a frozen demonstration-free bow")
        payload = path.read_bytes()
        (output / (desk + "-bow.npz")).write_bytes(payload)
        selection[desk]["bow_actor_sha256"] = hashlib.sha256(payload).hexdigest()
    data = dict(score_sha256=hashlib.sha256(midi.read_bytes()).hexdigest(), selection=selection)
    (output / "audition.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, nargs=2, action="append", metavar=("WEIGHTS", "TAKE"), required=True)
    parser.add_argument("--calibrate-kit", action="store_true")
    parser.add_argument(
        "--cross-kit",
        type=Path,
        help="Transfer the qualified left grip and moving-head policy for parts that cross the kit.",
    )
    parser.add_argument("--bows", type=Path, nargs=2, default=(), metavar=("VIOLIN_I", "VIOLIN_II"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    select(args.score, args.candidate, args.output, args.calibrate_kit, args.cross_kit, args.bows)
