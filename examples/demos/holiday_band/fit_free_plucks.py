# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fit pluck placement and tactile release thresholds from a synthetic Newton audition."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from free_players import DESKS, FAMILY, OWNERS
from performance_score import read_score, strike_parts
from refine_free_players import verify_inputs


def fit(parent, midi, references, settings, output):
    if output.resolve() == parent.resolve():
        raise ValueError("Choose a separate directory for the fitted players")
    if not set(settings).issubset(DESKS[2:]):
        raise ValueError("Release settings must name a plucked string desk")
    sources = {}
    for policy, take in references:
        verify_inputs(take, midi, policy)
        report = json.loads((take / "performance.json").read_text())
        if not report["completed_score"]:
            raise ValueError(f"Incomplete string audition at {take}")
        with np.load(take / "telemetry.npz") as data:
            voices = data["voices"].tolist()
        for desk in settings:
            key = hashlib.sha256((policy / (desk + ".npz")).read_bytes()).hexdigest()
            sources[desk, key] = (report["attacks"], voices)
    parts = strike_parts(read_score(midi)[0])
    if not all((parent / (desk + ".npz")).is_file() for desk in DESKS):
        raise ValueError("The parent checkpoint must contain all six players")
    fitted = {}
    for path in sorted(parent.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            if str(data.get("family")) != FAMILY or any(k.startswith("explore") for k in data):
                raise ValueError(f"Expected a frozen demonstration-free player in {path}")
            actor = dict(data)
        desk = path.stem
        if desk not in settings:
            fitted[path.name] = path.read_bytes()
            continue
        cfg = settings[desk]
        actor["wrist_roll"] = cfg["wrist_roll"]
        if "release_impulse_Ns" in cfg:
            lane = OWNERS.index(desk)
            hits, voices = sources[desk, cfg["audition_actor_sha256"]]
            for field in (f"params_{lane}", f"velocity_params_{lane}"):
                if field not in actor:
                    continue
                params = actor[field]
                if params.shape[-1] != 6:
                    raise ValueError(f"{desk} already has a tactile release action")
                impulse = np.full((*params.shape[:-1], 1), cfg["release_impulse_Ns"])
                params = np.concatenate([params, impulse], axis=-1)
                for row, voice in enumerate(actor[f"voices_{lane}"]):
                    neighbors = [
                        np.sign(voices.index(h["voice"]) - voice)
                        for s in parts[lane]
                        if s.voice == voice
                        for h in hits
                        if h["voice"].startswith(desk + "_")
                        and h["voice"] != voices[voice]
                        and abs(s.time - h["mic_arrival_s"]) < 0.19
                    ]
                    if neighbors:
                        params[row, ..., 4] += cfg["lateral_shift_m"] * np.mean(neighbors)
                        params[row, ..., 1] += cfg["depth_relief_m"]
                        params[row, ..., 5] *= cfg["sweep_ratio"]
                actor[field] = params
        stream = io.BytesIO()
        np.savez(stream, **actor)
        fitted[path.name] = stream.getvalue()
    for existing in output.glob("*.npz"):
        if fitted.get(existing.name) != existing.read_bytes():
            raise ValueError(f"Existing checkpoint differs at {existing}")
    output.mkdir(parents=True, exist_ok=True)
    for name, weights in fitted.items():
        (output / name).write_bytes(weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--audition", type=Path, nargs=2, action="append", metavar=("WEIGHTS", "TAKE"), required=True)
    parser.add_argument("--settings", type=Path, required=True, help="JSON containing the selected per-desk settings.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fit(args.parent, args.score, args.audition, json.loads(args.settings.read_text())["settings"], args.output)
