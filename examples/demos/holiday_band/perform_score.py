# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Perform a MIDI or MusicXML score with the six frozen robot policies and grade the recording."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from bowed_film import assemble
from free_players import DESKS, FAMILY, load_players
from musicxml_score import import_musicxml
from performance_score import read_score, strike_parts
from policy_review import review
from posture import QUARTET


def perform(args):
    demo = Path(__file__).resolve().parent
    args.output.mkdir(exist_ok=True, parents=True)
    take = Path(mkdtemp(prefix=args.score.stem + "-", dir=args.output)).resolve()
    print(f"Recording performance in {take}", flush=True)
    # Freeze the actual input so an edit to the original file cannot split the ensemble's clock.
    source = take / args.score.name
    source.write_bytes(args.score.read_bytes())
    if source.suffix.lower() in (".musicxml", ".xml", ".mxl"):
        score = source.with_suffix(".mid")
        import_musicxml(source, score)
    else:
        score = source
    notation, pedals, duration = read_score(score)
    bowed = args.strings == "bowed" and any(notation[desk] for desk in QUARTET[:2])
    if bowed and any(n.pitch not in (62, 64, 65, 67) for desk in QUARTET[:2] for n in notation[desk]):
        raise ValueError("Bowed tracks must fit the learned D4, E4, F4 and G4 vocabulary")
    policy_dir = args.policies or demo / "policies" / "demonstration-free-soft-dynamics"
    frozen = take / "policies"
    frozen.mkdir()
    filenames = [desk + ".npz" for desk in DESKS]
    if bowed:
        filenames.extend(desk + "-bow.npz" for desk in QUARTET[:2])
    families = set()
    fingerprints = {}
    for filename in filenames:
        payload = (policy_dir / filename).read_bytes()
        (frozen / filename).write_bytes(payload)
        fingerprints[filename] = hashlib.sha256(payload).hexdigest()
        with np.load(frozen / filename, allow_pickle=False) as actor:
            families.add(str(actor.get("family", "legacy")))
            if any(k.startswith("explore") for k in actor):
                raise ValueError(f"Performance requires frozen policies. {filename} contains exploration actions.")
    if len(families) != 1 or (not args.policies and families != {FAMILY}):
        raise ValueError(f"Incompatible policy families in {policy_dir}: {sorted(families)}")
    load_players(frozen, strike_parts(notation, bowed), duration, 200, pedals)
    common = ["--midi", str(score), "--policies", str(frozen), "--device", args.device]
    accompaniment = take / "players"
    play = [sys.executable, str(demo / "play.py"), "--viz", "none", *common, "--output", str(accompaniment)]
    if args.compact_audio:
        play.append("--learning-rollout")
    if args.film:
        play.append("--capture-stage")
    if bowed:
        play.append("--bowed-desks")
    process = subprocess.run(play)
    physical_report = accompaniment / "performance.json"
    if physical_report.is_file():
        report = json.loads(physical_report.read_text())
        if not report["completed_score"] or report.get("solver_failure"):
            failure = dict(
                score_sha256=hashlib.sha256(score.read_bytes()).hexdigest(),
                source_score_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                actor_sha256=fingerprints,
                written=sum(map(len, notation.values())),
                expected_duration_s=duration,
                duration_s=report["duration_s"],
                failure=report.get("solver_failure") or "The accompaniment ended before the last bar.",
            )
            (take / "failure.json").write_text(json.dumps(failure, indent=2) + "\n")
            raise RuntimeError(f"{failure['failure']} Partial performance saved in {take}.")
    process.check_returncode()
    section = None
    recording = accompaniment
    if bowed:
        section = take / "bows"
        for desk in QUARTET[:2]:
            subprocess.run(
                [sys.executable, str(demo / "concert_bows.py"), desk, *common, "--output", str(section)], check=True
            )
        recording = take / "audience"
        assemble(accompaniment, section, recording, audio_only=not args.film)
    assessment = review(accompaniment, score, section)
    desks = assessment["instruments"].values()
    assessment["ensemble"] = dict(
        expected=sum(d["expected"] for d in desks),
        matched=sum(d["matched"] for d in desks),
        missed=sum(d["missed"] for d in desks),
        extra_strikes=sum(d["extra"] for d in desks if d["extra"] is not None),
        ungraded_extras=[name for name, d in assessment["instruments"].items() if d["extra"] is None],
    )
    assessment["policy_family"] = next(iter(families))
    assessment["source_score_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    assessment["actor_sha256"] = fingerprints
    (take / "assessment.json").write_text(json.dumps(assessment, indent=2) + "\n")
    if args.film:
        subprocess.run([sys.executable, str(demo / "photograph.py"), str(recording)], check=True)
    performance = take / (score.stem + ".wav")
    performance.write_bytes((recording / "jingle-bells.wav").read_bytes())
    print(performance, flush=True)
    return take


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("--policies", type=Path, help="Override the validated bowed or pizzicato ensemble weights.")
    parser.add_argument(
        "--output", type=Path, default=Path("logs/policy-performances"), help="Parent for individual takes."
    )
    parser.add_argument("--strings", choices=("bowed", "pizzicato"), default="bowed")
    parser.add_argument("--device", default="cuda:0")
    recordings = parser.add_mutually_exclusive_group()
    recordings.add_argument(
        "--compact-audio",
        action="store_true",
        help="Record audio and grading telemetry while omitting passive diagnostic skins.",
    )
    recordings.add_argument(
        "--film", action="store_true", help="Capture the stage and render the full piece with Blender."
    )
    perform(parser.parse_args())
