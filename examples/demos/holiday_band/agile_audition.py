# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Listen to the contact recordings produced by six Agile score-policy stations."""

import argparse
import json
from pathlib import Path

import newton
import numpy as np
from acoustics import receive
from agile_practice import KIT, add_workstation
from agile_score_policy import DESKS
from instruments import PIANO_Y, add_drum, add_piano
from lutherie import quartet_stations
from posture import QUARTET
from radiation import RATE, render_voice
from scipy.io import wavfile


def sources(role):
    """Recover the same instrument radiation profiles and locations as the practice scene."""
    builder = newton.ModelBuilder()
    drum_y = PIANO_Y - 1.65
    if role == "piano":
        return add_piano(builder)[0], 0.0
    if role == "drums":
        voices = [add_drum(builder, name, center, radius, -1, family) for name, center, radius, family in KIT.values()]
        return voices, drum_y
    _, voices, _, _ = add_workstation(builder, None, None, role, [-1], None)
    return voices, quartet_stations(PIANO_Y, drum_y)[QUARTET.index(role)]


def audition(directory, destination, listener):
    """Apply measured excitation to the radiation model and mix the six stereo microphone signals."""
    take = {role: json.loads((directory / role / "evaluation.json").read_text()) for role in DESKS}
    if any(item["desk"] != role for role, item in take.items()) or len({r["score"] for r in take.values()}) != 1:
        raise ValueError("Supply six evaluated stations from the same score")
    with np.load(directory / "piano/piano-contact.npz") as grand:
        hz = round(1 / float(grand["dt"]))
        count = len(grand["wire_force"]) + 2 * hz
    mix = np.zeros((count * (RATE // hz), 2))
    for role in DESKS:
        piano = role == "piano"
        filename = "piano-contact.npz" if piano else "contacts.npz"
        voices, station = sources(role)
        with np.load(directory / role / filename) as data:
            force = data["wire_force"] if piano else data["force"]
            dampers = data["closed"] if piano else None
            if not piano and int(data["hz"]) != hz:
                raise ValueError("Station physics clocks differ")
            for index, (voice, trace) in enumerate(zip(voices, force.T, strict=True)):
                if not np.any(np.abs(trace) > 0.035):
                    continue
                padded = np.pad(trace, (0, count - len(trace)))
                closed = np.pad(dampers[:, index], (0, count - len(trace)), constant_values=True) if piano else None
                dry = render_voice(voice, padded, hz, closed)
                receive(mix, 0.32 * dry, np.asarray(voice.source) + [0, station, 0], listener)
    if not np.isfinite(mix).all() or np.max(np.abs(mix)) == 0:
        raise RuntimeError("Invalid microphone output")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # One common gain preserves both the relative levels of the players and each player's dynamics.
    gain = 0.90 / np.max(np.abs(mix))
    wavfile.write(destination, RATE, np.rint(32767 * gain * mix).astype(np.int16))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Evaluation directory containing one subdirectory per role")
    parser.add_argument("wav", type=Path)
    parser.add_argument("--listener", nargs=3, type=float, default=(2.3, 0, 1.3), metavar=("X", "Y", "Z"))
    args = parser.parse_args()
    audition(args.directory, args.wav, args.listener)
