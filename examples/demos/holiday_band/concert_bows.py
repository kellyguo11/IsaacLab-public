# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Record continuous bowed violin parts for the six-player Jingle Bells arrangement."""

import argparse
import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from newton.examples import download_external_git_folder
from players import REVISION
from score import bowed_notes
from violin_scene import BOW_AXIS, BRIDGE, HAIR_GAP, HZ, NORMAL, NUT, Player, Y, scene, text, world
from violin_string import LENGTH
from violin_study import add_bow, simulate
from wuji import REVISION as WUJI_REVISION

from isaaclab.app import launch_simulation
from isaaclab.sim import SimulationCfg, build_simulation_context


class BowPart:
    """Two alternating strokes per bow cycle, independently fingered on the D string."""

    def __init__(self, desk, bpm, *, nominal_timing=False, score=None):
        self.notes, self.duration = score if score is not None else bowed_notes(desk, bpm)
        self.home_pitch = self.notes[0][2]
        self.motor_notes = self.notes
        if not nominal_timing and score is None:
            rehearsal = json.loads(Path(__file__).with_name("bow_rehearsal.json").read_text())
            if desk == rehearsal["desk"] and bpm == rehearsal["tempo_bpm"]:
                self.motor_notes = []
                for note, correction in zip(self.notes, rehearsal["strokes"], strict=True):
                    start, end, midi, accent = note
                    beat = (start - self.notes[0][0]) * bpm / 60
                    if not np.isclose(beat, correction["beat"]) or midi != correction["midi"]:
                        raise ValueError("The bow rehearsal does not match the score.")
                    delta = correction["motor_offset_ms"] / 1000
                    self.motor_notes.append((start + delta, end + delta, midi, accent))
        self.starts = np.array([n[0] for n in self.motor_notes])
        # Keep the same finger seated through repeated bow strokes. Its next lift
        # is dictated by a change of fingering or the end of a musical phrase.
        self.fingering = []
        for start, end, midi, _ in self.notes:
            if self.fingering and self.fingering[-1][2] == midi and start - self.fingering[-1][1] < 1.5:
                self.fingering[-1] = (self.fingering[-1][0], end, midi)
            else:
                self.fingering.append((start, end, midi))
        self.finger_starts = np.array([n[0] for n in self.fingering])

    def loads(self, time):
        index = np.searchsorted(self.starts - 0.18, time, side="right") - 1
        finger = np.searchsorted(self.finger_starts - 0.28, time, side="right") - 1
        start, end, midi = self.fingering[max(0, finger)]
        stop = np.interp(time, [start - 0.28, start - 0.16, end + 0.035, end + 0.15], [0, 1.65, 1.65, 0])
        if index < 0:
            return stop if midi > 62 else 0.0, 0.0
        start, end, _, accent = self.motor_notes[index]
        # Keep light contact in the rests. The stopped bow damps the wire and can
        # reverse direction without a second airborne approach.
        load = 0.17 + 0.12 * accent
        bow = np.interp(
            time, [start - 0.18, start - 0.10, start - 0.04, end, end + 0.015], [0.0, 0.12, load, load, 0.0]
        )
        if self.notes[0][0] - 0.36 <= time <= self.notes[-1][1]:
            bow = max(0.16, bow)
        else:
            bow = 0.0
        return stop if midi > 62 else 0.0, bow

    def paths(self, player):
        left, right = [], []
        q = player.rest.copy()
        cached = {}

        def finger(midi, pressed):
            key = (midi, pressed)
            if key not in cached:
                position = midi if midi > 62 else self.home_pitch
                x = LENGTH * (1 - 2 ** (-(position - 62) / 12))
                # Register the pad center to the pressure centroid at each stopped position.
                x -= {65: 0.0014, 67: 0.0039}.get(position, 0.0)
                h = -0.0045 if pressed and midi > 62 else 0.009
                cached[key] = player.solve("left", world([NUT + x, Y, h]), player.rest)
            return cached[key]

        left.append((0.0, finger(self.notes[0][2], False)))
        travel = 0.046
        cues = [(0.0, travel, 0.013)]
        for start, end, midi in self.fingering:
            left.extend(
                [
                    (start - 0.28, finger(midi, False)),
                    (start - 0.16, finger(midi, True)),
                    (end + 0.035, finger(midi, True)),
                    (end + 0.15, finger(midi, False)),
                ]
            )
        for i, (start, end, _, accent) in enumerate(self.motor_notes):
            # The return stroke takes longer to speak. Scale the lead for a
            # sustained stroke and the excursion for the length of this note.
            lead = 0.148 if i % 2 else 0.073
            draw = start - lead * min(1.0, (0.78 / (end - start)) ** 0.55)
            if i == 0:
                draw = start - 0.137
            excursion = (end - draw) * (0.093 + 0.050 * accent)
            finish = np.clip(travel + (-excursion if i % 2 else excursion), 0.044, 0.155)
            if i:
                draw = max(draw, cues[-1][0] + 0.006)
            if i == 0:
                cues.extend([(start - 0.52, travel, 0.013), (start - 0.4, travel, 0.00136)])
            # Compensate the bow lifting as the sliding force reverses at the frog.
            height = 0.00055 if i % 2 else 0.00136
            cues.append((draw, travel, height))
            for u in np.linspace(0, 1, 9)[1:]:
                y = travel + (finish - travel) * u
                h = np.interp(u, [0.0, 0.35, 0.65, 1.0], [height, height, 0.00136, 0.00136])
                cues.append((draw + (end - draw) * u, y, h))
            travel = finish
        left.append((self.duration, left[-1][1]))
        cues.extend([(self.notes[-1][1] + 0.14, travel, 0.015), (self.duration, travel, 0.015)])
        for t, y, h in cues:
            target = np.array([BRIDGE - 0.044, Y, 0]) + y * BOW_AXIS + (h + HAIR_GAP) * NORMAL
            q = player.solve("right", world(target), q)
            right.append((t, q))
        return left, right


def concert_instrument(work, g1, hand):
    """Build the concert violin and the collared free bow used by both training and performance."""
    tree, xml, posture = scene(Path(work), g1, hand, True)
    player = Player(mujoco.MjModel.from_xml_path(str(xml)), posture, True)
    add_bow(tree.getroot(), player)
    # Two light flanges border the leather winding, clear of the five native fingertips
    # at handover. Their faces resist longitudinal slip as the stroke reverses.
    bow = tree.getroot().find(".//body[@name='study_bow']")
    for y in (-0.039571166366480726, 0.06150822497209833):
        ET.SubElement(
            bow,
            "geom",
            type="cylinder",
            size=".016 .004",
            pos=text(player.grip - y * player.slant),
            zaxis=text(-player.slant),
            rgba=".21 .17 .12 1",
            contype="1",
            conaffinity="5",
            condim="6",
            friction="1 .006 .0015",
            solref=".003 1",
        )
    tree.write(xml)
    player = Player(mujoco.MjModel.from_xml_path(str(xml)), posture, True)
    return xml, player


def record(desk, bpm, destination, device, release_at=None, *, nominal_timing=False, midi=None, policies=None):
    score = None
    if midi:
        from performance_score import read_score, tempo_map

        parts, _, duration = read_score(midi)
        bpm = tempo_map(midi)[0]["bpm"]
        notes = [(n.start, n.end, n.pitch, n.velocity) for n in parts[desk]]
        if (not notes and not policies) or any(n[2] not in (62, 64, 65, 67) for n in notes):
            raise ValueError("This bowed-string controller supports D4, E4, F4 and G4.")
        score = notes, duration
    if policies:
        from free_players import FAMILY

        path = policies / (desk + "-bow.npz")
        with np.load(path, allow_pickle=False) as data:
            if "family" in data and str(data["family"]) != FAMILY:
                raise ValueError(f"Unknown bow policy family in {path}")
            if "family" in data:
                from free_bow import FreeBow

                part = FreeBow(data, score)
            else:
                from bow_servo import BowServo

                part = BowServo(path, score)
    else:
        part = BowPart(desk, bpm, nominal_timing=nominal_timing, score=score)
    if release_at is not None and not 0 <= release_at < part.duration:
        raise ValueError("The release must fall inside the performance.")
    destination.mkdir(exist_ok=True, parents=True)
    g1 = download_external_git_folder(
        "https://github.com/google-deepmind/mujoco_menagerie.git", "unitree_g1", ref=REVISION
    )
    hand = download_external_git_folder(
        "https://github.com/wuji-technology/wuji-description.git", "hand", ref=WUJI_REVISION
    )
    wp.set_device(device)
    with tempfile.TemporaryDirectory() as work:
        xml, player = concert_instrument(Path(work), g1, hand)
        paths = None if policies else part.paths(player)
        cfg = SimulationCfg(
            device=device,
            dt=1 / HZ,
            visualizer_cfgs=[],
            physics=NewtonCfg(
                solver_cfg=MJWarpSolverCfg(
                    use_mujoco_contacts=True,
                    njmax=1536,
                    nconmax=3072,
                    iterations=40,
                    impratio=120,
                    cone="elliptic",
                    enable_multiccd=True,
                    integrator="implicitfast",
                    ccd_iterations=64,
                )
            ),
        )
        with launch_simulation(cfg), build_simulation_context(sim_cfg=cfg) as sim:
            q = simulate(sim, xml, player, paths, destination, desk, device, release_at, concert=part)
        names = [player.model.body(i).name for i in range(player.model.nbody)]
        poses = []
        for pose in q:
            player.fk(pose)
            poses.append(np.column_stack([player.data.xpos, player.data.xquat[:, [1, 2, 3, 0]]]))
        geometry = []
        for i in np.flatnonzero(player.model.geom_bodyid == player.bow):
            kind = mujoco.mjtGeom(player.model.geom_type[i]).name.removeprefix("mjGEOM_")
            size = player.model.geom_size[i].tolist()
            geometry.append(
                dict(
                    kind=kind,
                    pose=[*player.model.geom_pos[i], *player.model.geom_quat[i, [1, 2, 3, 0]]],
                    scale=size,
                    color=player.model.geom_rgba[i, :3].tolist(),
                    label=f"{desk}_bow_{i}",
                )
            )
        np.savez_compressed(destination / f"{desk}-poses.npz", names=names, world_xyzw=np.asarray(poses, np.float32))
        (destination / f"{desk}-score.json").write_text(
            json.dumps(
                dict(
                    bpm=bpm, notes=part.notes, bow=geometry, control_source="policy" if policies else "score controller"
                )
            )
            + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("desk", choices=("violin_1", "violin_2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bpm", type=float, default=112.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--release-at", type=float, help="Open the right hand at this score time in seconds.")
    parser.add_argument(
        "--nominal-timing", action="store_true", help="Run the bow controller before rehearsal corrections."
    )
    parser.add_argument("--midi", type=Path)
    parser.add_argument("--policies", type=Path)
    args = parser.parse_args()
    if args.policies and (not args.midi or args.release_at is not None):
        parser.error("Learned bow control requires --midi and exclusive control of the fingers.")
    record(
        args.desk,
        args.bpm,
        args.output,
        args.device,
        args.release_at,
        nominal_timing=args.nominal_timing,
        midi=args.midi,
        policies=args.policies,
    )
