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
from score import CHORDS, arrangement
from violin_scene import BOW_AXIS, BRIDGE, HAIR_GAP, HZ, NORMAL, NUT, Player, Y, scene, text, world
from violin_string import LENGTH
from violin_study import add_bow, simulate
from wuji import REVISION as WUJI_REVISION

from isaaclab.app import launch_simulation
from isaaclab.sim import SimulationCfg, build_simulation_context


class BowPart:
    """Two alternating strokes per bow cycle, independently fingered on the D string."""

    def __init__(self, desk, bpm):
        parts, self.duration = arrangement(bpm)
        beat = 60 / bpm
        section = parts[4 if desk == "violin_1" else 5]
        pitches = {"C": 64, "F": 65, "G": 62} if desk == "violin_1" else {"C": 67, "F": 62, "G": 67}
        self.home_pitch = pitches["C"]
        self.notes = []
        for bar, (chord, stroke) in enumerate(zip(CHORDS, section, strict=True)):
            end = stroke.time + (3.55 if bar == len(CHORDS) - 1 else 1.45) * beat
            if bar + 1 < len(section):
                end = min(end, section[bar + 1].time - 0.44)
            self.notes.append((stroke.time, end, pitches[chord], stroke.accent))
        self.starts = np.array([n[0] for n in self.notes])

    def loads(self, time):
        index = min(np.searchsorted(self.starts - 0.285, time, side="right"), len(self.notes)) - 1
        if index < 0:
            return 0.0, 0.0
        start, end, midi, accent = self.notes[index]
        stop = np.interp(time, [start - 0.28, start - 0.16, end + 0.035, end + 0.15], [0, 1.65, 1.65, 0])
        # Keep light contact in the rests. The stopped bow damps the wire and can
        # reverse direction without a second airborne approach.
        load = 0.14 + 0.13 * accent
        bow = np.interp(
            time, [start - 0.18, start - 0.10, start - 0.04, end, end + 0.015], [0.0, 0.12, load, load, 0.0]
        )
        if self.notes[0][0] - 0.16 <= time <= self.notes[-1][1]:
            bow = max(0.11, bow)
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
        for i, (start, end, midi, accent) in enumerate(self.notes):
            left.extend(
                [
                    (start - 0.28, finger(midi, False)),
                    (start - 0.16, finger(midi, True)),
                    (end + 0.035, finger(midi, True)),
                    (end + 0.15, finger(midi, False)),
                ]
            )
            finish = 0.046 if i % 2 else 0.115 + 0.047 * accent
            # Lead the arm by its direction-dependent mechanical attack time.
            lead = 0.167 if i % 2 else 0.085
            draw = start - lead * min(1.0, (0.78 / (end - start)) ** 0.55)
            if i == 0:
                cues.extend([(start - 0.29, travel, 0.013), (start - 0.155, travel, 0.00136)])
            cues.append((draw, travel, 0.00136))
            for u in np.linspace(0, 1, 9)[1:]:
                y = travel + (finish - travel) * u
                cues.append((draw + (end - draw) * u, y, 0.00136))
            travel = finish
        left.append((self.duration, left[-1][1]))
        cues.extend([(self.notes[-1][1] + 0.14, travel, 0.015), (self.duration, travel, 0.015)])
        for t, y, h in cues:
            target = np.array([BRIDGE - 0.044, Y, 0]) + y * BOW_AXIS + (h + HAIR_GAP) * NORMAL
            q = player.solve("right", world(target), q)
            right.append((t, q))
        return left, right


def record(desk, bpm, destination, device, release_at=None):
    part = BowPart(desk, bpm)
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
        paths = part.paths(player)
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
            json.dumps(dict(bpm=bpm, notes=part.notes, bow=geometry)) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("desk", choices=("violin_1", "violin_2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bpm", type=float, default=112.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--release-at", type=float, help="Open the right hand at this score time in seconds.")
    args = parser.parse_args()
    record(args.desk, args.bpm, args.output, args.device, args.release_at)
