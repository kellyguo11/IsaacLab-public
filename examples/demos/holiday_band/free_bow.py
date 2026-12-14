# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Goal-conditioned Newton bow policy with no recorded motion targets."""

import numpy as np
from free_players import FAMILY, smooth
from scipy.interpolate import RegularGridInterpolator
from violin_scene import BOW_AXIS, BRIDGE, HAIR_GAP, NORMAL, NUT, Y, world
from violin_string import LENGTH

PITCHES = (62, 64, 65, 67)
# Stop-position trim, finger penetration, finger force, draw lead, speed, height and hair force.
LIMITS = np.array(
    [[-0.008, 0.008], [-0.008, -0.002], [1.0, 2.2], [-0.22, 0.025], [0.065, 0.19], [-0.0025, 0.006], [0.09, 0.47]]
)


class FreeBow:
    def __init__(self, data, score):
        if str(data["family"]) != FAMILY:
            raise ValueError("Incompatible bow actor")
        self.notes, self.duration = score
        self.grip = np.array(data["grip"])
        self.initial_fraction = float(data["initial_fraction"]) if "initial_fraction" in data else float(data["seated"])
        self.params = np.array(data["params"])
        self.explore = np.array(data["explore"]) if "explore" in data else None

    def bind(self, player, source):
        # Fit the motor chart to the two CAD workspaces independently of the score.
        rest = player.rest.copy()
        rest[player.grip_axes] = 0
        ts = np.arange(int(np.ceil(self.duration * 200)) + 1) / 200
        notes = self.notes or [(self.duration + 1, self.duration + 2, 62, 0.0)]
        parameters = (
            self.explore
            if self.explore is not None and self.notes
            else np.stack([self.params[PITCHES.index(n[2]), j % 2] for j, n in enumerate(notes)])
        )
        if len(parameters) != len(notes):
            raise ValueError("Exploration batch does not match the score")
        starts, ends, pitches, accents = np.array(notes).T
        finger_idx = np.clip(np.searchsorted((ends[:-1] + starts[1:]) / 2, ts), 0, len(notes) - 1)
        charts = []
        for (start, end, pitch, _), p in zip(notes, parameters, strict=True):
            # Equal temperament gives a desired speaking length. The measured touch sets the actual stop.
            x = LENGTH * (1 - 2 ** (-(pitch - 62) / 12)) + p[0] if pitch > 62 else 0.025
            xy = np.array([NUT + x, Y, 0])
            up = player.solve("left", world(xy + [0, 0, 0.010]), rest)
            down = player.solve("left", world(xy + [0, 0, p[1]]), up) if pitch > 62 else up
            charts.append([up, down])
        c = np.asarray(charts)[finger_idx]
        touch = smooth((ts - starts[finger_idx] + 0.24) / 0.12) * smooth((ends[finger_idx] + 0.14 - ts) / 0.10)
        finger = c[:, 0] + (c[:, 1] - c[:, 0]) * touch[:, None]
        travel = np.full(len(ts), 0.052)
        pressure = np.zeros(len(ts))
        height = np.full(len(ts), 0.016)
        for j, ((start, end, pitch, accent), p) in enumerate(zip(notes, parameters, strict=True)):
            at = start + p[3]
            gate = smooth((ts - at + 0.23) / 0.10) * smooth((end + 0.18 - ts) / 0.12)
            pressure = np.maximum(pressure, gate * p[6] * (0.70 + 0.45 * accent))
            height = np.minimum(height, 0.016 + gate * (p[5] - 0.016))
            first = np.searchsorted(ts, at)
            if first >= len(ts):
                continue
            direction = 1 if j % 2 == 0 else -1
            delta = np.clip(
                direction * (end - at) * p[4] * (0.65 + 0.6 * accent), 0.038 - travel[first], 0.160 - travel[first]
            )
            travel += delta * np.clip((ts - at) / max(0.025, end - at), 0, 1)
        if self.notes:
            # Seat the stationary ribbon before the first draw. Resting hair damps the physical wire.
            ready = smooth((ts - 0.12) / 0.24) * smooth((ends[-1] + 0.24 - ts) / 0.14)
            height = np.minimum(height, 0.016 + ready * (min(0.002, float(np.median(parameters[:, 5]))) - 0.016))
            pressure = np.maximum(pressure, ready * float(np.median(parameters[:, 6])) * 0.7)
        ys = np.linspace(0.038, 0.160, 8)
        hs = np.array([-0.003, 0.006, 0.016])
        table = []
        for h in hs:
            row = []
            seed = rest
            for y in ys:
                point = [BRIDGE - 0.044, Y, 0] + y * BOW_AXIS + (h + HAIR_GAP) * NORMAL
                seed = player.solve("right", world(point), seed)
                row.append(seed)
            table.append(row)
        right = RegularGridInterpolator((hs, ys), np.array(table))(np.column_stack([height, travel.clip(*ys[[0, -1]])]))
        q = right + finger - rest
        q[:, player.grip_axes] = self.grip
        self.initial = q[0].copy()
        self.initial[player.grip_axes] *= self.initial_fraction
        stop = parameters[finger_idx, 2] * touch * (pitches[finger_idx] > 62)
        self.actions = np.column_stack([q[:, source], stop, pressure])
        self.initial = self.initial[source]

    def home(self, names):
        return self.initial

    def command(self, tick, sensors):
        return self.actions[tick]
