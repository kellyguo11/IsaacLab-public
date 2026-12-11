# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared joint controller for simulation and measured-force bench replay. Angles are radians."""

import bisect
import math
from dataclasses import asdict

import numpy as np
from score import Stroke

# Attack duration, minimum stroke and accent travel for each action.
STROKES = {
    "piano": (0.115, 0.86, 0.15),
    "drums": (0.115, 0.83, 0.26),
    "pluck": (0.10, 0.86, 0.21),
    "kick": (0.10, 0.85, 0.075),
}


def drum_finger_command(time_s, release_s, closed, opened):
    """Open the actual finger motors over 200 ms for the release control."""
    if release_s is None or time_s < release_s:
        return closed
    fraction = min((time_s - release_s) / 0.20, 1.0)
    opening = 0.5 - 0.5 * np.cos(np.pi * fraction)
    return (1 - opening) * closed + opening * opened


class StrokeController:
    def __init__(
        self,
        names,
        part,
        poses,
        transfers,
        advance_s,
        kind="piano",
        releases=None,
        preparations=None,
        lift_time=0.065,
        keybeds=None,
        keybed_ramp_s=(0.025, 0.025),
    ):
        self.preparations = preparations or {}
        self.keybeds = keybeds or {}
        self.keybed_ramp_s = keybed_ramp_s
        self.releases = releases or {}
        self.lift_time = lift_time
        self.kind = kind
        self.names = list(names)
        self.part = part
        self.times = [s.time for s in part]
        self.poses = poses
        self.transfers = transfers
        self.feedback = 0.0
        self.advance_s = advance_s
        self.released_stroke = -1

    def to_dict(self):
        """Export the calibrated joint-space waypoints, score and crossing paths."""
        return dict(
            kind=self.kind,
            lift_time=self.lift_time,
            preparations={str(i): v.tolist() for i, v in self.preparations.items()},
            keybeds={str(i): v.tolist() for i, v in self.keybeds.items()},
            keybed_ramp_s=self.keybed_ramp_s,
            releases={str(i): v.tolist() for i, v in self.releases.items()},
            joints=self.names,
            advance_s=self.advance_s,
            strokes=[asdict(s) for s in self.part],
            poses={str(i): np.asarray(q).tolist() for i, q in self.poses.items()},
            transfers=[dict(start=i, end=j, midpoint_rad=q.tolist()) for (i, j), q in self.transfers.items()],
        )

    @classmethod
    def from_dict(cls, data):
        """Load one arm without importing the simulator or a vendor transport."""
        return cls(
            data["joints"],
            [Stroke(**s) for s in data["strokes"]],
            {int(i): np.asarray(q) for i, q in data["poses"].items()},
            {(v["start"], v["end"]): np.asarray(v["midpoint_rad"]) for v in data["transfers"]},
            data["advance_s"],
            data.get("kind", "piano"),
            {int(i): np.asarray(v) for i, v in data.get("releases", {}).items()},
            {int(i): np.asarray(v) for i, v in data.get("preparations", {}).items()},
            lift_time=data.get("lift_time", 0.065),
            keybeds={int(i): np.asarray(v) for i, v in data.get("keybeds", {}).items()},
            keybed_ramp_s=data.get("keybed_ramp_s", (0.025, 0.025)),
        )

    def ready(self, stroke):
        low = self.poses[stroke.voice][0]
        if stroke.voice not in self.preparations:
            return low
        fraction = np.clip((stroke.accent - 0.27) / 0.75, 0.0, 1.0)
        return low + fraction * (self.preparations[stroke.voice] - low)

    def command(self, t, force, dt):
        """Interpolate bounded joint targets and relieve index pressure above the accent setpoint."""
        if not (math.isfinite(t) and math.isfinite(force) and force >= 0 and math.isfinite(dt) and dt > 0):
            raise ValueError("Expected finite time, nonnegative fingertip force in newtons and a positive timestep.")
        t += self.advance_s
        i = max(0, bisect.bisect_right(self.times, t + 0.145) - 1)
        stroke = self.part[i]
        up, down = self.ready(stroke), self.poses[stroke.voice][1]
        phase = t - stroke.time
        attack_s, minimum, travel = STROKES[self.kind]
        attack = attack_s * (1.22 - 0.44 * stroke.accent)
        if self.kind == "kick":
            attack = 0.10 * (1.42 - 0.63 * stroke.accent)
        ramp, hold = 0.025, 0.055
        if self.keybeds:
            quiet, loud = self.keybed_ramp_s
            ramp = loud + (quiet - loud) * (1.0 - np.clip(stroke.accent, 0, 1))
            # Begin the slower descent earlier so the hammer still reaches the wire on the beat.
            phase += 0.62 * (ramp - 0.025)
            hold = max(hold, ramp + 0.015)
        if -attack <= phase <= hold + 0.050:
            u = (phase + attack) / attack if phase < 0 else max(0.0, 1 - phase / 0.105)
            weight = 0.5 - 0.5 * math.cos(math.pi * min(u, 1.0))
            if self.kind in ("drums", "kick"):
                limit = (6 + 20 * stroke.accent) if self.kind == "drums" else (12 + 36 * stroke.accent)
                if force > limit:
                    self.released_stroke = i
                if self.released_stroke == i:
                    return up
            desired_force = (1.0 + 3.0 * stroke.accent) if self.kind == "piano" else 1.6 + 8.0 * stroke.accent
            gain = 1.0
            if self.kind == "pluck":
                # A pick loads a string by fractions of a newton before sliding free.
                desired_force = 0.045 + 0.20 * stroke.accent
                gain = 2.5
            self.feedback = np.clip(self.feedback + dt * gain * (force - desired_force), 0, 0.26)
            if self.keybeds and phase > 0:
                # Follow the escaping hammer through to the felt stop. The score
                # controls the approach velocity. The bed is fixed for each key.
                bed = up + (1 - self.feedback) * (self.keybeds[stroke.voice] - up)
                if phase < ramp:
                    blend = 0.5 - 0.5 * math.cos(math.pi * phase / ramp)
                    at_escape = up + (minimum + travel * stroke.accent - self.feedback) * (down - up)
                    return (1 - blend) * at_escape + blend * bed
                release = np.clip((phase - hold) / 0.050, 0, 1)
                return bed + (0.5 - 0.5 * math.cos(math.pi * release)) * (up - bed)
            if self.kind == "pluck" and phase > 0:
                # Lift on the far side of the string before resetting for another pluck.
                lift = self.releases[stroke.voice]
                if phase < self.lift_time:
                    u = 0.5 - 0.5 * math.cos(math.pi * phase / self.lift_time)
                    bottom = up + max(0.0, minimum + travel * stroke.accent - self.feedback) * (down - up)
                    return (1 - u) * bottom + u * lift
                u = 0.5 - 0.5 * math.cos(math.pi * (phase - self.lift_time) / (0.105 - self.lift_time))
                return (1 - u) * lift + u * up
            depth = max(0, weight * (minimum + travel * stroke.accent) - self.feedback)
            return up + depth * (down - up)
        self.feedback = 0.0
        if i + 1 < len(self.part):
            travel = self.times[i + 1] - self.times[i] - 0.250
            u = np.clip((phase - 0.105) / max(1e-6, travel), 0, 1)
            next_voice = self.part[i + 1].voice
            end = self.ready(self.part[i + 1])
            if next_voice == stroke.voice:
                return up + u * (end - up)
            mid = self.transfers[(stroke.voice, next_voice)] + 0.5 * (
                up - self.poses[stroke.voice][0] + end - self.poses[next_voice][0]
            )
            # Quadratic through the elevated midpoint, with zero velocity at each end.
            u = 0.5 - 0.5 * math.cos(math.pi * u)
            return (1 - u) * up + u * end + 4 * u * (1 - u) * (mid - (up + end) / 2)
        return up


class PedalController:
    """Hold an ankle target through a phrase, relieving excess measured toe load."""

    def __init__(self, names, windows, up=-0.50, down=-0.22):
        self.up, self.down = up, down
        self.names = list(names)
        self.windows = windows
        self.relief = 0.0

    def command(self, t, force, dt):
        if not (math.isfinite(t) and math.isfinite(force) and force >= 0 and math.isfinite(dt) and dt > 0):
            raise ValueError("Expected finite time, nonnegative toe force and a positive timestep.")
        travel = 0.0
        for start, end in self.windows:
            u = min((t - start) / 0.085, (end - t) / 0.080, 1.0)
            if u > 0:
                travel = 0.5 - 0.5 * math.cos(math.pi * u)
                break
        self.relief = float(np.clip(self.relief + dt * 0.06 * (force - 16), 0, 0.09)) if travel else 0.0
        return np.array([self.up + travel * (self.down - self.up - self.relief)])

    def to_dict(self):
        return dict(kind="pedal", joints=self.names, windows_s=self.windows, up_rad=self.up, down_rad=self.down)
