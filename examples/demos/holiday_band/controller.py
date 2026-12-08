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


class StrokeController:
    def __init__(self, names, part, poses, transfers, advance_s):
        self.names = list(names)
        self.part = part
        self.times = [s.time for s in part]
        self.poses = poses
        self.transfers = transfers
        self.feedback = 0.0
        self.advance_s = advance_s

    def to_dict(self):
        """Export the calibrated joint-space waypoints, score and crossing paths."""
        return dict(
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
        )

    def command(self, t, force, dt):
        """Interpolate bounded joint targets and relieve index pressure above the accent setpoint."""
        if not (math.isfinite(t) and math.isfinite(force) and force >= 0 and math.isfinite(dt) and dt > 0):
            raise ValueError("Expected finite time, nonnegative fingertip force in newtons and a positive timestep.")
        t += self.advance_s
        i = max(0, bisect.bisect_right(self.times, t + 0.10) - 1)
        stroke = self.part[i]
        up, down = self.poses[stroke.voice]
        phase = t - stroke.time
        if -0.10 <= phase <= 0.105:
            u = (phase + 0.10) / 0.10 if phase < 0 else max(0.0, 1 - phase / 0.105)
            weight = 0.5 - 0.5 * math.cos(math.pi * min(u, 1.0))
            desired_force = 1.0 + 2.0 * stroke.accent
            self.feedback = np.clip(self.feedback + dt * (force - desired_force), 0, 0.26)
            return up + max(0, weight * (0.88 + 0.12 * stroke.accent) - self.feedback) * (down - up)
        self.feedback = 0.0
        if i + 1 < len(self.part):
            travel = self.times[i + 1] - self.times[i] - 0.205
            u = np.clip((phase - 0.105) / max(1e-6, travel), 0, 1)
            next_voice = self.part[i + 1].voice
            if next_voice == stroke.voice:
                return up
            end = self.poses[next_voice][0]
            mid = self.transfers[(stroke.voice, next_voice)]
            # Quadratic through the elevated midpoint, with zero velocity at each end.
            u = 0.5 - 0.5 * math.cos(math.pi * u)
            return (1 - u) * up + u * end + 4 * u * (1 - u) * (mid - (up + end) / 2)
        return up
