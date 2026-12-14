# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Score-conditioned contact policies learned from the instrument's own Newton rollouts."""

import hashlib
import io

import numpy as np
from posture import QUARTET
from scipy.optimize import least_squares

DESKS = ("piano", "drums", *QUARTET)
OWNERS = ("piano", "drums", "drums", "drums", *QUARTET)
FAMILY = "contact-search-v1"


def load_players(directory, parts, duration, rate, pedals):
    """Load a complete matching set of independent policies or the legacy recital actors."""
    with np.load(directory / "piano.npz", allow_pickle=False) as data:
        if "family" in data and str(data["family"]) != FAMILY:
            raise ValueError(f"Unknown instrument policy family in {directory}")
        independent = "family" in data
    if independent:
        return ContactPlayers(directory, parts, duration, rate, pedals)
    from ensemble_policy import Players

    return Players(directory, parts, duration, rate, pedals)


def smooth(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


def limit_slew(target, step):
    """Enforce the joint target speed limit across both stationary strokes and target changes."""
    q = target.copy()
    for t in range(1, len(q)):
        q[t] = q[t - 1] + np.clip(q[t] - q[t - 1], -step, step)
    return q


def stick_inverse(hand, xyz, seed):
    """Keep the shaft orientation steady during a transfer whenever the shoulder can reach."""

    def residual(q, weight):
        position, frame = hand.head_kinematics(q)
        angle = (hand.transfer_orientation.inv() * frame).as_rotvec()
        return np.r_[position - xyz, weight * angle, 0.0005 * (q - seed)]

    q = np.clip(seed, *hand.limits)
    for weight in (0.06, 0.015, 0.002):
        q = least_squares(residual, q, args=(weight,), bounds=hand.limits, max_nfev=90).x
        if np.linalg.norm(hand.head_kinematics(q)[0] - xyz) < 0.0015:
            return q
    return hand.inverse(xyz, q)


def drum_transfers(hand, keys, surfaces, charts, left, right, blend, q):
    """Interpolate IK solutions along a collision-clear path above both rims."""
    keys = np.asarray(keys)
    grid = np.linspace(0, 1, 9)
    for first, second in set(zip(keys[:-1], keys[1:], strict=True)):
        if first == second:
            continue
        a, b = surfaces[first], surfaces[second]
        qa, qb = charts[first][0], charts[second][0]
        curve = [qa]
        for u in grid[1:-1]:
            xyz = a + (b - a) * u
            xyz[2] += 4 * u * (1 - u) * (0.025 + 0.5 * abs(b[2] - a[2]))
            curve.append(stick_inverse(hand, xyz, qa + (qb - qa) * u))
        curve = np.vstack([*curve, qb])
        use = (keys[left] == first) & (keys[right] == second)
        q[use] = np.stack([np.interp(blend[use], grid, axis) for axis in curve.T], axis=1)


class ContactPlayers:
    """A radial basis motor policy in the instrument's local surface coordinates."""

    family = FAMILY

    def __init__(self, directory, parts, duration, rate, pedals):
        self.rate = rate
        self.times = np.arange(int(np.ceil(duration * rate)) + 1) / rate
        self.parts = parts
        self.actors = {}
        self.trajectory = {}
        self.lanes = {i: {} for i in range(8)}
        self.ankles = {}
        self.response = {}
        self.relief = {}
        self.impulse_targets = {}
        self.head_targets = {}
        self.last_event = {}
        self.contact_integral = {}
        self.lift = {}
        self.actor_sha256 = {}
        for desk in DESKS:
            file = directory / (desk + ".npz")
            payload = file.read_bytes()
            self.actor_sha256[file.name] = hashlib.sha256(payload).hexdigest()
            with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                if str(data.get("family")) != FAMILY:
                    raise ValueError(f"Incompatible {desk} policy in {directory}")
                self.actors[desk] = dict(data)
        for i in (1, 2):
            drum = self.actors["drums"]
            if len({n.voice for n in parts[i]}) > 1 and f"transfer_params_{i}" in drum:
                drum[f"params_{i}"] = drum[f"transfer_params_{i}"]
                drum[f"grip_{i}"] = drum[f"transfer_grip_{i}"]
                drum[f"grip_initial_{i}"] = drum[f"transfer_fraction_{i}"]
                drum.pop(f"velocity_knots_{i}", None)
            self.lanes[i].update(
                grasp=self.actors["drums"][f"grip_{i}"],
                fraction=float(self.actors["drums"].get(f"grip_initial_{i}", 0.0)),
            )
        for i, windows in enumerate(pedals):
            if windows:
                up, down, lag = self.actors["piano"]["pedals"][i]
                active = np.maximum.reduce(
                    [
                        smooth((self.times - a - lag) / 0.08) * smooth((b + lag + 0.08 - self.times) / 0.08)
                        for a, b in windows
                    ]
                )
                self.ankles[i] = up + (down - up) * active

    def bind(self, i, hand, voices):
        from players import DRUM_HOME

        actor = self.actors[OWNERS[i]]
        vocab = actor[f"voices_{i}"].tolist()
        notes = self.parts[i]
        keys = [s.voice for s in notes] or vocab[:1]
        if set(keys) - set(vocab):
            raise ValueError(f"{OWNERS[i]} has no trained action for voices {set(keys) - set(vocab)}")
        params = actor[f"params_{i}"][[vocab.index(v) for v in keys]]
        if notes and f"velocity_knots_{i}" in actor:
            knots = actor[f"velocity_knots_{i}"]
            values = actor[f"velocity_params_{i}"]
            params = np.stack(
                [[np.interp(s.accent, knots, axis) for axis in values[vocab.index(s.voice)].T] for s in notes]
            )
        if len(notes) and f"explore_{i}" in actor:
            params = actor[f"explore_{i}"]
            if len(params) != len(notes):
                raise ValueError("Exploration batch does not match the exercise")
        times = self.times
        contact = np.array([s.time for s in notes] or [1e6]) + params[:, 2]
        ticks = np.arange(len(contact)) / self.rate
        contact = np.maximum.accumulate(contact - ticks) + ticks
        right = np.searchsorted(contact, times).clip(0, len(keys) - 1)
        left = (np.searchsorted(contact, times) - 1).clip(0, len(keys) - 1)
        duration = np.maximum(0.001, contact[right] - contact[left])
        hold = 0.45 if i in (1, 2) else 1.35
        depart = np.minimum(hold * params[left, 3], 0.26 * duration)
        arrive = np.minimum(hold * params[right, 3], 0.26 * duration)
        blend = smooth((times - contact[left] - depart) / (duration - depart - arrive))
        nearest = np.where(np.abs(times - contact[left]) < np.abs(times - contact[right]), left, right)
        strength = np.array([s.accent for s in notes] or [1])[nearest]
        hover, depth, _, width, _, sweep = params[nearest, :6].T
        phase = (times - contact[nearest]) / width
        basis = np.exp(-0.5 * phase**2)
        clearance = params[left, 0] + blend * (params[right, 0] - params[left, 0])
        normal = clearance + (depth - hover) * basis * (0.80 + 0.32 * strength)
        lateral = params[left, 4] + blend * (params[right, 4] - params[left, 4]) + sweep * basis * np.tanh(phase)
        if i != 3 and params.shape[1] == 7 and notes:
            self.impulse_targets[i] = (
                nearest,
                np.asarray(keys)[nearest],
                params[nearest, 6] * (0.55 + 0.75 * strength),
            )
            self.contact_integral[i] = 0.0
            self.lift[i] = 0.0
            self.last_event[i] = -1
        if i >= 4:
            normal = np.maximum(normal, -0.011)
            if not notes:
                normal = np.maximum(normal, 0.052)
        if i in (1, 2):
            normal = np.maximum(normal, -0.007 if params.shape[1] == 7 else -0.014)
        if i == 3:
            self.trajectory[i] = limit_slew(normal[:, None], 0.052)
            return
        seed = np.array([0.05, 0, 0, 1, 0, 0, 0])
        if hand.pluck:
            seed = hand.pluck_seed
            if "wrist_roll" in actor:
                hand.roll_plucking_finger(float(actor["wrist_roll"]))
        if hand.role == "drums":
            seed = np.asarray(DRUM_HOME[hand.side])
            _, hand.transfer_orientation = hand.head_kinematics(seed)
        charts = {}
        surfaces = {}
        inverse = (lambda xyz, q: stick_inverse(hand, xyz, q)) if hand.role == "drums" else hand.inverse
        for key in dict.fromkeys(keys):
            xyz = np.asarray(voices[key].target) - [0, hand.base_y, hand.base_z] + hand.normal * hand.clearance
            surfaces[key] = xyz
            q = inverse(xyz, seed)

            # Linearize the task-space servo around the reachable playing surface.
            def tangent(axis):
                return np.clip((inverse(xyz + 0.003 * axis, q) - inverse(xyz - 0.003 * axis, q)) / 0.006, -18, 18)

            charts[key] = np.array([q, tangent(hand.normal), tangent(hand.lateral)])
        chart = np.stack([charts[k] for k in keys])
        q, dn, dl = np.moveaxis(chart[left] + (chart[right] - chart[left]) * blend[:, None, None], 1, 0)
        if i in (1, 2):
            drum_transfers(hand, keys, surfaces, charts, left, right, blend, q)
        self.response[i] = (dn, hand.limits)
        self.relief[i] = 0.0
        trajectory = np.clip(q + normal[:, None] * dn + lateral[:, None] * dl, *hand.limits)
        if i in (1, 2):
            # Close at the grasp-training handover and move to the first surface after capture.
            lead = smooth((times - 0.20) / 0.42)[:, None]
            trajectory = seed + lead * (trajectory - seed)
            if params.shape[1] == 7:
                surface = np.array([surfaces[k] for k in keys])
                desired = surface[left] + (surface[right] - surface[left]) * blend[:, None]
                travel = np.asarray(keys)[left] != np.asarray(keys)[right]
                desired[:, 2] += (
                    travel * 4 * blend * (1 - blend) * (0.055 + 0.5 * abs(surface[left, 2] - surface[right, 2]))
                )
                desired += normal[:, None] * hand.normal + lateral[:, None] * hand.lateral
                start, _ = hand.head_kinematics(seed)
                self.head_targets[i] = start + lead * (desired - start)
                self.head_targets[i][:, 2] += 0.055 * 4 * lead[:, 0] * (1 - lead[:, 0])
        self.trajectory[i] = limit_slew(trajectory, 0.048 if i in (1, 2) else 0.065)

    def stick_target(self, lane, tick):
        """Return the commanded striking head position in the arm frame."""
        if lane not in self.head_targets:
            return None
        return self.head_targets[lane][tick] + [0, 0, self.relief[lane] + self.lift.get(lane, 0.0)]

    def observe_contacts(self, tick, forces, dt):
        """Withdraw a finger or beater once measured contact delivers its learned impulse."""
        if not self.impulse_targets:
            return
        impulse = np.abs(forces).sum(axis=0) * dt
        for lane, (events, keys, threshold) in self.impulse_targets.items():
            if events[tick] != self.last_event[lane]:
                self.last_event[lane] = events[tick]
                self.contact_integral[lane] = 0.0
            self.contact_integral[lane] += impulse[keys[tick]]
            if self.contact_integral[lane] >= threshold[tick]:
                self.lift[lane] = min(0.030, self.lift[lane] + 0.004)
            else:
                self.lift[lane] *= 0.80

    def home(self, i, names):
        return self.trajectory[i][0]

    def command(self, i, tick, force):
        q = self.trajectory[i][tick]
        if i in self.response:
            # Admittance at the measured effector caps bounds load during contact with the surface.
            dn, limits = self.response[i]
            limit = 12.0 if i >= 4 else 30.0
            load = max(0.0, float(force) - limit)
            self.relief[i] = 0.80 * self.relief[i] + 0.20 * min(0.006, 0.00035 * load)
            q = np.clip(q + (self.relief[i] + self.lift.get(i, 0.0)) * dn[tick], *limits)
        return np.r_[q, self.lanes[i]["grasp"]] if i in (1, 2) else q
