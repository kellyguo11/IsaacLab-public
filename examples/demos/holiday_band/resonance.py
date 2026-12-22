# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Modal mechanics shared by Newton's contact coordinates and the microphone renderer."""

import math

import numpy as np
from scipy.special import jn_zeros, jv

WIRE_TENSION = 520.0
WIRE_DENSITY = 0.00395
STRIKE_FRACTION = 0.13
MEMBRANE_DENSITY = 0.27
MEMBRANE_TENSION = 730.0
PHYSICS_HZ = 1200


def transition(frequency, decay, mass, rate):
    """Predict the next displacement from position, velocity and constant force at the contact port."""
    w2 = (2 * math.pi * frequency) ** 2
    wd = np.sqrt(w2 - decay**2)
    pole = np.exp(-decay / rate)
    b = pole * np.sin(wd / rate) / wd
    a = pole * np.cos(wd / rate) + decay * b
    return a, b, (1 - a) / (w2 * mass)


class Resonator:
    def __init__(
        self,
        string,
        size,
        density=WIRE_DENSITY,
        tension=WIRE_TENSION,
        family="grand",
        strike=STRIKE_FRACTION,
        *,
        physics_hz=PHYSICS_HZ,
    ):
        self.string = string
        self.plate = family in ("hat", "ride")
        if string:
            n = np.arange(1, 15)
            self.frequency = n * math.sqrt(tension / density) / (2 * size) * np.sqrt(1 + 0.00012 * n * n)
            self.mass = np.full(len(n), density * size / 2)
            self.decay = 2.4 + 0.20 * n * n
            self.drive = np.sin(n * math.pi * strike)
            self.radiation = np.sin(n * math.pi * 0.91) / n**1.35
        else:
            orders, roots = (7, 6) if family in ("hat", "ride") else (3, 3)
            self.order = np.repeat(np.arange(orders), roots)
            self.root = np.concatenate([jn_zeros(m, roots) for m in range(orders)])
            self.frequency = self.root * math.sqrt(MEMBRANE_TENSION / MEMBRANE_DENSITY) / (2 * math.pi * size)
            self.mass = math.pi * size**2 * MEMBRANE_DENSITY * jv(self.order + 1, self.root) ** 2
            self.decay = 8 + 0.022 * self.frequency
            self.drive = self.membrane_shape(0.5 if self.plate else 0.0)
            self.radiation = np.where(
                self.order == 0, 2 * jv(1, self.root) / self.root, 0.12 * jv(self.order, self.root * 0.27) / self.root
            )
            if family in ("hat", "ride"):
                # Thin bronze plate bending waves disperse with the square of radial wavenumber.
                bronze_density, thickness = 8700.0, 0.0011
                self.mass *= bronze_density * thickness / MEMBRANE_DENSITY
                flexural = 100e9 * thickness**2 / (12 * bronze_density * (1 - 0.34**2))
                self.frequency = self.root**2 * math.sqrt(flexural) / (2 * math.pi * size**2)
                self.decay = (30 if family == "hat" else 2.4) + 0.009 * self.frequency
            elif family == "kick":
                self.frequency *= 0.67
                self.decay *= 0.70
        self.qq, self.qv, self.load_q = transition(self.frequency, self.decay, self.mass, physics_hz)
        # Semi-implicit Newton integration gives delta_x = F*h^2/m.
        # Match its loaded displacement to the modal driving-point compliance.
        self.port_mass = 1 / (physics_hz**2 * np.sum(self.drive**2 * self.load_q))
        if not string:
            # Local moving patch attached to the bearing edge and coupled elastically
            # to the distributed modes. The solver integrates the support implicitly.
            self.contact_mass = {"kick": 0.065, "ride": 0.13, "hat": 0.10}.get(family, 0.035)
            self.support_k = {"kick": 6500.0, "ride": 9500.0, "hat": 13000.0}.get(family, 7200.0)
            self.coupling_k = 0.75 * self.support_k
            self.support_d = 0.65 * np.sqrt(self.contact_mass * self.support_k)
        self.q = np.zeros_like(self.frequency)
        self.v = np.zeros_like(self.frequency)

    def membrane_shape(self, radius_fraction, azimuth=0.0):
        if self.plate:
            # The center bolt restrains the bell and leaves the bronze rim free.
            r = np.asarray(radius_fraction)[..., None]
            radial = np.arange(len(self.root)) % 6
            return r**2 * np.cos((radial + 0.5) * np.pi * (1 - r)) * np.cos(np.asarray(azimuth)[..., None] * self.order)
        return jv(self.order, self.root * np.asarray(radius_fraction)[..., None])


class ModalContacts:
    """Apply the free vibrating-surface motion before Newton solves the loaded contact."""

    def __init__(self, backend, voices, builder):
        self.backend = backend
        self.modes = [voice.modes for voice in voices]
        bodies = [builder.shape_body[voice.receiver] for voice in voices]
        joints = [builder.joint_child.index(body) for body in bodies]
        self.coords = np.asarray(builder.joint_q_start)[joints]
        self.dofs = np.asarray(builder.joint_qd_start)[joints]
        self.mass = np.array([m.port_mass for m in self.modes])
        self.efforts = backend.control.joint_f.numpy()
        self.gravity = np.array(
            [9.81 * (voice.normal[2] if voice.normal is not None else float(voice.axis == 2)) for voice in voices]
        )
        self.held_strings = np.array([i for i, voice in enumerate(voices) if voice.normal is not None], dtype=int)
        self.held_mass = np.array([self.modes[i].contact_mass for i in self.held_strings])
        self.held_coupling = np.array([self.modes[i].coupling_k for i in self.held_strings])
        self.membranes = [(i, m, v) for i, (m, v) in enumerate(zip(self.modes, voices, strict=True)) if not m.string]
        width = max(len(m.q) for m in self.modes)
        for name in ("q", "v", "drive", "qq", "qv", "load_q"):
            setattr(self, name, np.stack([np.pad(getattr(m, name), (0, width - len(m.q))) for m in self.modes]))
        self.damper_coords = np.array(
            [builder.joint_q_start[builder.joint_label.index(f"key_hinge_{i}")] for i in range(88)]
        )
        key_joints = [builder.joint_label.index(f"key_hinge_{i}") for i in range(88)]
        jack_joints = [builder.joint_label.index(f"jack_pivot_{midi}") for midi in range(21, 109)]
        hammer_joints = [builder.joint_label.index(f"hammer_flange_{midi}") for midi in range(21, 109)]
        self.hammer_coords = np.asarray(builder.joint_q_start)[hammer_joints]
        self.hammer_dofs = np.asarray(builder.joint_qd_start)[hammer_joints]
        self.struck = np.zeros(88, dtype=bool)
        self.checked = np.zeros(88, dtype=bool)
        self.key_dofs = np.asarray(builder.joint_qd_start)[key_joints]
        self.jack_dofs = np.asarray(builder.joint_qd_start)[jack_joints]
        self.jack_coords = np.asarray(builder.joint_q_start)[jack_joints]
        # Felt dampers cover the bass and middle registers of this action.
        self.num_dampers = 69
        self.coeff_names = ("qq", "qv", "load_q")
        self.open_coeff = [getattr(self, name)[: self.num_dampers].copy() for name in self.coeff_names]
        self.closed_coeff = np.transpose(
            [
                np.pad(transition(m.frequency, m.decay + 33, m.mass, PHYSICS_HZ), ((0, 0), (0, width - len(m.q))))
                for m in self.modes[: self.num_dampers]
            ],
            (1, 0, 2),
        )
        from waves import NewtonWaves

        self.waves = NewtonWaves(voices, PHYSICS_HZ, backend.model.device)
        self.free = self.q.copy()
        self.pedal_coords = [
            builder.joint_q_start[builder.joint_label.index(name + "_hinge")] for name in ("sostenuto", "sustain")
        ]
        self.pedal_down = np.zeros(2, dtype=bool)
        self.latched = np.zeros(self.num_dampers, dtype=bool)

    def displacement(self):
        return np.einsum("ij,ij->i", self.drive, self.q)

    def before_step(self, position, velocity, joint_q, joint_qd):
        # Unilateral let-off cam. The stationary button acts on the jack toe.
        # The transposed cam Jacobian returns its reaction to the key.
        key = joint_q[self.damper_coords]
        slope = 23.0
        compression = slope * (key - 0.060) - joint_q[self.jack_coords]
        speed = slope * joint_qd[self.key_dofs] - joint_qd[self.jack_dofs]
        torque = np.where(compression > 0, np.maximum(0, 0.085 * compression + 0.00032 * speed), 0)
        self.efforts[self.jack_dofs] = torque
        self.efforts[self.key_dofs] = -slope * torque
        # The key-mounted leather backcheck catches the returning hammer tail
        # about 17 mm below the wire. Its compliance and damping act on both levers.
        hammer = joint_q[self.hammer_coords]
        hammer_speed = joint_qd[self.hammer_dofs]
        ratio = 1.28
        gap = hammer - ratio * key
        self.struck &= key > 0.012
        self.checked = self.struck & (self.checked | ((gap < 0) & (hammer_speed < 0)))
        slip = hammer_speed - ratio * joint_qd[self.key_dofs]
        catch = np.where(self.checked, np.clip(-5.0 * gap - 0.048 * slip, -0.45, 0.45), 0)
        self.efforts[self.hammer_dofs] = catch
        self.efforts[self.key_dofs] -= ratio * catch
        self.key_open = joint_q[self.damper_coords[: self.num_dampers]] >= 0.006
        # Lost motion at the rod and a small release clearance avoid contact chatter.
        down = joint_q[self.pedal_coords] >= np.where(self.pedal_down, 0.053, 0.075)
        if down[0] and not self.pedal_down[0]:
            self.latched[:] = self.key_open
        if not down[0]:
            self.latched.fill(False)
        self.pedal_down = down
        self.closed = ~(self.key_open | self.latched | down[1])
        for name, opened, closed in zip(self.coeff_names, self.open_coeff, self.closed_coeff, strict=True):
            getattr(self, name)[: self.num_dampers] = np.where(self.closed[:, None], closed, opened)
        self.free = self.qq * self.q + self.qv * self.v
        free = np.einsum("ij,ij->i", self.drive, self.free)
        self.efforts[self.dofs] = self.mass * (self.gravity + PHYSICS_HZ**2 * (free - position - velocity / PHYSICS_HZ))
        ids = self.held_strings
        self.efforts[self.dofs[ids]] = self.held_mass * self.gravity[ids] + self.held_coupling * free[ids]
        for i, mode, voice in self.membranes:
            self.efforts[self.dofs[i]] = mode.contact_mass * self.gravity[i] + mode.coupling_k * free[i]
        self.backend.control.joint_f.assign(self.efforts)

    def after_step(self, force, positions, surface_q):
        self.struck |= np.abs(force[:88]) > 0.035
        transmitted = force.copy()
        for i, mode, voice in self.membranes:
            if abs(force[i]) > 1e-8:
                xyz = positions[i] - np.array(voice.target if voice.family == "kick" else voice.source)
                radius = np.linalg.norm(np.delete(xyz, voice.axis)) / voice.size
                self.drive[i, : len(mode.q)] = mode.membrane_shape(np.clip(radius, 0, 1), np.arctan2(xyz[1], xyz[0]))
            # Equal and opposite elastic load, including the modal compliance over this tick.
            weights = self.drive[i]
            compliance = np.dot(weights**2, self.load_q[i])
            free = weights @ self.free[i]
            transmitted[i] = mode.coupling_k * (surface_q[i] - free) / (1 + mode.coupling_k * compliance)
        ids = self.held_strings
        compliance = np.sum(self.drive[ids] ** 2 * self.load_q[ids], axis=1)
        gap = surface_q[ids] - np.sum(self.drive[ids] * self.free[ids], axis=1)
        transmitted[ids] = self.held_coupling * gap / (1 + self.held_coupling * compliance)
        load = self.drive * transmitted[:, None]
        self.waves.advance(load, self.closed, self.q, self.v)
        return transmitted
