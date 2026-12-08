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


class Resonator:
    def __init__(self, string, size):
        self.string = string
        if string:
            n = np.arange(1, 15)
            self.frequency = n * math.sqrt(WIRE_TENSION / WIRE_DENSITY) / (2 * size) * np.sqrt(1 + 0.00012 * n * n)
            self.mass = np.full(len(n), WIRE_DENSITY * size / 2)
            self.decay = 2.4 + 0.20 * n * n
            self.drive = np.sin(n * math.pi * STRIKE_FRACTION)
            self.radiation = np.sin(n * math.pi * 0.91) / n**1.35
        else:
            self.order = np.repeat(np.arange(3), 3)
            self.root = np.concatenate([jn_zeros(m, 3) for m in range(3)])
            self.frequency = self.root * math.sqrt(MEMBRANE_TENSION / MEMBRANE_DENSITY) / (2 * math.pi * size)
            self.mass = math.pi * size**2 * MEMBRANE_DENSITY * jv(self.order + 1, self.root) ** 2
            self.decay = 8 + 0.022 * self.frequency
            self.drive = self.membrane_shape(0.0)
            self.radiation = np.where(
                self.order == 0, 2 * jv(1, self.root) / self.root, 0.12 * jv(self.order, self.root * 0.27) / self.root
            )
        # Exact transition for a damped oscillator under a constant load over one contact tick.
        w2 = (2 * math.pi * self.frequency) ** 2
        wd = np.sqrt(w2 - self.decay**2)
        pole = np.exp(-self.decay / PHYSICS_HZ)
        b = pole * np.sin(wd / PHYSICS_HZ) / wd
        self.qq = pole * np.cos(wd / PHYSICS_HZ) + self.decay * b
        self.qv = b
        self.vq = -w2 * b
        self.vv = self.qq - 2 * self.decay * b
        self.load_q = (1 - self.qq) / (w2 * self.mass)
        self.load_v = b / self.mass
        # Semi-implicit Newton integration gives delta_x = F*h^2/m.
        # Match its loaded displacement to the modal driving-point compliance.
        self.port_mass = 1 / (PHYSICS_HZ**2 * np.sum(self.drive**2 * self.load_q))
        self.q = np.zeros_like(self.frequency)
        self.v = np.zeros_like(self.frequency)

    def membrane_shape(self, radius_fraction):
        return jv(self.order, self.root * np.asarray(radius_fraction)[..., None])

    def free_displacement(self):
        return self.drive @ (self.qq * self.q + self.qv * self.v)

    def advance(self, force):
        load = self.drive * force
        self.q, self.v = (
            self.qq * self.q + self.qv * self.v + self.load_q * load,
            self.vq * self.q + self.vv * self.v + self.load_v * load,
        )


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

    def before_step(self, position, velocity):
        free = np.array([mode.free_displacement() for mode in self.modes])
        # Vibrational displacements are relative to the gravity-loaded equilibrium.
        self.efforts[self.dofs] = self.mass * (9.81 + PHYSICS_HZ**2 * (free - position - velocity / PHYSICS_HZ))
        self.backend.control.joint_f.assign(self.efforts)

    def after_step(self, vertical_force, positions, voices):
        for mode, force, position, voice in zip(self.modes, vertical_force, positions, voices, strict=True):
            if not mode.string and abs(force) > 1.0e-8:
                radius = np.linalg.norm(position[:2] - np.asarray(voice.source[:2])) / voice.size
                mode.drive = mode.membrane_shape(np.clip(radius, 0, 1))
            mode.advance(force)
