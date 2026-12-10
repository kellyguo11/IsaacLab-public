# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Audio-rate Newton integration of the instrument normal coordinates."""

import newton
import numpy as np
import warp as wp

WAVE_HZ = 96000
SURFACE_HZ = 4800


@wp.kernel
def spring_load(
    q: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    loads: wp.array[wp.vec3],
    mass: wp.array[float],
    stiffness: wp.array[float],
    drag: wp.array[float],
    source: wp.array[float],
    damper: wp.array[float],
    voice: wp.array[int],
):
    i = wp.tid()
    force = source[i] - stiffness[i] * q[i][0] - mass[i] * (drag[i] + damper[voice[i]]) * v[i][0]
    loads[i] = wp.vec3(force, 0.0, 0.0)


@wp.kernel
def record_surface(q: wp.array[wp.vec3], indices: wp.array[int], samples: wp.array2d[float], row: int):
    j = wp.tid()
    samples[row, j] = q[indices[j]][0]


class NewtonWaves:
    """One physical generalized mass per mode. MJWarp supplies its port load each contact tick."""

    def __init__(self, voices, mechanical_hz, device):
        self.device = device
        self.shape = (len(voices), max(len(v.modes.q) for v in voices))
        rows, columns, frequencies, masses, losses, visible = [], [], [], [], [], []
        for i, voice in enumerate(voices):
            modes = voice.modes
            # Modes above the microphone passband are omitted from the mechanical expansion.
            for j in np.flatnonzero(modes.frequency < 22000):
                if voice.normal is not None or voice.family in ("hat", "ride"):
                    visible.append(len(rows))
                rows.append(i)
                columns.append(j)
                frequencies.append(modes.frequency[j])
                masses.append(modes.mass[j])
                losses.append(2 * modes.decay[j])
        self.rows, self.columns = np.array(rows), np.array(columns)
        self.visible_rows, self.visible_columns = self.rows[visible], self.columns[visible]
        n = len(rows)
        model = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        model.add_particles(pos=np.zeros((n, 3)), vel=np.zeros((n, 3)), mass=masses, radius=[0.0] * n)
        self.model = model.finalize(device=device)
        # The independent coordinates couple through the physical contact port, never by particle collisions.
        self.model.particle_grid = None
        self.state, other = self.model.state(), self.model.state()
        solver = newton.solvers.SolverSemiImplicit(self.model)
        control = self.model.control()
        self.source = wp.zeros(n, dtype=float, device=device)
        self.damper = wp.zeros(len(voices), dtype=float, device=device)
        mass = wp.array(masses, dtype=float, device=device)
        # Correct numerical dispersion of symplectic Euler at the top of the audible band.
        omega = 2 * WAVE_HZ * np.sin(np.pi * np.array(frequencies) / WAVE_HZ)
        stiffness = wp.array(np.array(masses) * omega**2, dtype=float, device=device)
        drag = wp.array(losses, dtype=float, device=device)
        index = wp.array(rows, dtype=int, device=device)
        visible_ids = wp.array(visible, dtype=int, device=device)
        self.surface = wp.empty((SURFACE_HZ // mechanical_hz, len(visible)), dtype=float, device=device)
        substeps = WAVE_HZ // mechanical_hz
        if substeps % 2 or WAVE_HZ % mechanical_hz or SURFACE_HZ % mechanical_hz:
            raise ValueError("Wave, surface and mechanical clocks must divide exactly.")
        # Initialize the two work buffers before capture. Only the force and
        # Newton integration kernels used by this solver need to be compiled.
        wp.launch(
            spring_load,
            dim=n,
            inputs=[
                self.state.particle_q,
                self.state.particle_qd,
                self.state.particle_f,
                mass,
                stiffness,
                drag,
                self.source,
                self.damper,
                index,
            ],
            device=device,
        )
        solver.step(self.state, other, control, None, 1 / WAVE_HZ)
        solver.step(other, self.state, control, None, 1 / WAVE_HZ)
        wp.launch(
            record_surface,
            dim=len(visible),
            inputs=[self.state.particle_q, visible_ids, self.surface, 0],
            device=device,
        )
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            a, b = self.state, other
            for tick in range(substeps):
                wp.launch(
                    spring_load,
                    dim=n,
                    inputs=[
                        a.particle_q,
                        a.particle_qd,
                        a.particle_f,
                        mass,
                        stiffness,
                        drag,
                        self.source,
                        self.damper,
                        index,
                    ],
                    device=device,
                )
                solver.step(a, b, control, None, 1 / WAVE_HZ)
                a, b = b, a
                if (tick + 1) % (WAVE_HZ // SURFACE_HZ) == 0:
                    wp.launch(
                        record_surface,
                        dim=len(visible),
                        inputs=[a.particle_q, visible_ids, self.surface, (tick + 1) // (WAVE_HZ // SURFACE_HZ) - 1],
                        device=device,
                    )
        self.graph = capture.graph
        self._resources = (other, solver, control, mass, stiffness, drag, index, visible_ids)

    def advance(self, loads, closed, q, v):
        self.source.assign(np.ascontiguousarray(loads[self.rows, self.columns], dtype=np.float32))
        damping = np.zeros(self.shape[0], dtype=np.float32)
        damping[: len(closed)] = closed * 66.0
        self.damper.assign(damping)
        wp.capture_launch(self.graph)
        q[self.rows, self.columns] = self.state.particle_q.numpy()[:, 0]
        v[self.rows, self.columns] = self.state.particle_qd.numpy()[:, 0]


def radiation_blocks(frequency, loss, phase, rate, count):
    """Integrate a block of two independent unit responses per acoustic mode with Newton.

    Linear superposition propagates the measured displacement/velocity transition to
    subsequent blocks. This gives the same linear spring solution for every strike.
    """
    frequency, loss, phase = map(np.asarray, (frequency, loss, phase))
    block = 256
    omega = 2 * np.pi * frequency
    n = len(omega)
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    pos = np.zeros((2 * n, 3), dtype=np.float32)
    vel = np.zeros_like(pos)
    # Small basis amplitudes keep high audio velocities within the integration limits.
    pos[::2, 0] = 0.001
    vel[1::2, 0] = omega * 0.001
    builder.add_particles(pos=pos, vel=vel, mass=np.ones(2 * n), radius=np.zeros(2 * n))
    model = builder.finalize(device=wp.get_device())
    model.particle_grid = None
    a, b = model.state(), model.state()
    solver = newton.solvers.SolverSemiImplicit(model)
    control = model.control()
    device = model.device
    rho = np.exp(-loss / rate)
    # Discrete spring and dashpot coefficients preserving the damped frequency and decay.
    spring = ((1 - rho) ** 2 + 4 * rho * np.sin(0.5 * omega / rate) ** 2) * rate**2
    drag = (1 - rho**2) * rate
    arrays = [
        model.particle_mass,
        wp.array(np.repeat(spring, 2), dtype=float, device=device),
        wp.array(np.repeat(drag, 2), dtype=float, device=device),
        wp.zeros(2 * n, dtype=float, device=device),
        wp.zeros(1, dtype=float, device=device),
        wp.zeros(2 * n, dtype=int, device=device),
    ]
    ids = wp.array(np.arange(2 * n), dtype=int, device=device)
    samples = wp.empty((block, 2 * n), dtype=float, device=device)
    for tick in range(block):
        wp.launch(record_surface, dim=2 * n, inputs=[a.particle_q, ids, samples, tick], device=device)
        wp.launch(spring_load, dim=2 * n, inputs=[a.particle_q, a.particle_qd, a.particle_f, *arrays], device=device)
        solver.step(a, b, control, None, 1 / rate)
        a, b = b, a
    basis = samples.numpy().reshape(block, n, 2).astype(float) * 1000
    end_q = a.particle_q.numpy()[:, 0].reshape(n, 2) * 1000
    end_v = a.particle_qd.numpy()[:, 0].reshape(n, 2) * (1000 / omega[:, None])
    transfer = np.stack([end_q, end_v], axis=1)
    initial_q = np.sin(phase)
    initial_v = (initial_q - np.sin(phase - omega / rate) / rho) * rate / omega
    state = np.stack([initial_q, initial_v], axis=1)
    for start in range(0, count, block):
        yield start, np.einsum("tni,ni->tn", basis[: min(block, count - start)], state)
        state = np.einsum("nij,nj->ni", transfer, state)
