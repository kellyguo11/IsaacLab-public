# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Interactive grand. Every actuator, contact and modal port advances on the Isaac Lab physics clock."""

import mujoco_warp as mjw
import newton
import numpy as np
import warp as wp
from agile_gpu_piano import sum_contacts
from instruments import KEY_X, PIANO_Y, add_piano, compliant, pose
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from lutherie import grand_pedals
from newton.sensors import SensorTactile
from resonance import PHYSICS_HZ, WIRE_TENSION, transition
from scipy import signal

from isaaclab.sim import SimulationCfg, SimulationContext

RATE = 48000
TICKS = 6
DT = TICKS / PHYSICS_HZ
BLOCK = round(RATE * DT)
FIRST = 21
N = 88
RADIUS = 0.006
GAP = 0.002


def config(device, *, concert=False):
    return SimulationCfg(
        dt=DT,
        device=device,
        physics=NewtonCfg(
            num_substeps=4 if concert else TICKS,
            solver_cfg=MJWarpSolverCfg(
                use_mujoco_contacts=True,
                iterations=16,
                tolerance=1.0e-5 if concert else 1.0e-6,
                njmax=768 if concert else 1024,
                nconmax=192 if concert else 280,
            ),
        ),
    )


@wp.kernel
def actuate(
    target: wp.array[float], effort: wp.array[float], offset: int, depth: wp.array2d[float], status: wp.array2d[int]
):
    i = wp.tid()
    # Back off with measured skin compression. Never synthesize force from a missed taxel.
    peak = float(0.0)
    for j in range(depth.shape[1]):
        if status[i, j] == 1:
            peak = wp.max(peak, depth[i, j])
    effort[offset + i] = wp.max(0.0, target[i] - 900.0 * peak)


@wp.kernel
def action(
    q: wp.array[float],
    v: wp.array[float],
    f: wp.array[float],
    mass: wp.array[float],
    flags: wp.array2d[int],
    forces: wp.array[float],
    coeff: wp.array3d[float],
    motion: wp.array2d[wp.vec2],
    physics_hz: float,
):
    i = wp.tid()
    k = i * 4
    j = k + 1
    h = k + 2
    s = k + 3
    # Unilateral let-off and backcheck. Both cams return reaction torque to the key.
    compression = 23.0 * (q[k] - 0.060) - q[j]
    toe = float(0.0)
    if compression > 0.0:
        toe = wp.max(0.0, 0.085 * compression + 0.00032 * (23.0 * v[k] - v[j]))
    gap = q[h] - 1.28 * q[k]
    catch = float(0.0)
    if q[k] <= 0.012:
        flags[i, 0] = 0
    elif forces[N + 2 + i] > 0.035 and flags[i, 0] == 0:
        flags[i, 0] = 1
    if flags[i, 0] == 2 or (flags[i, 0] == 1 and gap < 0.0 and v[h] < 0.0):
        flags[i, 0] = 2
        catch = wp.clamp(-5.0 * gap - 0.048 * (v[h] - 1.28 * v[k]), -0.45, 0.45)
    f[j] = toe
    f[k] = -23.0 * toe - 1.28 * catch - 0.045 * wp.clamp(1.0 - (q[k] + 0.003) / 0.025, 0.0, 1.0) * wp.min(0.0, v[k])
    f[h] = catch - 0.028 * wp.clamp(1.0 - q[h] / 0.035, 0.0, 1.0) * wp.min(0.0, v[h])

    # Rod clearance and lost motion. Only already lifted dampers catch on the sostenuto rail.
    lifted = q[k] >= 0.006
    for p in range(2):
        threshold = wp.where(flags[i, 1 + p] == 1, 0.053, 0.075)
        down = q[4 * N + p] >= threshold
        if p == 0:
            if not down:
                flags[i, 3] = 0
            elif flags[i, 1] == 0:
                flags[i, 3] = int(lifted)
        flags[i, 1 + p] = int(down)
    closed = int(i + FIRST < 90 and not lifted and flags[i, 2] == 0 and flags[i, 3] == 0)
    flags[i, 4] = closed
    free = float(0.0)
    for m in range(motion.shape[1]):
        r = i * motion.shape[1] + m
        xv = motion[i, m]
        free += coeff[closed, r, 0] * xv[0] + coeff[closed, r, 1] * xv[1]
    # Apply the predicted free displacement to the finite-mass Newton contact port.
    f[s] = mass[i] * (9.81 + physics_hz * (physics_hz * (free - q[s]) - v[s]))


@wp.kernel
def vibrate(
    row: wp.array[int],
    flags: wp.array2d[int],
    forces: wp.array[float],
    coeff: wp.array3d[float],
    motion: wp.array2d[wp.vec2],
    sound: wp.array3d[float],
    samples: int,
):
    i, m = wp.tid()
    r = i * motion.shape[1] + m
    c = flags[i, 4]
    a = coeff[c, r, 2]
    b = coeff[c, r, 3]
    d = coeff[c, r, 4]
    e = coeff[c, r, 5]
    equilibrium = forces[N + 2 + i] * coeff[c, r, 6]
    radiation = coeff[c, r, 7]
    xv = motion[i, m]
    x = xv[0] - equilibrium
    v = xv[1]
    # Exact damped spring response under the solved tick-average hammer load.
    for j in range(samples):
        old_x = x
        x = a * old_x + b * v
        v = d * old_x + e * v
        sound[i, m, row[0] * samples + j] = (x + equilibrium) * radiation
    motion[i, m] = wp.vec2(x + equilibrium, v)


@wp.kernel
def record(
    row: wp.array[int],
    loads: wp.array[float],
    history: wp.array2d[float],
    overflow: wp.array[int],
    error: wp.array[int],
    q: wp.array[float],
):
    i = wp.tid()
    history[row[0], i] = loads[i]
    if i < N:
        history[row[0], 2 * N + 2 + i] = q[4 * i + 2]
        history[row[0], 3 * N + 2 + i] = wp.abs(q[4 * i + 3])
        history[row[0], 4 * N + 2 + i] = q[4 * i]
    if i < overflow.shape[0]:
        wp.atomic_max(error, 0, overflow[i])


@wp.kernel
def next_row(row: wp.array[int], ticks: int):
    row[0] = (row[0] + 1) % ticks


def parameters(voices, physics_hz=PHYSICS_HZ):
    """Return open and felt-damped propagators for both clocks, with identical driving-point projection."""
    tables = []
    for extra in (0, 33):
        rows = []
        for voice in voices:
            m = voice.modes
            hz, decay = m.frequency, m.decay + extra
            qq, qv, _ = transition(hz, decay, m.mass, physics_hz)
            a, b, _ = transition(hz, decay, m.mass, RATE)
            w2 = (2 * np.pi * hz) ** 2
            # Retain ultrasonic partials for port compliance, exclude them from the microphone.
            # Transverse reaction T * dx/ds at the far bearing.
            n = np.arange(1, len(hz) + 1)
            weight = WIRE_TENSION * (-1.0) ** (n + 1) * (np.pi * n / voice.size) * np.clip((RATE / 2 - hz) / 3000, 0, 1)
            rows.append(
                np.stack(
                    (qq * m.drive, qv * m.drive, a, b, -w2 * b, a - 2 * decay * b, m.drive / (w2 * m.mass), weight),
                    axis=1,
                )
            )
        tables.append(np.concatenate(rows))
    return np.asarray(tables, dtype=np.float32)


def add_pressers(builder, voices, pedals):
    """One guided spring-return finger per key and one plunger per pedal. No joint connects them to the piano."""
    positions = [(KEY_X + (0.039 if "#" in v.name else -0.017), *v.target[1:]) for v in voices]
    for tread in pedals:
        x, y, z = builder.body_q[builder.shape_body[tread]].p
        positions.append((x - 0.080, y, z + 0.005))
    tips = []
    for i, (x, y, z) in enumerate(positions):
        point = pose(x, y, z + RADIUS + GAP)
        body = builder.add_link(xform=point, label=f"plunger_{i}")
        tips.append(builder.add_shape_sphere(body, radius=RADIUS, cfg=compliant(8e7)))
        joint = builder.add_joint_prismatic(
            -1,
            body,
            parent_xform=point,
            axis=(0.0, 0.0, -1.0),
            armature=0.018,
            stiffness=135.0,
            damping=2.2,
            limit_lower=-0.002,
            limit_upper=0.019,
        )
        builder.add_articulation([joint])
    return tips


def tactile(model, tips, surfaces):
    xy = np.mgrid[-2:3, -2:3].reshape(2, -1).T * 0.001
    points = np.column_stack((xy, -np.sqrt(RADIUS**2 - (xy**2).sum(axis=1)))).astype(np.float32)
    pipeline = newton.CollisionPipeline(model, broad_phase="sap")
    return SensorTactile(model, pipeline, tips, points, points / RADIUS, counterpart_shapes=surfaces, max_depth=0.005)


@wp.kernel
def bridge_modes(waves: wp.array3d[float], bridge: wp.array2d[float]):
    i, t = wp.tid()
    value = float(0.0)
    for m in range(waves.shape[1]):
        value += waves[i, m, t]
    bridge[i, t] = value


class Grand:
    """One Newton articulation model, one two-way string bank and one continuously running microphone."""

    def __init__(self, cfg, agile_mjcf=None, *, concert_mjcf=None):
        self.sim = SimulationContext(cfg)
        manager = self.sim.backend_manager
        builder = manager.builder
        self.ticks = cfg.physics.num_substeps
        self.physics_hz = round(self.ticks / DT)
        if RATE % self.physics_hz:
            raise ValueError("Each physics tick must generate a whole number of microphone samples")
        self.voices, keys = add_piano(builder, physics_hz=self.physics_hz)
        pedals = grand_pedals(builder, PIANO_Y)
        self.arm = None
        self.pianist = None
        if concert_mjcf:
            from concert_player import Pianist

            self.pianist = Pianist(concert_mjcf, builder, self.voices)
            tips = []
        else:
            tips = add_pressers(builder, [] if agile_mjcf else self.voices, pedals)
        if agile_mjcf:
            from live_arm import IndexArm

            self.arm = IndexArm(agile_mjcf, builder, self.voices)
        for surface in tips + keys + pedals:
            builder.shape_material_ke[surface] = 2.8e5
            builder.shape_material_kd[surface] = 950.0
        manager.request_solver_observables("overflow", owner=self)
        self.sim.reset()
        self.be = manager.backend
        solver = self.be.solver
        model = self.be.model
        self.device = model.device
        if self.pianist:
            self.pianist.attach(self.be, keys)
            tips = self.pianist.skins
        else:
            self.sensor = tactile(model, tips, pedals if self.arm else keys + pedals)
            self.sensor.update(self.be.state_0)
        if self.arm:
            self.arm.attach(model, keys)
            self.arm.sensor.update(self.be.state_0)
            tips += self.arm.skins
        self.microphone = Microphone(self.voices, self.device)
        mapping = solver.mjc_geom_to_newton_shape.numpy()[0]
        groups = [keys + pedals, [v.receiver for v in self.voices], [v.exciter for v in self.voices], tips]
        self.tags = []
        for group in groups:
            lookup = {s: i for i, s in enumerate(group)}
            self.tags.append(wp.array([lookup.get(s, -1) for s in mapping], dtype=int, device=self.device))
        self.mass = wp.array([float(v.modes.port_mass) for v in self.voices], dtype=float, device=self.device)
        self.coeff = wp.array(parameters(self.voices, self.physics_hz), device=self.device)
        modes = len(self.voices[0].modes.q)
        capacity = solver.mjw_data.contact.geom.shape[0]
        self.ids = wp.array(np.arange(capacity, dtype=np.int32), device=self.device)
        self.forces = wp.empty(capacity, dtype=wp.spatial_vector, device=self.device)
        self.target = wp.zeros(2 if self.arm else N + 2, device=self.device)
        self.motion = wp.zeros((N, modes), dtype=wp.vec2, device=self.device)
        self.sound = wp.zeros((N, modes, BLOCK), device=self.device)
        self.flags = wp.zeros((N, 5), dtype=int, device=self.device)
        self.row = wp.zeros(1, dtype=int, device=self.device)
        self.error = wp.zeros(1, dtype=int, device=self.device)
        self.loads = wp.zeros(3 * (N + 2), device=self.device)
        self.history = wp.zeros((self.ticks, 5 * N + 2), device=self.device)
        self.bridge = wp.empty((N, BLOCK), device=self.device)
        if self.pianist:
            with wp.ScopedCapture(device=self.device, force_module_load=False) as capture:
                self.pianist.sense(self.be.state_0)
                wp.launch(bridge_modes, self.bridge.shape, [self.sound, self.bridge], device=self.device)
            self.readout = capture.graph
        manager.register_state_force_callback(self.before)
        manager.register_post_solver_substep_callback(self.after)

    def before(self, state):
        effort = self.be.control.joint_f
        if self.arm:
            wp.copy(effort, self.arm.effort, dest_offset=self.arm.start)
        if self.pianist:
            self.pianist.drive(state, effort)
        else:
            wp.launch(
                actuate,
                len(self.target),
                [self.target, effort, 4 * N + 2, self.sensor.deformation, self.sensor.status],
                device=self.device,
            )
        wp.launch(
            action,
            N,
            [
                state.joint_q,
                state.joint_qd,
                effort,
                self.mass,
                self.flags,
                self.loads,
                self.coeff,
                self.motion,
                float(self.physics_hz),
            ],
            device=self.device,
        )

    def after(self, contacts, observables, state, dt):
        solver = self.be.solver
        data = solver.mjw_data
        mjw.contact_force(solver.mjw_model, data, self.ids, False, self.forces)
        self.loads.zero_()
        wp.launch(
            sum_contacts,
            len(self.ids),
            [data.nacon, data.contact.geom, data.contact.frame, self.forces, *self.tags, N + 2, self.loads],
            device=self.device,
        )
        wp.launch(
            vibrate,
            self.motion.shape,
            [self.row, self.flags, self.loads, self.coeff, self.motion, self.sound, RATE // self.physics_hz],
            device=self.device,
        )
        wp.launch(
            record,
            2 * N + 2,
            [self.row, self.loads, self.history, observables.overflow, self.error, state.joint_q],
            device=self.device,
        )
        wp.launch(next_row, 1, [self.row, self.ticks], device=self.device)

    def step(self, command):
        if self.arm:
            self.arm.update(self.be.state_0, command[:N])
        if self.pianist:
            self.pianist.update(self.be.state_0, command)
        else:
            self.target.assign(command[-len(self.target) :])
        self.sim.step(render=False)
        if self.pianist:
            wp.capture_launch(self.readout)
        else:
            self.sensor.update(self.be.state_0)
        if self.arm:
            self.arm.sensor.update(self.be.state_0)
        if self.error.numpy()[0]:
            raise RuntimeError("Newton constraint capacity exceeded")
        return self.microphone.listen(self.bridge.numpy() if self.pianist else self.sound.numpy().sum(axis=1))


@wp.kernel
def board_force(
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    f: wp.array[wp.vec3],
    terms: wp.array[wp.vec3],
    load: wp.array2d[float],
    signal_out: wp.array2d[float],
    j: int,
):
    i = wp.tid()
    params = terms[i]
    force = load[i, j] - params[0] * x[i][0] - params[1] * v[i][0]
    f[i] = wp.vec3(force, 0.0, 0.0)
    signal_out[i, j] = params[2] * force


class Soundboard:
    """One Newton generalized mass per radiating plate mode, driven continuously by the bridge."""

    def __init__(self, terms, mass, device):
        n = len(terms)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_particles(pos=np.zeros((n, 3)), vel=np.zeros((n, 3)), mass=[mass] * n, radius=[0.0] * n)
        self.model = builder.finalize(device=device)
        self.model.particle_grid = None
        self.solver = newton.solvers.SolverSemiImplicit(self.model)
        self.control = self.model.control()
        self.a, self.b = self.model.state(), self.model.state()
        self.load = wp.zeros((n, BLOCK), device=device)
        self.signal = wp.zeros_like(self.load)
        self.terms = wp.array(terms, dtype=wp.vec3, device=device)

        def step(a, b, j):
            wp.launch(
                board_force,
                n,
                [a.particle_q, a.particle_qd, a.particle_f, self.terms, self.load, self.signal, j],
                device=device,
            )
            self.solver.integrate_particles(self.model, a, b, 1 / RATE, control=self.control)

        step(self.a, self.b, 0)
        step(self.b, self.a, 1)
        with wp.ScopedCapture(device=device, force_module_load=False) as capture:
            for j in range(0, BLOCK, 2):
                step(self.a, self.b, j)
                step(self.b, self.a, j + 1)
        self.graph = capture.graph

    def radiate(self, load):
        self.load.assign(load)
        wp.capture_launch(self.graph)
        return self.signal.numpy().sum(axis=0)


class Microphone:
    """Stream bridge forces through a reduced spruce soundboard and two free-field receivers."""

    def __init__(self, voices, device):
        sources = np.array([v.source for v in voices])
        # Rectangular, simply supported orthotropic plate with a rib/support foundation.
        length, width, h, rho = 1.70, 1.42, 0.009, 440.0
        mass = rho * h * length * width / 4
        x = (sources[:, 0] - 0.68) / length
        y = 0.5 + (sources[:, 1] - PIANO_Y) / width
        dx, dy = np.array([11e9, 0.85e9]) * h**3 / 12
        modes, terms = [], []
        for i in (1, 3, 5, 7, 9):
            for j in (1, 3, 5, 7):
                kx, ky = np.pi * i / length, np.pi * j / width
                w2 = (np.sqrt(dx) * kx**2 + np.sqrt(dy) * ky**2) ** 2 / (rho * h) + (2 * np.pi * 65) ** 2
                modes.append(np.sin(i * np.pi * x) * np.sin(j * np.pi * y))
                area = 4 * length * width / (np.pi**2 * i * j)
                terms.append((mass * w2, mass * np.sqrt(w2) / 18, area / mass))
        self.projection = np.asarray(modes, dtype=np.float32)
        self.board = Soundboard(terms, mass, device)
        ears = np.array([[0.05, PIANO_Y + d, 1.20] for d in (0.09, -0.09)])
        center = np.array([0.68 + length / 2, PIANO_Y, sources[0, 2]])
        # The local bridge response uses a short-wavelength patch of the same plate.
        distances = np.linalg.norm(ears[:, None, :] - np.vstack([sources, center])[None, :, :], axis=2)
        delay = np.rint(distances * RATE / 343.0).astype(int)
        self.gain = 1.204 / (2 * np.pi * distances)
        self.past = np.zeros((N + 1, delay.max()))
        self.read = np.arange(BLOCK)[None, None, :] + delay.max() - delay[:, :, None]
        self.lowpass = signal.butter(2, 8500, fs=RATE, output="sos")
        self.memory = np.zeros((len(self.lowpass), 2, 2))
        self.area_mass = 1 / (rho * h)

    def listen(self, force):
        board = self.board.radiate(self.projection @ force)
        field = np.column_stack((self.past, np.vstack((force * self.area_mass, board))))
        self.past[:] = field[:, -self.past.shape[1] :]
        waves = field[np.arange(N + 1)[None, :, None], self.read]
        pressure = np.einsum("ij,ijk->ki", self.gain, waves)
        pcm, self.memory = signal.sosfilt(self.lowpass, pressure, axis=0, zi=self.memory)
        return np.tanh(0.6 * pcm).astype("<f4")
