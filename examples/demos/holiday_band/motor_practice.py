# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Batched Newton solo practice with direct right-arm and optional finger motor torques."""

import json
from pathlib import Path

import mujoco_warp as mjw
import newton
import numpy as np
import warp as wp
from agile_keybed import use_rigid_contacts
from agile_practice import GRIP, accumulate_flags, add_workstation, hand_model
from agile_score_policy import station_pose
from instruments import add_piano
from posture import QUARTET, string_frame
from scipy.spatial.transform import Rotation

HZ = 1200
STRIDE = 6
ROLES = ("piano", "drums", "violin", "viola", "cello")
PIANO_KEYS = range(57, 72)
# Leave room between the two drum hoops and keep the raised ride clear of both strike paths.
PRACTICE_KIT = {
    38: ("snare", (0.414, -0.005, 0.670), 0.15, "snare"),
    45: ("floor_tom", (0.435, -0.326, 0.670), 0.155, "drum"),
    51: ("ride", (0.623, -0.164, 0.690), 0.182, "ride"),
}
DIRECTORY = Path(__file__).parent / "policies"


@wp.kernel
def act(
    q: wp.array2d[float],
    v: wp.array2d[float],
    rest: wp.array[float],
    weights: wp.array2d[float],
    drive: wp.array3d[float],
    limits: wp.array[float],
    effort: wp.array2d[float],
    row: int,
):
    world, joint = wp.tid()
    value = drive[row, world, joint] + weights[joint, 14]
    for j in range(7):
        value += weights[joint, j] * (q[world, j] - rest[j]) + weights[joint, j + 7] * v[world, j]
    effort[world, joint] = wp.clamp(value, -limits[joint], limits[joint])


@wp.kernel
def close_hand(
    q: wp.array2d[float],
    v: wp.array2d[float],
    grasp: wp.array3d[float],
    limits: wp.array[float],
    effort: wp.array2d[float],
):
    w, j = wp.tid()
    value = grasp[w, j, 0] + grasp[w, j, 1] * q[w, j + 7] + grasp[w, j, 2] * v[w, j + 7]
    effort[w, j + 7] = wp.clamp(value, -limits[j], limits[j])


@wp.kernel
def record(
    count: wp.array[int],
    world_id: wp.array[int],
    geoms: wp.array[wp.vec2i],
    forces: wp.array[wp.spatial_vector],
    port: wp.array[int],
    player: wp.array[int],
    history: wp.array3d[float],
    t: int,
):
    c = wp.tid()
    if c < count[0]:
        a = geoms[c][0]
        b = geoms[c][1]
        if port[a] >= 0 and (player[b] == port[a] or player[b] == -2):
            wp.atomic_add(history, t, world_id[c], port[a], forces[c][0])
        if port[b] >= 0 and (player[a] == port[b] or player[a] == -2):
            wp.atomic_add(history, t, world_id[c], port[b], forces[c][0])


@wp.kernel
def action_load(
    q: wp.array2d[float],
    v: wp.array2d[float],
    f: wp.array2d[float],
    mass: wp.array[float],
    checked: wp.array2d[int],
    impact: wp.array3d[float],
    row: int,
):
    # The same let-off button, backcheck and felt stops as the concert action.
    w, i = wp.tid()
    k = 7 + i * 4
    j = k + 1
    h = k + 2
    s = k + 3
    compression = 23.0 * (q[w, k] - 0.060) - q[w, j]
    toe = float(0.0)
    if compression > 0.0:
        toe = wp.max(0.0, 0.085 * compression + 0.00032 * (23.0 * v[w, k] - v[w, j]))
    gap = q[w, h] - 1.28 * q[w, k]
    catch = float(0.0)
    if q[w, k] <= 0.012:
        checked[w, i] = 0
    elif impact[(row + STRIDE - 1) % STRIDE, w, i] > 0.035:
        checked[w, i] = 1
    if checked[w, i] == 2 or (checked[w, i] == 1 and gap < 0.0 and v[w, h] < 0.0):
        checked[w, i] = 2
        catch = wp.clamp(-5.0 * gap - 0.048 * (v[w, h] - 1.28 * v[w, k]), -0.45, 0.45)
    # The last tick of a captured block is still available at the next block boundary.
    impact[row, w, i] = 0.0
    impact[row, w, i + mass.shape[0]] = 0.0
    f[w, j] = toe
    f[w, k] = (
        -23.0 * toe - 1.28 * catch - 0.045 * wp.clamp(1.0 - (q[w, k] + 0.003) / 0.025, 0.0, 1.0) * wp.min(0.0, v[w, k])
    )
    f[w, h] = catch - 0.028 * wp.clamp(1.0 - q[w, h] / 0.035, 0.0, 1.0) * wp.min(0.0, v[w, h])
    # Lumped driving-point impedance at the wire. Radiation runs at 48 kHz after the rollout.
    f[w, s] = mass[i] * (9.81 - 1440000.0 * q[w, s] - 1200.0 * v[w, s])


def setup(xml, role):
    desk = "violin_1" if role == "violin" else role
    grip = json.loads((DIRECTORY / "agile-score/training/grip.json").read_text()) if desk == "drums" else None
    _, _, home, _, _, _, _ = station_pose(xml, desk, grip)
    if desk == "cello":
        # Orient the fixed arm support on the front of the upright instrument.
        _, _, pose, _, _, _, _ = station_pose(xml, "violin_1")
        violin_origin, violin_axes = string_frame(0)
        origin, axes = string_frame(3)
        turn = Rotation.from_matrix(axes @ violin_axes.T)
        home[:3] = origin + turn.apply(pose[:3] - violin_origin)
        home[3:7] = turn.as_quat(scalar_first=True)
    if desk == "drums":
        home[:3] += [-0.032, -0.010, 0.091]
    elif desk == "piano":
        home[:3] += [0.004, 0, 0.010]
    native, builder, _, ids, dofs, skins = hand_model(xml, home, desk, arm_only=True)
    if len(dofs) != (27 if grip else 7) or not np.array_equal(dofs[:7], np.arange(7)):
        raise ValueError("Expected the seven native Agile arm axes in order")
    if desk == "piano":
        voices, keys = add_piano(builder, key_range=PIANO_KEYS)
        pitches = list(PIANO_KEYS)
        receivers = [v.receiver for v in voices] + keys
        players = {v.exciter: i for i, v in enumerate(voices)}
        players.update(dict.fromkeys(skins, -2))
    else:
        pitches, voices, exciters, _ = add_workstation(builder, native, home, desk, skins, grip, kit=PRACTICE_KIT)
        receivers = [v.receiver for v in voices]
        players = dict.fromkeys(exciters, -2)
    use_rigid_contacts(builder)
    return builder, home, ids, pitches, voices, receivers, players


class InvalidRollout(RuntimeError):
    """The solver reported an overflow or a nonfinite state in a practice batch."""


class Practice:
    """One instrument per batch, with independent contact and joint histories in every world."""

    def __init__(self, xml, role, worlds):
        self.role = role
        self.worlds = worlds
        b, self.home, self.ids, self.pitches, voices, receivers, players = setup(xml, role)
        self.plucked = role == "violin" or role in QUARTET
        self.grasp = wp.zeros((worlds, 20, 3))
        if role == "drums":
            b.joint_q[7:27] = [0.82 * v for v in b.joint_q[7:27]]
        self.finger_limits = wp.array(np.asarray(b.joint_effort_limit[7:27], dtype=np.float32), dtype=float)
        self.limits = np.array(b.joint_effort_limit[:7], dtype=np.float32)
        if role == "drums":
            self.wrist = next(i for i, name in enumerate(b.body_label) if name.endswith("/r_wrist"))
            self.tool = b.body_label.index("drums/right_stick")
            self.grip_center = np.asarray(
                json.loads((DIRECTORY / "agile-score/training/grip.json").read_text())["grip_in_palm_m"]
            )
        scene = newton.ModelBuilder()
        scene.replicate(b, worlds)
        model = scene.finalize(device="cuda:0")
        solver = newton.solvers.SolverMuJoCo(
            model,
            integrator="implicitfast",
            # Resolve sliding at the loaded finger contacts with an elliptic friction cone.
            cone="elliptic" if role == "drums" else None,
            impratio=10.0 if role == "drums" else None,
            nconmax=256 if role == "drums" else 96,
            njmax=640 if role == "drums" else 384,
            iterations=48 if role == "drums" else 24,
        )
        self.solver = solver
        state = model.state()
        self.state = state
        ctrl = model.control()
        self.q = state.joint_q.reshape((worlds, -1))
        self.v = state.joint_qd.reshape((worlds, -1))
        self.effort = ctrl.joint_f.reshape((worlds, -1))
        self.initial = self.q.numpy().copy()
        self.rest = wp.array(self.initial[0, :7], dtype=float)
        self.bounds = wp.array(self.limits, dtype=float)
        self.weights = wp.zeros((7, 15))
        self.drive = wp.zeros((STRIDE, worlds, 7))
        self.loads = wp.zeros((STRIDE, worlds, len(receivers)))
        self.checked = wp.zeros((worlds, len(voices)), dtype=int)
        self.mass = wp.array([float(v.modes.port_mass) for v in voices], dtype=float)
        mj, data = solver.mjw_model, solver.mjw_data
        mapping = solver.mjc_geom_to_newton_shape.numpy()[0]
        ports = {s: i for i, s in enumerate(receivers)}
        self.port = wp.array([ports.get(int(s), -1) for s in mapping], dtype=int)
        self.player = wp.array([players.get(int(s), -1) for s in mapping], dtype=int)
        self.contact_ids = wp.array(np.arange(data.contact.geom.shape[0], dtype=np.int32), dtype=int)
        self.forces = wp.empty(len(self.contact_ids), dtype=wp.spatial_vector)
        self.obs = solver.observables({solver.ObservableKind.OVERFLOW})
        self.flags = wp.zeros_like(self.obs.overflow)
        self.model = model
        self.ctrl = ctrl
        self.reset()
        with wp.ScopedCapture(device="cuda:0") as capture:
            if role != "piano":
                self.loads.zero_()
            for t in range(STRIDE):
                wp.launch(
                    act, (worlds, 7), [self.q, self.v, self.rest, self.weights, self.drive, self.bounds, self.effort, t]
                )
                if role == "drums":
                    wp.launch(close_hand, (worlds, 20), [self.q, self.v, self.grasp, self.finger_limits, self.effort])
                if role == "piano":
                    wp.launch(
                        action_load,
                        (worlds, len(voices)),
                        [self.q, self.v, self.effort, self.mass, self.checked, self.loads, t],
                    )
                solver.step(state, state, ctrl, None, 1 / HZ, observables=self.obs)
                wp.launch(accumulate_flags, len(self.flags), [self.obs.overflow, self.flags])
                mjw.contact_force(mj, data, self.contact_ids, False, self.forces)
                wp.launch(
                    record,
                    len(self.forces),
                    [
                        data.nacon,
                        data.contact.worldid,
                        data.contact.geom,
                        self.forces,
                        self.port,
                        self.player,
                        self.loads,
                        t,
                    ],
                )
        self.graph = capture.graph

    def reset(self, q=None, v=None):
        self.solver.reset(self.state)
        self.flags.zero_()
        self.checked.zero_()
        self.loads.zero_()
        self.q.assign(self.initial if q is None else q)
        if v is None:
            self.v.zero_()
        else:
            self.v.assign(v)
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)

    def run(self, drive, weights, *, trace=False, reject_individually=False):
        self.reset()
        self.weights.assign(np.asarray(weights, dtype=np.float32))
        forces = []
        states = []
        effort = []
        poses = []
        for block in drive.reshape(-1, STRIDE, self.worlds, 7):
            self.drive.assign(block.astype(np.float32))
            wp.capture_launch(self.graph)
            forces.append(self.loads.numpy())
            if self.role == "drums":
                poses.append(self.state.body_q.numpy().reshape(self.worlds, -1, 7)[:, [self.wrist, self.tool]])
            if trace:
                states.append(self.q.numpy())
                effort.append(self.effort.numpy()[:, :7])
        flags = self.flags.numpy()
        self.invalid = (flags[:-1] != 0) | ~np.isfinite(self.q.numpy()).all(axis=1)
        if flags[-1] or self.invalid.all() or (self.invalid.any() and not reject_individually):
            raise InvalidRollout("Invalid Newton trajectory or solver capacity exceeded")
        if poses:
            pairs = np.array(poses)
            if self.invalid.any():
                # Remove failed independent worlds before converting their quaternions.
                pairs[:, self.invalid] = [0, 0, 0, 0, 0, 0, 1]
            delta = pairs[:, :, :, :3].copy()
            for i, center in enumerate((self.grip_center, GRIP)):
                rot = Rotation.from_quat(pairs[:, :, i, 3:].reshape(-1, 4))
                delta[:, :, i] += rot.apply(center).reshape(-1, self.worlds, 3)
            palm = Rotation.from_quat(pairs[:, :, 0, 3:].reshape(-1, 4))
            self.shaft = palm.inv().apply(rot.apply([1, 0, 0])).reshape(-1, self.worlds, 3)
            self.slip = np.linalg.norm(delta[:, :, 0] - delta[:, :, 1], axis=2)
        return np.concatenate(forces), np.asarray(states), np.asarray(effort)
