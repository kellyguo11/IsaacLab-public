# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Couple the native Hand 2 and foot contacts to the concert grand and render its microphone signal."""

import itertools
from types import SimpleNamespace

import mujoco
import newton
import numpy as np
import warp as wp
from instruments import add_piano

KEY_RETURN_DAMPING = 0.045


def add_keybed(builder, native):
    """Build the checkpoint grand and pair its levers with the native hand and sole colliders."""
    # The original key inertias include the keytop, wooden lever and counterweight.
    # Collision-only shapes below must add no additional mass.
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, gap=0.0, margin=0.0, ke=6e4, kd=50, mu=0.6)
    from instruments import PIANO_Y
    from lutherie import grand_pedals

    skins = []
    lookup = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(builder.body_label)}
    for g in np.flatnonzero(native.geom_group == 3):
        name = native.body(native.geom_bodyid[g]).name
        if not name.endswith("_tip_sensor_frame"):
            continue
        mesh = native.geom_dataid[g]
        v, f = native.mesh_vertadr[mesh], native.mesh_faceadr[mesh]
        shell = newton.Mesh(
            native.mesh_vert[v : v + native.mesh_vertnum[mesh]],
            native.mesh_face[f : f + native.mesh_facenum[mesh]].ravel(),
            compute_inertia=False,
        )
        pose = wp.transform(wp.vec3(*native.geom_pos[g]), wp.quat(*np.roll(native.geom_quat[g], -1)))
        skins.append(builder.add_shape_mesh(lookup[name], mesh=shell, xform=pose, cfg=cfg, label=name))
    # Retain the manufacturer's sole capsules so either foot can drive the pedal hinges.
    for g in np.flatnonzero(native.geom_group == 3):
        name = native.body(native.geom_bodyid[g]).name
        if not name.endswith("_ankle_roll_link"):
            continue
        pose = wp.transform(wp.vec3(*native.geom_pos[g]), wp.quat(*np.roll(native.geom_quat[g], -1)))
        radius, length = native.geom_size[g, :2]
        skins.append(
            builder.add_shape_capsule(
                lookup[name], xform=pose, radius=radius, half_height=length, cfg=cfg, label=name + "_sole"
            )
        )
    for a, b in itertools.combinations(skins, 2):
        builder.add_shape_collision_filter_pair(a, b)
    voices, keys = add_piano(builder)
    grand_pedals(builder, PIANO_Y)
    use_rigid_contacts(builder)
    return voices, keys, skins


def use_rigid_contacts(builder):
    """Use MuJoCo contact on the same physical shapes without allocating hydroelastic SDF textures."""
    for i in range(builder.shape_count):
        builder.shape_flags[i] &= ~int(newton.ShapeFlags.HYDROELASTIC)
        builder.shape_sdf_target_voxel_size[i] = None
        builder.shape_sdf_max_resolution[i] = None


class GrandRecording:
    """Exchange forces between the rigid action and string modes and record the measured performance."""

    def __init__(self, solver, control, builder, voices, keys, skins, robot_dofs, count):
        from resonance import ModalContacts

        # NewtonWaves advances on a captured CUDA graph, alongside the rigid solver.
        backend = SimpleNamespace(control=control, model=SimpleNamespace(device="cuda:0"))
        self.modal = ModalContacts(backend, voices, builder)
        self.solver = solver
        self.shape = solver.mjc_geom_to_newton_shape.numpy()[0]
        self.to_key = {s: i for i, s in enumerate(keys)}
        self.to_wire = {v.receiver: (i, v.exciter) for i, v in enumerate(voices)}
        self.skins = {s: i for i, s in enumerate(skins[:10])}
        self.names = [builder.shape_label[s] for s in skins[:10]]
        self.joints = [label for label in builder.joint_label if "/" not in label]
        self.start = robot_dofs
        self.key_ids = [builder.joint_q_start[builder.joint_label.index(f"key_hinge_{i}")] for i in range(88)]
        self.angle = np.zeros((count, 88), dtype=np.float32)
        self.key_force = np.zeros_like(self.angle)
        self.wire_force = np.zeros_like(self.angle)
        self.closed = np.zeros_like(self.angle, dtype=bool)
        self.travel = np.zeros((count, len(self.joints)), dtype=np.float32)
        self.fingertip_force = np.zeros((count, len(self.skins)), dtype=np.float32)

    def step_efforts(self, state):
        pos, vel = state.joint_q.numpy(), state.joint_qd.numpy()
        self.modal.before_step(pos[self.modal.coords], vel[self.modal.dofs], pos, vel)
        # Dissipate the return stroke in the hammer-rest felt before the shank reaches
        # the hard lower stop. A bare stop can throw a released hammer back into its wire.
        height = pos[self.modal.hammer_coords]
        arrival_speed = np.minimum(0.0, vel[self.modal.hammer_dofs])
        compression = np.clip(1.0 - height / 0.035, 0, 1)
        self.modal.efforts[self.modal.hammer_dofs] -= 0.028 * compression * arrival_speed
        key_height = pos[self.modal.damper_coords]
        key_speed = np.minimum(0.0, vel[self.modal.key_dofs])
        key_felt = np.clip(1.0 - (key_height + 0.003) / 0.025, 0, 1)
        self.modal.efforts[self.modal.key_dofs] -= KEY_RETURN_DAMPING * key_felt * key_speed
        return self.modal.efforts[self.start :]

    def record(self, tick, state, loads=None):
        pos = state.joint_q.numpy()
        self.angle[tick] = pos[self.key_ids]
        self.travel[tick] = pos[self.start :]
        self.closed[tick, : len(self.modal.closed)] = self.modal.closed
        if loads is None:
            self.record_cpu_contacts(tick)
        else:
            self.key_force[tick], self.wire_force[tick], self.fingertip_force[tick] = loads
        self.modal.after_step(self.wire_force[tick].astype(float), None, pos[self.modal.coords])

    def record_cpu_contacts(self, tick):
        data = self.solver.mj_data
        force = np.empty(6)
        for c in range(data.ncon):
            g1, g2 = self.shape[data.contact.geom[c]]
            if g1 in self.skins or g2 in self.skins:
                skin, key = (g1, g2) if g1 in self.skins else (g2, g1)
                if key in self.to_key:
                    mujoco.mj_contactForce(self.solver.mj_model, data, c, force)
                    self.key_force[tick, self.to_key[key]] += force[0]
                    self.fingertip_force[tick, self.skins[skin]] += force[0]
            wire, hammer, sign = (g1, g2, -1) if g1 in self.to_wire else (g2, g1, 1)
            hit = self.to_wire.get(wire)
            if hit is not None and hammer == hit[1]:
                mujoco.mj_contactForce(self.solver.mj_model, data, c, force)
                self.wire_force[tick, hit[0]] += sign * (data.contact.frame[c].reshape(3, 3).T @ force[:3])[2]

    def save(self, output, dt):
        np.savez_compressed(
            output / "piano-contact.npz",
            key_angle=self.angle,
            key_force=self.key_force,
            wire_force=self.wire_force,
            closed=self.closed,
            fingertip_force=self.fingertip_force,
            skin_names=self.names,
            action=self.travel,
            joint_labels=self.joints,
            dt=dt,
        )


def record_piano(source, output, old_stem, motion, names, fps):
    """Replace the original piano geometry trajectories, microphone stem and key telemetry."""
    import json

    from acoustics import receive
    from instruments import PIANO_Y
    from lutherie import grand_pedals
    from radiation import RATE, render_voice
    from scipy.io import wavfile

    stage = newton.ModelBuilder()
    voices, _ = add_piano(stage)
    grand_pedals(stage, PIANO_Y)
    use_rigid_contacts(stage)
    model = stage.finalize(device="cpu")
    state = model.state()
    report = json.loads((source / "performance.json").read_text())
    with np.load(output / "piano-contact.npz") as trial:
        actions = trial["action"]
        joints = list(trial["joint_labels"])
        wire = trial["wire_force"]
        closed = trial["closed"]
        key_force = trial["key_force"]
        key_angle = trial["key_angle"]
        hz = round(1 / float(trial["dt"]))
    if stage.joint_label != joints:
        raise ValueError("Recorded grand action joint order differs from the model")
    bodies = [names.index(n) for n in stage.body_label]
    for frame in range(len(motion)):
        tick = min(round(frame * hz / fps), len(actions) - 1)
        state.joint_q.assign(actions[tick])
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        motion[frame, bodies] = state.body_q.numpy()
    with np.load(source / "telemetry.npz") as measured:
        angles = measured["instrument_q"]
        original_joints = list(measured["instrument_joints"])
        dt = float(measured["dt"])
    ticks = np.minimum(np.rint((np.arange(len(angles)) + 1) * dt * hz).astype(int), len(actions) - 1)
    match = [(i, original_joints.index(j)) for i, j in enumerate(joints) if j in original_joints]
    cols, dest = np.array(match).T
    angles[:, dest] = actions[ticks[:, None], cols]
    np.savez_compressed(output / "telemetry.npz", instrument_q=angles, instrument_joints=original_joints, dt=dt)
    sr, previous = wavfile.read(source / "jingle-bells.wav")
    stem_rate, original_piano = wavfile.read(old_stem)
    if sr != RATE or stem_rate != RATE or original_piano.shape != previous.shape:
        raise ValueError("Grand stem and source stereo concert must share a clock and length")
    fresh = np.zeros_like(previous)
    nt = int(np.ceil(len(fresh) / (RATE / hz)))
    for i in np.flatnonzero(abs(wire).max(axis=0) > 0.035):
        force = np.pad(wire[:, i], (0, max(0, nt - len(wire))))[:nt]
        damped = np.pad(closed[:, i], (0, max(0, nt - len(wire))), constant_values=True)[:nt]
        dry = render_voice(voices[i], force, hz, damped)
        receive(fresh, 0.32 * dry[: len(fresh)], voices[i].source, report["listener_xyz_m"])
    wavfile.write(output / "agile-grand.wav", sr, fresh)
    mix = previous - original_piano + fresh
    wavfile.write(output / "jingle-bells.wav", sr, mix)
    from acoustics import attacks

    hits = attacks(voices, wire, hz)
    available = set(range(len(hits)))
    errors = []
    for note in report["piano_notation"]:
        same = [i for i in available if hits[i]["voice"] == voices[note["voice"]].name]
        closest = min(same, key=lambda i: abs(hits[i]["time_s"] - note["time"]), default=None)
        if closest is not None and abs(hits[closest]["time_s"] - note["time"]) <= 0.12:
            errors.append(1000 * (hits[closest]["time_s"] - note["time"]))
            available.remove(closest)
    report.update(
        audio_peak=float(abs(mix).max()), recording="Agile ONE SN retarget with a newly performed grand piano"
    )
    report["agile_grand"] = dict(
        written=len(report["piano_notation"]),
        matched=len(errors),
        extra=len(available),
        median_abs_onset_ms=float(np.median(np.abs(errors))) if errors else None,
        peak_fingertip_normal_N=float(key_force.max()),
        max_key_angle_rad=float(key_angle.max()),
    )
    (output / "performance.json").write_text(json.dumps(report, indent=2) + "\n")
