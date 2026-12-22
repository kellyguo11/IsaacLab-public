# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Native Agile manipulation at supported quartet instruments and a free-mallet percussion station."""

import xml.etree.ElementTree as ET
from types import SimpleNamespace

import mujoco
import mujoco_warp as mjw
import newton
import numpy as np
import warp as wp
from agile_keybed import use_rigid_contacts
from instruments import add_drum, pose
from lutherie import add_strings
from players import ARM_JOINTS, add_drumstick
from posture import OPEN_MIDI, QUARTET, string_frame, string_modes, string_offsets
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

# Collision geometry of the collared stick is shared with the concert kit.
GRIP = np.array([0.0, 0.043, -0.078])
AXIS = np.array([1.0, 0.0, 0.0])
HEAD = GRIP + 0.18 * AXIS
KIT = {
    38: ("snare", (0.34, 0.00, 0.6152), 0.150, "snare"),
    45: ("floor_tom", (0.46, -0.30, 0.6052), 0.155, "drum"),
    51: ("ride", (0.62, -0.177, 0.6602), 0.182, "ride"),
}


def contact_points(desk):
    if desk == "drums":
        aim = {38: (0.02, -0.099, 0), 45: (-0.073, 0.094, 0), 51: (-0.145, 0.017, 0)}
        return {p: np.asarray(c) + aim[p] for p, (_, c, _, _) in KIT.items()}
    idx = QUARTET.index(desk)
    origin, axes = string_frame(idx)
    return {p: origin + axes[:, 1] * dy for p, dy in zip(OPEN_MIDI[idx], string_offsets(idx), strict=True)}


def hand_model(xml, q, desk, *, arm_only=False, active_index=False, both_hands=False):
    """Register native articulated inertias and the playing hand collision meshes."""
    native = mujoco.MjModel.from_xml_path(str(xml))
    root = ET.parse(xml).getroot()
    for kind in ("asset", "actuator", "custom", "sensor", "contact", "keyframe"):
        for node in root.findall(kind):
            root.remove(node)
    for body in root.iter("body"):
        for geom in [*body.findall("geom"), *body.findall("site")]:
            body.remove(geom)
    pelvis = root.find("worldbody/body")
    pelvis.set("pos", " ".join(map(str, q[:3])))
    pelvis.set("quat", " ".join(map(str, q[3:7])))
    if arm_only:
        # Weld the inactive joints in their starting posture, retaining hand mass and collision frames.
        for body in root.iter("body"):
            joint = body.find("joint")
            if joint is None or (desk == "drums" and joint.get("name").startswith("r_")):
                continue
            if active_index and joint.get("name").startswith("r_index_finger_"):
                continue
            if joint.get("name") in {"right_" + n + "_joint" for n in ARM_JOINTS}:
                continue
            idx = native.joint(joint.get("name")).id
            rot = Rotation.from_quat(native.body_quat[native.jnt_bodyid[idx]], scalar_first=True)
            delta = Rotation.from_rotvec(q[native.jnt_qposadr[idx]] * native.jnt_axis[idx])
            pivot = native.jnt_pos[idx]
            pos = native.body_pos[native.jnt_bodyid[idx]] + rot.apply(pivot - delta.apply(pivot))
            body.set("pos", " ".join(map(str, pos)))
            body.set("quat", " ".join(map(str, (rot * delta).as_quat(scalar_first=True))))
            body.remove(joint)
    b = newton.ModelBuilder()
    b.add_mjcf(ET.tostring(root, encoding="unicode"), floating=False, parse_sites=False)
    links = {s.rsplit("/", 1)[-1]: i for i, s in enumerate(b.body_label)}
    motors = {j: i for i, (j, _) in enumerate(native.actuator_trnid)}
    qids = []
    dofs = []
    for j, label in enumerate(b.joint_label):
        if b.joint_type[j] != newton.JointType.REVOLUTE:
            continue
        name = label.rsplit("/", 1)[-1]
        jid = native.joint(name).id
        dof = b.joint_qd_start[j]
        ix = native.jnt_qposadr[jid]
        qids.append(ix)
        dofs.append(dof)
        b.joint_q[b.joint_q_start[j]] = b.joint_target_q[dof] = float(q[ix])
        b.joint_target_ke[dof] = b.joint_target_kd[dof] = 0.0
        b.joint_target_mode[dof] = int(newton.JointTargetMode.NONE)
        b.joint_effort_limit[dof] = float(native.actuator_forcerange[motors[jid], 1])
    cfg = newton.ModelBuilder.ShapeConfig(density=0, mu=1.0, ke=6e4, kd=50, gap=0, margin=0)
    skins = []
    for g in np.flatnonzero(native.geom_group == 3):
        name = native.body(native.geom_bodyid[g]).name
        if not name.startswith(("l_", "r_") if both_hands else "r_") or (
            desk != "drums" and not name.endswith("_tip_sensor_frame")
        ):
            continue
        mi = native.geom_dataid[g]
        if mi < 0:
            continue
        v, f = native.mesh_vertadr[mi], native.mesh_faceadr[mi]
        mesh = newton.Mesh(
            native.mesh_vert[v : v + native.mesh_vertnum[mi]],
            native.mesh_face[f : f + native.mesh_facenum[mi]].ravel(),
            compute_inertia=False,
        )
        geom = b.add_shape_mesh(
            links[name],
            mesh=mesh,
            cfg=cfg,
            xform=wp.transform(native.geom_pos[g], np.roll(native.geom_quat[g], -1)),
            label=name,
        )
        for old in skins:
            b.add_shape_collision_filter_pair(old, geom)
        skins.append(geom)
    return native, b, links, np.array(qids), np.array(dofs), skins


def add_workstation(b, native, q, desk, skins, grip, *, kit=KIT):
    if desk == "drums":
        data = mujoco.MjData(native)
        data.qpos[:] = q
        mujoco.mj_kinematics(native, data)
        wrist = native.body("r_wrist").id
        angle = Rotation.from_matrix(data.xmat[wrist].reshape(3, 3))
        hand = SimpleNamespace(side="right", grip=GRIP, offset=HEAD, stick_axis=AXIS)
        add_drumstick(b, hand)
        center = np.asarray(grip["grip_in_palm_m"]) if grip else GRIP
        b.body_q[hand.tool] = wp.transform(data.xpos[wrist] + angle.apply(center - GRIP), angle.as_quat())
        b.add_articulation([b.add_joint_free(hand.tool, label="stick_free")])
        voices = [add_drum(b, name, center, r, hand.tip, family) for name, center, r, family in kit.values()]
        return list(kit), voices, [hand.tip, hand.core], hand.tool
    idx = QUARTET.index(desk)
    origin, axes = string_frame(idx)
    rotation = Rotation.from_matrix(axes).as_quat()
    case = b.add_link(xform=wp.transform(origin, rotation), label=desk + "/instrument_case")
    joints = [b.add_joint_fixed(-1, case, parent_xform=wp.transform(origin, rotation))]
    for j, dy in enumerate(string_offsets(idx)):
        modes = string_modes(idx, j)
        at = origin + axes[:, 1] * dy
        link = b.add_link(
            xform=wp.transform(at, rotation),
            mass=modes.contact_mass,
            inertia=np.eye(3) * 1e-7,
            lock_inertia=True,
            label=f"{desk}/wire_{j}",
        )
        coord = b.add_joint_prismatic(
            case,
            link,
            parent_xform=pose(0, dy, 0),
            axis=(0, 0, 1),
            stiffness=modes.support_k + modes.coupling_k,
            damping=1.2 * modes.support_k / 1200 + 2 * modes.decay[0] * modes.contact_mass,
            label=f"port_{j}",
        )
        joints.append(coord)
    b.add_articulation(joints)
    return list(OPEN_MIDI[idx]), add_strings(b, idx, 0, skins[0]), skins, None


@wp.kernel
def read_impacts(
    n: wp.array[int],
    geoms: wp.array[wp.vec2i],
    forces: wp.array[wp.spatial_vector],
    ports: wp.array[int],
    players: wp.array[int],
    record: wp.array2d[float],
    row: int,
):
    c = wp.tid()
    if c < n[0]:
        a = geoms[c][0]
        b = geoms[c][1]
        if ports[a] >= 0 and players[b] != 0:
            wp.atomic_add(record, row, ports[a], forces[c][0])
        if ports[b] >= 0 and players[a] != 0:
            wp.atomic_add(record, row, ports[b], forces[c][0])


@wp.kernel
def accumulate_flags(step: wp.array[int], history: wp.array[int]):
    world = wp.tid()
    history[world] = history[world] | step[world]


@wp.kernel
def accelerate(
    reference: wp.array3d[float],
    q: wp.array[float],
    v: wp.array[float],
    gains: wp.array[float],
    acc: wp.array2d[float],
    row: int,
):
    j = wp.tid()
    gain = gains[j]
    acc[0, j] = (
        reference[row, j, 2] + 2.0 * gain * (reference[row, j, 1] - v[j]) + gain * gain * (reference[row, j, 0] - q[j])
    )


@wp.kernel
def apply_effort(
    mass_acc: wp.array2d[float],
    bias: wp.array2d[float],
    passive: wp.array2d[float],
    limits: wp.array[float],
    out: wp.array[float],
):
    j = wp.tid()
    out[j] = wp.clamp(mass_acc[0, j] + bias[0, j] - passive[0, j], -limits[j], limits[j])


def play_contacts(xml, desk, q, rate, output, device, grip):
    """Simulate bounded motor tracking and record only the designated physical excitation contacts."""
    if device != "cuda:0":
        raise ValueError("Agile practice stations use MJWarp on cuda:0")
    native, b, links, qids, dofs, skins = hand_model(xml, q[0], desk)
    pitches, voices, exciters, tool = add_workstation(b, native, q[0], desk, skins, grip)
    use_rigid_contacts(b)
    if grip and tool is not None:
        for name in grip["names"]:
            joint = next(j for j, s in enumerate(b.joint_label) if s.endswith("/" + name))
            dof = b.joint_qd_start[joint]
            b.joint_target_ke[dof] = 12.0
            b.joint_target_kd[dof] = 0.09
            b.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
            b.joint_q[b.joint_q_start[joint]] *= 0.82
    model = b.finalize(device=device)
    solver = newton.solvers.SolverMuJoCo(model, integrator="implicitfast", nconmax=512, njmax=2048, iterations=35)
    mj, data = solver.mjw_model, solver.mjw_data
    state = model.state()
    ctrl = model.control()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    obs = solver.observables({solver.ObservableKind.OVERFLOW})
    overflow = wp.zeros_like(obs.overflow)
    mapping = solver.mjc_geom_to_newton_shape.numpy()[0]
    receivers = {v.receiver: i for i, v in enumerate(voices)}
    ports = wp.array([receivers.get(int(s), -1) for s in mapping], dtype=int, device=device)
    players = wp.array([int(s in exciters) for s in mapping], dtype=int, device=device)
    ids = wp.array(np.arange(data.contact.geom.shape[0], dtype=np.int32), device=device)
    force = wp.empty(len(ids), dtype=wp.spatial_vector, device=device)
    stride = 1200 // rate
    chunk = wp.zeros((stride, len(voices)), device=device)
    ref = wp.empty((stride, len(dofs), 3), dtype=float, device=device)
    gains = wp.array(
        [55.0 if native.joint(int(native.dof_jntid[i - 1])).name.startswith(("r_", "l_")) else 95.0 for i in qids],
        dtype=float,
        device=device,
    )
    effort_limits = np.asarray(b.joint_effort_limit)[dofs].copy()
    # The learned grasp uses implicit native joint drives, exactly as in the handover search.
    effort_limits[np.asarray(b.joint_target_ke)[dofs] > 0] = 0.0
    limits = wp.array(effort_limits, dtype=float, device=device)
    acc = wp.zeros((1, mj.nv), device=device)
    mass_acc = wp.empty_like(acc)
    # Initialize the native MJWarp inertia at the registered handover pose, including any free body.
    mjw.forward(mj, data)
    # Capture each mechanical substep, including the solved contact force.
    with wp.ScopedCapture(device=device) as capture:
        chunk.zero_()
        for t in range(stride):
            wp.launch(accelerate, len(dofs), [ref, state.joint_q, state.joint_qd, gains, acc, t], device=device)
            mjw.mul_m(mj, data, mass_acc, acc)
            wp.launch(
                apply_effort,
                len(dofs),
                [mass_acc, data.qfrc_bias, data.qfrc_passive, limits, ctrl.joint_f],
                device=device,
            )
            solver.step(state, state, ctrl, None, 1 / 1200, observables=obs)
            wp.launch(accumulate_flags, len(overflow), [obs.overflow, overflow], device=device)
            mjw.contact_force(mj, data, ids, False, force)
            wp.launch(
                read_impacts, len(ids), [data.nacon, data.contact.geom, force, ports, players, chunk, t], device=device
            )
    history = np.zeros(((len(q) - 1) * stride, len(voices)), np.float32)
    times = np.arange(len(q)) / rate
    actual = q[:, qids]
    spline = CubicHermiteSpline(times, actual, np.gradient(actual, axis=0) * rate)
    ticks = np.arange(len(history)) / 1200
    reference = (
        np.stack([spline(ticks, k) for k in range(3)], axis=-1).astype(np.float32).reshape(-1, stride, len(dofs), 3)
    )
    joint_history = []
    slip = []
    head = []
    axis = []
    if tool is not None:
        wrist = native.body("r_wrist").id
        kin = mujoco.MjData(native)
        axes = np.array([native.joint("right_" + name + "_joint").dofadr[0] for name in ARM_JOINTS])
        motor = np.array([np.flatnonzero(qids == j + 1)[0] for j in axes])
        nominal = np.asarray(grip["grip_in_palm_m"] if grip else GRIP) + 0.18 * AXIS
        measured_offset = nominal.copy()
        correction = np.zeros(len(axes))
        jac = np.zeros((3, native.nv))
    for j, block in enumerate(reference):
        if tool is not None:
            kin.qpos[:] = q[j]
            mujoco.mj_kinematics(native, kin)
            mujoco.mj_comPos(native, kin)
            frame = kin.xmat[wrist].reshape(3, 3)
            point = kin.xpos[wrist] + frame @ measured_offset
            mujoco.mj_jac(native, kin, jac, None, point, wrist)
            matrix = jac[:, axes]
            change = matrix.T @ np.linalg.solve(
                matrix @ matrix.T + 0.001 * np.eye(3), frame @ (nominal - measured_offset)
            )
            correction += 0.22 * (np.clip(change, -0.45, 0.45) - correction)
            block[:, motor, 0] += correction
        ref.assign(block)
        wp.capture_launch(capture.graph)
        history[j * stride : (j + 1) * stride] = chunk.numpy()
        if overflow.numpy().any():
            raise RuntimeError("Newton reported a practice station solver error")
        measured = state.joint_q.numpy()
        if not np.isfinite(measured).all():
            raise RuntimeError("Nonfinite Agile state")
        joint_history.append(measured)
        if tool is not None:
            pose = state.body_q.numpy()[[tool, links["r_wrist"]]]
            centers = pose[:, :3] + Rotation.from_quat(pose[:, 3:]).apply(
                np.array([GRIP, grip["grip_in_palm_m"] if grip else GRIP])
            )
            slip.append(np.linalg.norm(centers[0] - centers[1]))
            stick_rot = Rotation.from_quat(pose[0, 3:])
            head.append(pose[0, :3] + stick_rot.apply(HEAD))
            measured_offset = Rotation.from_quat(pose[1, 3:]).inv().apply(head[-1] - pose[1, :3])
            axis.append(stick_rot.apply(AXIS))
            if slip[-1] > 0.05:
                break
    history = history[: len(joint_history) * stride]
    np.savez_compressed(
        output / "contacts.npz",
        hz=1200,
        pitches=pitches,
        force=history,
        tool_slip_m=slip,
        joint_q=np.array(joint_history),
        joint_rate=rate,
        head_m=head,
        shaft_axis=axis,
    )
    return dict(zip(pitches, history.T, strict=True)), 1 / 1200
