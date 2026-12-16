# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Track a retargeted concert with the native SN inertias, joint ranges and motor torque limits."""

import xml.etree.ElementTree as ET

import mujoco
import newton
import numpy as np
from agile_clearance import QUARTET
from scipy.interpolate import CubicHermiteSpline


def robot_joints(builder, source, solver):
    """Match Newton's motor coordinates to the 71 torque-limited joints in the native SN."""
    mapping = []
    for j, label in enumerate(builder.joint_label):
        if "/" in label and builder.joint_type[j] == newton.JointType.REVOLUTE:
            mapping.append((builder.joint_q_start[j], source.joint(label.rsplit("/", 1)[-1]).id))
    ids = np.array([j for _, j in sorted(mapping)])
    motor = {joint: i for i, (joint, _) in enumerate(source.actuator_trnid)}
    limits = source.actuator_forcerange[[motor[j] for j in ids], 1]
    if len(ids) != 71 or np.any(limits <= 0):
        raise ValueError("Expected ONE SN's 71 torque-limited revolute joints")
    # The solver's joint indices follow the Newton articulation, including fixed links
    # removed by MuJoCo. Check this correspondence before inverse dynamics or reading angles.
    if not all(solver.mj_model.joint(i).name.endswith("_" + source.joint(j).name) for i, j in enumerate(ids)):
        raise RuntimeError("Newton/MuJoCo joint order differs")
    return ids, limits


def simulate_player(job, *, piano_device="cpu"):
    role, xml, stage, out = job
    keybed = role == "piano"
    source = mujoco.MjModel.from_xml_path(str(xml))
    with np.load(out / (role + "-targets.npz")) as fit:
        reference = fit["qpos"]
        fps = float(fit["fps"])
        has_sticks = role == "drums" and "clearance_m" in fit
    root = ET.parse(xml).getroot()
    # The source concert fixes each pelvis to its station. Preserve the native inertias
    # and add the playing contacts separately from the presentation geometry.
    for kind in ("asset", "actuator", "custom", "sensor", "contact", "keyframe"):
        for element in root.findall(kind):
            root.remove(element)
    for body in root.iter("body"):
        for element in [*body.findall("geom"), *body.findall("site")]:
            body.remove(element)
    pelvis = root.find("worldbody/body")
    pelvis.set("pos", " ".join(map(str, reference[0, :3])))
    pelvis.set("quat", " ".join(map(str, reference[0, 3:7])))
    builder = newton.ModelBuilder()
    builder.add_mjcf(ET.tostring(root, encoding="unicode"), floating=False, parse_sites=False)
    if keybed:
        from agile_keybed import add_keybed

        voices, keys, skins = add_keybed(builder, source)
    sticks = None
    if has_sticks:
        from agile_sticks import StickContacts

        sticks = StickContacts(builder, source, stage)
    gpu_piano = keybed and piano_device != "cpu"
    model = builder.finalize(device=piano_device if keybed else "cpu")
    solver = newton.solvers.SolverMuJoCo(
        model,
        use_mujoco_cpu=not gpu_piano,
        **({"njmax": 2048, "nconmax": 512} if gpu_piano else {}),
        integrator="implicitfast",
        disable_contacts=not (keybed or has_sticks),
        update_data_interval=0 if has_sticks else None,
    )
    ids, limits = robot_joints(builder, source, solver)
    qmap = source.jnt_qposadr[ids]
    q = reference[:, qmap]
    dt = 1 / (1200 if keybed else 960 if sticks else 480)
    substeps = round(1 / (dt * fps))
    if not np.isclose(substeps * dt * fps, 1):
        raise ValueError("The tracking rate must be a multiple of the recording rate")
    times = np.arange(len(q)) / fps
    vel = np.gradient(q, axis=0) * fps
    path = CubicHermiteSpline(times, q, vel)
    ticks = np.arange((len(q) - 1) * substeps + 1) * dt
    if sticks:
        sticks.bind(solver, ticks)
    target = path(ticks)
    speed = path(ticks, 1)
    acceleration = path(ticks, 2)
    stiffness = np.full(len(ids), 112.0)
    if sticks:
        # The gripped mallet can deflect the hand. Limit finger effort and
        # acceleration feedforward during a rapid transfer between kit pieces.
        finger = np.array([source.joint(j).name.startswith(("r_", "l_")) for j in ids])
        stiffness[finger] = 48.0
        limits[finger] = np.minimum(limits[finger], 0.35)
        acceleration[:, finger] *= 0.15
    if keybed:
        for i, j in enumerate(ids):
            name = source.joint(j).name
            if name.startswith("r_") or (
                name.startswith("right_") and any(part in name for part in ("shoulder", "elbow", "wrist"))
            ):
                stiffness[i] = 52.0
    state, next_state = model.state(), model.state()
    initial = state.joint_q.numpy()
    initial[: len(ids)] = q[0]
    state.joint_q.assign(initial)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    mj_model, data = solver.mj_model, solver.mj_data
    control = model.control()
    torque = np.empty(mj_model.nv)
    gpu = None
    grand = None
    if keybed:
        from agile_keybed import GrandRecording

        grand = GrandRecording(solver, control, builder, voices, keys, skins, len(ids), len(ticks))

    if gpu_piano:
        from agile_gpu_piano import GpuPiano

        gpu = GpuPiano(solver, grand, state, next_state, control, dt)
    else:
        data.qpos[: len(ids)] = q[0]
        mujoco.mj_forward(mj_model, data)

    measured = reference.copy()
    physics_q = np.repeat(reference[:1], len(ticks), axis=0) if role in QUARTET or has_sticks else None
    max_ratio = np.zeros(len(ids))
    saturated = np.zeros(len(ids), dtype=int)
    for i in range(len(ticks) - 1):
        # Use the current generalized inertia and bias to turn the tracking acceleration into
        # joint efforts. Newton integrates the articulated state under bounded applied efforts.
        if gpu is None:
            position, velocity = data.qpos[: len(ids)], data.qvel[: len(ids)]
        else:
            position, velocity = state.joint_q.numpy()[: len(ids)], state.joint_qd.numpy()[: len(ids)]
        desired = acceleration[i] + 2 * stiffness * (speed[i] - velocity) + stiffness**2 * (target[i] - position)
        if gpu is None:
            data.qacc[: len(ids)] = desired
            mujoco.mj_rne(mj_model, data, 1, torque)
            torque += mj_model.dof_armature * data.qacc - data.qfrc_passive
        else:
            torque[: len(ids)] = gpu.inverse_dynamics(desired)
        ratio = np.abs(torque[: len(ids)]) / limits
        max_ratio = np.maximum(max_ratio, ratio)
        saturated += ratio > 1
        torque[: len(ids)] = np.clip(torque[: len(ids)], -limits, limits)
        if grand is not None:
            torque[len(ids) :] = grand.step_efforts(state)
        control.joint_f.assign(torque.astype(np.float32))
        if sticks:
            sticks.set_pose(i + 1)
        if gpu is None:
            solver.step(state, next_state, control, None, dt)
        else:
            gpu.step(i)
        if sticks:
            sticks.record(i + 1)
        state, next_state = next_state, state
        if grand is not None:
            grand.record(i + 1, state, gpu.loads() if gpu else None)
        if physics_q is not None:
            physics_q[i + 1, qmap] = state.joint_q.numpy()[: len(ids)]
        if (i + 1) % substeps == 0:
            measured[(i + 1) // substeps, qmap] = state.joint_q.numpy()[: len(ids)]
    if grand is not None:
        grand.save(out, dt)
    if not np.isfinite(measured).all():
        raise RuntimeError(f"Non-finite joint state at {role}")
    np.savez_compressed(
        out / (role + "-newton.npz"),
        qpos=measured,
        **({"physics_qpos": physics_q} if physics_q is not None else {}),
        fps=fps,
        dt=dt,
        **({"stick_normal_load_N": sticks.normal_load} if sticks else {}),
        joint_names=[source.joint(j).name for j in ids],
        saturation_ticks=saturated,
        peak_requested_torque_ratio=max_ratio,
    )
