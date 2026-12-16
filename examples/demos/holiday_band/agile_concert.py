# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Retarget a captured concert to the native Agile ONE SN and Wuji Hand 2 articulations."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
from agile_clearance import PELVIS_SHIFT, REST_POSE, regulate_player, verify_drumsticks, verify_quartet
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

DESKS = ("piano", "drums", "violin_1", "violin_2", "viola", "cello")
DIGITS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")


def landmarks(model, data, role, labels, poses):
    """Pair anatomical landmarks in world space, including distal skin and the shoe soles."""
    dest, local, targets, weights = [], [], [], []
    bodies = {label.split("/")[-1]: i for i, label in enumerate(labels) if label.startswith(role + "/")}

    def pair(body, offset, source, original_offset, weight):
        track = poses[:, bodies[source]]
        world = track[:, :3] + Rotation.from_quat(track[:, 3:]).apply(original_offset)
        if role == "piano" and body.startswith("r_"):
            # The Hand 2 skin extends past its sensor origin. Clear the neighboring
            # keytops with the resting fingers during a lateral transfer.
            world[:, 2] += 0.0025 if "index_finger" in body else 0.006
        if role in PELVIS_SHIFT and ("ankle" in body or "knee" in body):
            world[:, :2] += PELVIS_SHIFT[role][:2]
            if role == "cello":
                world[:, 1] += 0.135 if body.startswith("left") else -0.135
        dest.append(model.body(body).id)
        local.append(offset)
        targets.append(world)
        weights.append(weight)

    for side in ("left", "right"):
        prefix = side[0]
        # The neutral SN ankle's local frame is rotated relative to the G1 foot.
        ankle = side + "_ankle_roll_link"
        foot_rotation = data.xmat[model.body(ankle).id].reshape(3, 3)
        for x, y in ((-0.047, 0), (0.117, -0.024), (0.117, 0.024)):
            pair(ankle, foot_rotation.T @ [x, y, -0.032], ankle, [x, y, -0.035], 1.4)
        knee = side + "_knee_link"
        pair(knee, [0, 0, 0], knee, [0, 0, 0], 0.09)
        elbow = side + "_elbow_link"
        pair(elbow, [0, 0, 0], elbow, [0, 0, 0], 0.23)
        pair(prefix + "_wrist", [0, 0, 0], side + "_palm_link", [0, 0, 0.008], 0.28)
        for i, digit in enumerate(DIGITS, 1):
            finger = prefix + "_" + digit
            old = f"{side}_finger{i}_link"
            pair(finger + "_proximal", [0, 0, 0], old + "1", [0, 0, 0], 0.42)
            pair(finger + "_middle", [0, 0, 0], old + "3", [0, 0, 0], 0.25)
            # The old sensor cap is on +Z. Hand 2 distal skins extend along local -Z.
            weight = 4 if role == "piano" and i == 2 else 1.4 if i < 4 else 0.85
            pair(finger + "_tip_sensor_frame", [0, 0, -0.026], old + "4", [-0.001, 0, 0.029], weight)
    return np.array(dest), np.array(local), np.stack(targets, axis=1), np.array(weights)


def fit_player(job):
    """Fit bounded hinge angles, warm-starting each new sample from the previous pose."""
    role, xml, source, out = job
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    all_labels = json.loads((source / "stage.json").read_text())["bodies"]
    original_ids = [i for i, name in enumerate(all_labels) if name.startswith(role + "/")]
    labels = [all_labels[i] for i in original_ids]
    with np.load(source / "body-poses.npz") as take:
        poses = take["world_xyzw"][:, original_ids]
        fps = float(take["fps"])
        if role == "piano":
            # Sample the striking hand at 120 Hz; fast attacks can lie between two 30 Hz frames.
            high = take["piano_world_xyzw"]
            rate = float(take["piano_fps"])
            ratio = 4
            last = (len(poses) - 1) * ratio
            u = np.arange(last + 1) / ratio
            i = u.astype(int)
            a = poses[i]
            b = poses[np.minimum(i + 1, len(poses) - 1)]
            sign = np.sum(a[:, :, 3:] * b[:, :, 3:], axis=2) < 0
            b[:, :, 3:] *= np.where(sign, -1, 1)[:, :, None]
            poses = a + (b - a) * (u - i)[:, None, None]
            poses[:, :, 3:] /= np.linalg.norm(poses[:, :, 3:], axis=2, keepdims=True)
            fps *= ratio
            poses[:, [original_ids.index(i) for i in take["piano_bodies"]]] = high[
                np.minimum(np.rint(np.arange(last + 1) * rate / fps).astype(int), len(high) - 1)
            ]
    dest, offsets, targets, weights = landmarks(model, data, role, labels, poses)
    pelvis = next(i for i, name in enumerate(labels) if name.startswith(role + "/") and name.endswith("/pelvis"))
    data.qpos[:3] = poses[0, pelvis, :3] + [0, 0, 0.008]
    if role in PELVIS_SHIFT:
        data.qpos[:3] += PELVIS_SHIFT[role]
    if role == "drums":
        data.qpos[0] += 0.040
        data.qpos[model.jnt_qposadr[model.joint("waist_pitch_joint").id]] = 0.24
    data.qpos[3:7] = np.roll(poses[0, pelvis, 3:], 1)
    if role in REST_POSE:
        measured = Rotation.from_quat(poses[0, pelvis, 3:])
        data.qpos[3:7] = np.roll((measured * Rotation.from_euler("z", REST_POSE[role][0])).as_quat(), 1)
    del poses
    active = [j for j in range(1, model.njnt) if not model.joint(j).name.startswith(("waist", "head"))]
    active = np.array(active)
    qids = model.jnt_qposadr[active]
    bounds = model.jnt_range[active]
    # Only ancestral hinges can move a landmark. Their translational Jacobian is axis x lever arm.
    mask = np.zeros((len(dest), len(active)), dtype=bool)
    for k, body in enumerate(dest):
        while body:
            mask[k] |= model.jnt_bodyid[active] == body
            body = model.body_parentid[body]
    q = data.qpos[qids].copy()
    for i, j in enumerate(active):
        name = model.joint(j).name
        if "knee" in name:
            q[i] = 1.5 if role in ("piano", "drums", "cello") else 0.35
        if "hip_pitch" in name and role in ("piano", "drums", "cello"):
            q[i] = -1.4
        if "elbow" in name or name.endswith(("_pip", "_dip", "_mcp_flex")):
            q[i] = 0.45
    # Point the optical head toward the working area while the torso remains at its fixture.
    data.qpos[model.jnt_qposadr[model.joint("head_pitch_joint").id]] = 0.22
    if role in REST_POSE:
        for joint, value in zip(("head_pitch_joint", "head_yaw_joint"), REST_POSE[role][1:], strict=True):
            data.qpos[model.jnt_qposadr[model.joint(joint).id]] = value
    angles = np.empty((len(targets), model.nq))
    errors = []
    joint_names = [model.joint(j).name for j in active]
    limbs = []
    for side in ("left", "right"):
        for leg in (True, False):
            cols = np.array(
                [
                    i
                    for i, name in enumerate(joint_names)
                    if name.startswith((side + "_", side[0] + "_"))
                    and any(part in name for part in ("hip", "knee", "ankle")) == leg
                ]
            )
            rows = np.flatnonzero(mask[:, cols].any(axis=1))
            limbs.append((rows, cols))
            if leg:
                continue
            # Disambiguate wrist flips on the tool hands before following the time series.
            # Evaluate several shoulder and wrist configurations against the actual first grasp.
            joints = active[cols]
            bodies = dest[rows]
            local = offsets[rows]
            prior_weight = np.array([0.006 if "shoulder" in joint_names[c] else 0.001 for c in cols])
            prior = q[cols].copy()

            def residual(x):
                data.qpos[qids[cols]] = x
                mujoco.mj_kinematics(model, data)
                point = data.xpos[bodies] + np.einsum("nij,nj->ni", data.xmat[bodies].reshape(-1, 3, 3), local)
                return np.r_[((point - targets[0, rows]) * weights[rows, None]).ravel(), prior_weight * (x - prior)]

            def jacobian(x):
                data.qpos[qids[cols]] = x
                mujoco.mj_kinematics(model, data)
                point = data.xpos[bodies] + np.einsum("nij,nj->ni", data.xmat[bodies].reshape(-1, 3, 3), local)
                jac = np.cross(data.xaxis[joints], point[:, None] - data.xanchor[joints])
                jac *= (mask[np.ix_(rows, cols)] * weights[rows, None])[:, :, None]
                return np.vstack([jac.transpose(0, 2, 1).reshape(-1, len(cols)), np.diag(prior_weight)])

            bounds_arm = bounds[cols].T
            arm = np.array([joint_names[c].startswith(side + "_") for c in cols])
            rng = np.random.default_rng(12)
            best = None
            for attempt in range(12):
                seed = prior.copy()
                if attempt:
                    seed[arm] = rng.uniform(bounds_arm[0, arm], bounds_arm[1, arm])
                fit = least_squares(residual, seed, jac=jacobian, bounds=bounds_arm, max_nfev=90, ftol=1e-7)
                if best is None or fit.cost < best.cost:
                    best = fit
            q[cols] = best.x
    for n, goal in enumerate(targets):
        previous = q.copy()
        for _ in range(65 if n == 0 else 7):
            data.qpos[qids] = q
            mujoco.mj_kinematics(model, data)
            points = data.xpos[dest] + np.einsum("nij,nj->ni", data.xmat[dest].reshape(-1, 3, 3), offsets)
            residual = (goal - points) * weights[:, None]
            old_q = q.copy()
            for rows, cols in limbs:
                joints = active[cols]
                jac = np.cross(data.xaxis[joints], points[rows, None] - data.xanchor[joints])
                jac *= (mask[np.ix_(rows, cols)] * weights[rows, None])[:, :, None]
                jac = jac.transpose(0, 2, 1).reshape(-1, len(cols))
                h = jac.T @ jac
                h.flat[:: len(cols) + 1] += 0.000045
                rhs = jac.T @ residual[rows].ravel()
                if n:
                    rhs += 0.000015 * (previous[cols] - q[cols])
                step = np.linalg.solve(h, rhs)
                blocked = ((q[cols] <= bounds[cols, 0] + 1e-7) & (step < 0)) | (
                    (q[cols] >= bounds[cols, 1] - 1e-7) & (step > 0)
                )
                if blocked.any() and not blocked.all():
                    unrestricted = ~blocked
                    step[blocked] = 0
                    step[unrestricted] = np.linalg.solve(h[np.ix_(unrestricted, unrestricted)], rhs[unrestricted])
                q[cols] = np.clip(q[cols] + step / max(1, abs(step).max() / 0.26), *bounds[cols].T)
            if np.max(abs(q - old_q)) < 0.00008:
                break
        data.qpos[qids] = q
        mujoco.mj_kinematics(model, data)
        angles[n] = data.qpos
        points = data.xpos[dest] + np.einsum("nij,nj->ni", data.xmat[dest].reshape(-1, 3, 3), offsets)
        errors.append(np.linalg.norm(goal - points, axis=1))
    diagnostics = dict(errors=errors, landmarks=dest, landmark_fps=fps)
    has_sticks = role == "drums" and all(f"drums/{side}_stick" in all_labels for side in ("left", "right"))
    if role in PELVIS_SHIFT or has_sticks:
        angles, diagnostics["clearance_m"], fps = regulate_player(xml, source, role, angles)
        stride = round(fps / diagnostics["landmark_fps"])
        for tick, pose in enumerate(angles[::stride]):
            data.qpos[:] = pose
            mujoco.mj_kinematics(model, data)
            points = data.xpos[dest] + np.einsum("nij,nj->ni", data.xmat[dest].reshape(-1, 3, 3), offsets)
            errors[tick] = np.linalg.norm(targets[tick] - points, axis=1)
    np.savez(out / (role + "-targets.npz"), qpos=angles, fps=fps, **diagnostics)


def reference_geometry(model, buffers):
    shapes = []
    for i in np.flatnonzero(model.geom_group == 1):
        mesh = model.geom_dataid[i]
        if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError(f"Unsupported visual geom {i}")
        key = f"sn_mesh_{mesh}"
        v, f = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
        buffers[key + "_v"] = model.mesh_vert[v : v + model.mesh_vertnum[mesh]]
        buffers[key + "_f"] = model.mesh_face[f : f + model.mesh_facenum[mesh]]
        shapes.append(
            dict(
                body=int(model.geom_bodyid[i]) - 1,
                label=f"shell_{i}",
                kind="MESH",
                mesh=key,
                scale=[1, 1, 1],
                pose=np.r_[model.geom_pos[i], np.roll(model.geom_quat[i], -1)].tolist(),
                color=model.geom_rgba[i, :3].tolist(),
            )
        )
    return shapes


def assemble(xml, source, out, piano_stem):
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    layout = json.loads((source / "stage.json").read_text())
    # Instrument cases and wires have robot ancestors in the original imported MJCF.
    keep = [i for i, name in enumerate(layout["bodies"]) if "/g1_" not in name or "/instrument_case" in name]
    names = [layout["bodies"][i] for i in keep]
    remap = {old: new for new, old in enumerate(keep)}
    shapes = [dict(s, body=remap.get(s["body"], -1)) for s in layout["shapes"] if s["body"] < 0 or s["body"] in remap]
    for s in shapes:
        if s["body"] == -1 and s["label"] in ("cello_cushion", "cello_chair_leg"):
            s["pose"][:3] = (np.asarray(s["pose"][:3]) + PELVIS_SHIFT["cello"]).tolist()
    with np.load(source / "geometry.npz") as geometry:
        mesh_keys = {s.get("mesh") for s in shapes}
        buffers = {k: geometry[k] for k in geometry if k.rsplit("_", 1)[0] in mesh_keys or k.endswith("_basis")}
    visuals = reference_geometry(model, buffers)
    with np.load(source / "body-poses.npz") as original:
        motion = [original["world_xyzw"][:, keep]]
        fps = float(original["fps"])
    hi = {}
    string_ids, string_poses = [], []
    for role in DESKS:
        with np.load(out / (role + "-newton.npz")) as track:
            frames = track["qpos"]
            source_fps = float(track["fps"])
        offset = len(names)
        prefix = role + "/agile_one_sn/"
        names.extend(prefix + model.body(i).name for i in range(1, model.nbody))
        shapes.extend(dict(s, body=offset + s["body"], label=prefix + s["label"]) for s in visuals)
        body = np.empty((len(frames), model.nbody - 1, 7), dtype=np.float32)
        for i, q in enumerate(frames):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            body[i, :, :3] = data.xpos[1:]
            body[i, :, 3:] = np.roll(data.xquat[1:], -1, axis=1)
        if role == "piano":
            from agile_taxels import record_taxels

            record_taxels(model, body, source_fps, out)
        if source_fps != fps:
            step = round(source_fps / fps)
            moving = np.flatnonzero(np.ptp(body, axis=0).max(axis=1) > 0.0001)
            if role == "piano":
                hi.update(piano_bodies=moving + offset, piano_world_xyzw=body[:, moving], piano_fps=source_fps)
            elif role == "drums":
                hi.update(drum_bodies=offset + np.arange(body.shape[1]), drum_world_xyzw=body, drum_fps=source_fps)
            else:
                # The render follows the same rapid finger and bow avoidance motion as the solver.
                string_ids.append(offset + np.arange(body.shape[1]))
                string_poses.append(body)
                hi["string_fps"] = source_fps
            body = body[::step]
        motion.append(body)
    if string_poses:
        hi.update(string_bodies=np.concatenate(string_ids), string_world_xyzw=np.concatenate(string_poses, axis=1))
    from agile_keybed import record_piano

    record_piano(source, out, piano_stem, motion[0], names[: len(keep)], fps)
    np.savez_compressed(out / "body-poses.npz", world_xyzw=np.concatenate(motion, axis=1), fps=fps, **hi)
    np.savez_compressed(out / "geometry.npz", **buffers)
    (out / "stage.json").write_text(json.dumps(dict(bodies=names, shapes=shapes)))
    shutil.copyfile(source / "surface-motion.npz", out / "surface-motion.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("xml", type=Path, help="Native full-hands Wuji profile MJCF, with its adjacent meshes")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--piano-stem", required=True, type=Path, help="Isolated grand.wav from the same accompaniment take"
    )
    parser.add_argument(
        "--piano-device",
        choices=("cpu", "cuda:0"),
        default="cpu",
        help="Rigid-body solver for the Agile pianist and grand action (CUDA uses MJWarp).",
    )
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.output.resolve() == args.source.resolve():
        parser.error("Choose a separate output directory to preserve the source take.")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    for report in ("string-clearance.json", "drumstick-clearance.json"):
        (args.output / report).unlink(missing_ok=True)
    from agile_dynamics import simulate_player

    jobs = [(role, args.xml, args.source, args.output) for role in DESKS]
    with ProcessPoolExecutor(args.jobs) as workers:
        list(workers.map(fit_player, jobs))
        list(workers.map(partial(simulate_player, piano_device=args.piano_device), jobs))
    assemble(args.xml, args.source, args.output, args.piano_stem)
    verify_quartet(args.xml, args.output, args.jobs)
    with np.load(args.output / "drums-newton.npz") as capture:
        has_sticks = "stick_normal_load_N" in capture
    if has_sticks:
        verify_drumsticks(args.xml, args.output)


if __name__ == "__main__":
    main()
