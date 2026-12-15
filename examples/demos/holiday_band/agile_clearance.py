# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure clearances of concert instruments and hand tools against the SN exterior."""

import json
import math
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull

QUARTET = ("violin_1", "violin_2", "viola", "cello")


# Place each fixed pelvis so the bout clears the chest while the left shoulder
# remains underneath the chinrest. The cello stays planted on its original endpin.
PELVIS_SHIFT = {
    "violin_1": np.array([-0.092, -0.0027, -0.047]),
    "violin_2": np.array([-0.092, -0.0027, -0.047]),
    "viola": np.array([-0.111, -0.0055, -0.063]),
    "cello": np.array([-0.075, 0, 0]),
}


# Pelvis yaw and optical head pitch/yaw that place the chinrest and shoulder rest
# beside the neck and collarbone shells of the ONE SN.
REST_POSE = {
    "violin_1": (-0.0676, 0.1655, 0.2277),
    "violin_2": (-0.0676, 0.1655, 0.2277),
    "viola": (-0.1157, 0.0233, -0.6641),
}


def numbers(values):
    return " ".join(format(float(v), ".10g") for v in values)


def hull_slices(vertices, faces, count):
    """Clip every crossing triangle edge at each slab boundary before taking its hull."""
    edges = np.unique(np.sort(np.vstack((faces[:, [0, 1]], faces[:, [0, 2]], faces[:, [1, 2]])), axis=1), axis=0)
    left, right = vertices[edges[:, 0]], vertices[edges[:, 1]]
    boundaries = np.linspace(vertices[:, 0].min(), vertices[:, 0].max(), count + 1)
    cuts = []
    for x in boundaries:
        use = (left[:, 0] - x) * (right[:, 0] - x) < 0
        a, b = left[use], right[use]
        cuts.append(a + (b - a) * ((x - a[:, 0]) / (b[:, 0] - a[:, 0]))[:, None])
    for i, (lo, hi) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        v = np.vstack([vertices[(vertices[:, 0] >= lo) & (vertices[:, 0] <= hi)], cuts[i], cuts[i + 1]])
        yield v[ConvexHull(v).vertices]


class InstrumentClearance:
    """Distance-query model for one instrument assembly and the player's articulated exterior."""

    def __init__(self, xml, source, role, margin=0.006):
        self.margin = margin
        root = ET.parse(xml).getroot()
        compiler = root.find("compiler")
        compiler.set("meshdir", str((xml.parent / compiler.get("meshdir", ".")).resolve()))
        compiler.set("inertiafromgeom", "false")
        # Convexify the authored exterior shells; collision-only vendor capsules can miss the covers.
        for body in root.iter("body"):
            for g in body.findall("geom"):
                if g.get("group") != "1":
                    body.remove(g)
                    continue
                g.set("contype", "1")
                g.set("conaffinity", "2")
                g.set("margin", str(margin))
        for tag in ("contact", "actuator", "sensor", "keyframe"):
            node = root.find(tag)
            if node is not None:
                root.remove(node)
        layout = json.loads((source / "stage.json").read_text())
        labels = layout["bodies"]
        selected = [
            (i, s)
            for i, s in enumerate(layout["shapes"])
            if s["body"] >= 0
            and labels[s["body"]].startswith(role + "/")
            and (
                labels[s["body"]] in ("drums/left_stick", "drums/right_stick")
                or "/instrument_case" in labels[s["body"]]
                or labels[s["body"]].split("/")[-1] == "free_bow"
                or "/string_sample_" in labels[s["body"]]
            )
        ]
        body_ids = sorted({s["body"] for _, s in selected})
        self.case = next(
            (index for index, body in enumerate(body_ids) if labels[body].endswith("/instrument_case")), -1
        )
        with np.load(source / "body-poses.npz") as f:
            self.tracks = f["world_xyzw"][:, body_ids]
            self.fps = float(f["fps"])
        max_modes = {}
        with np.load(source / "surface-motion.npz") as f:
            voice = f["voices"]
            modes = f["modes_m"]
            orders = f["orders"]
            for name in {s["vibrating_voice"] for _, s in selected if s.get("vibrating_voice")}:
                channels = voice == name
                max_modes[name] = (np.abs(modes[:, channels]).max(axis=0), orders[channels])
        world = root.find("worldbody")
        fixture = {i: ET.SubElement(world, "body", name=f"obstacle_{j}", mocap="true") for j, i in enumerate(body_ids)}
        props = dict(contype="2", conaffinity="1", margin=str(margin), density="0")
        with np.load(source / "geometry.npz") as geom:
            for i, s in selected:
                b = fixture[s["body"]]
                kind = s["kind"]
                pose = s["pose"]
                base = dict(pos=numbers(pose[:3]), quat=numbers(np.roll(pose[3:], 1)), **props)
                name = f"{s['label'].split('/')[-1]}_{i}"
                if kind in ("MESH", "CONVEX_MESH"):
                    v = geom[s["mesh"] + "_v"].astype(float) * s["scale"]
                    faces = geom[s["mesh"] + "_f"]
                    if voice := s.get("vibrating_voice"):
                        amplitude, orders = max_modes[voice]
                        bound = np.abs(geom[voice + "_basis"][:, orders]) @ amplitude
                        lo, hi = v.copy(), v.copy()
                        lo[:, 2] -= bound
                        hi[:, 2] += bound
                        pieces = [np.vstack((lo, hi))]
                    else:
                        count = 9 if "plates" in name or "spruce_table" in name else 1
                        pieces = hull_slices(v, faces, count)
                    for j, piece in enumerate(pieces):
                        mesh = f"outline_{i}_{j}"
                        points = np.unique(piece, axis=0)
                        ET.SubElement(root.find("asset"), "mesh", name=mesh, vertex=numbers(points.ravel()))
                        ET.SubElement(b, "geom", name=name + f"_{j}", type="mesh", mesh=mesh, **base)
                else:
                    dim = {"BOX": 3, "CYLINDER": 2, "CAPSULE": 2, "SPHERE": 1, "ELLIPSOID": 3}[kind]
                    ET.SubElement(b, "geom", name=name, type=kind.lower(), size=numbers(s["scale"][:dim]), **base)
        self.xml = root
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.robot_geoms = self.model.geom_contype == 1
        self.names = [self.model.body(i).name for i in range(self.model.nbody)]

    def set_instruments(self, poses):
        self.data.mocap_pos[:] = poses[:, :3]
        self.data.mocap_quat[:] = np.roll(poses[:, 3:], 1, axis=1)

    def contacts(self, q):
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        contacts = self.data.contact
        pairs = contacts.geom
        robot_first = self.robot_geoms[pairs[:, 0]]
        robot = np.where(robot_first, pairs[:, 0], pairs[:, 1])
        instrument = np.where(robot_first, pairs[:, 1], pairs[:, 0])
        outward = np.where(robot_first[:, None], -1.0, 1.0) * contacts.frame.reshape(-1, 3, 3)[:, 0]
        return contacts.dist.copy(), self.model.geom_bodyid[robot], instrument, contacts.pos.copy(), outward


# Keep the original query model name available to scripts auditing earlier quartet takes.
StringClearance = InstrumentClearance


def regulate_player(xml, source, role, reference, clearance=0.0027):
    """Keep the exterior clear of the recorded instrument or mallets while tracking the playing hands."""
    import daqp

    scene = InstrumentClearance(xml, source, role)
    model, data = scene.model, scene.data

    # Smooth alternate IK solutions before imposing clearance; a torque-limited hand
    # cannot reverse its wrist on every pose sample. The torso stays in its fitted fixture.
    reference = gaussian_filter1d(reference, 1.2, axis=0, mode="nearest")
    rate = 4 if role.startswith("violin") or role == "drums" else 1
    if rate > 1:
        ticks = np.arange((len(reference) - 1) * rate + 1) / rate
        reference = PchipInterpolator(np.arange(len(reference)), reference, axis=0)(ticks)
        j = ticks.astype(int)
        scene.tracks = blend_pose(
            scene.tracks[j], scene.tracks[np.minimum(j + 1, len(scene.tracks) - 1)], (ticks - j)[:, None, None]
        )
    hinge = np.array(
        [
            j
            for j in range(model.njnt)
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
            and not model.joint(j).name.startswith(("waist", "head"))
        ]
    )
    joint_columns = model.jnt_qposadr[hinge]
    lower, upper = model.jnt_range[hinge].T
    ancestor = np.zeros((model.nbody, len(hinge)), bool)
    for body in range(1, model.nbody):
        ancestor[body] = ancestor[model.body_parentid[body]] | (model.jnt_bodyid[hinge] == body)
    landmarks = np.array(
        [
            i
            for i, n in enumerate(scene.names)
            if n.endswith("_tip_sensor_frame")
            or n in ("l_wrist", "r_wrist", "left_ankle_roll_link", "right_ankle_roll_link")
        ]
    )
    local_offsets = np.array(
        [[0, 0, -0.026] if scene.names[i].endswith("_tip_sensor_frame") else [0, 0, 0] for i in landmarks]
    )

    def points():
        return data.xpos[landmarks] + np.einsum("nij,nj->ni", data.xmat[landmarks].reshape(-1, 3, 3), local_offsets)

    def point_jacobian(body, point):
        return np.cross(data.xaxis[hinge], point[:, None] - data.xanchor[hinge]) * ancestor[body, :, None]

    corrected = reference.copy()
    previous = np.zeros(len(hinge))
    summary = []
    for tick, ref in enumerate(reference):
        scene.set_instruments(scene.tracks[tick])
        data.qpos[:] = ref
        mujoco.mj_kinematics(model, data)
        target = points()
        q = ref.copy()
        q[joint_columns] = np.clip(q[joint_columns] + previous, lower, upper)
        for _ in range(40 if tick == 0 else 14):
            distances, body, geoms, contact, normal = scene.contacts(q)
            current_points = points()
            hand_jac = point_jacobian(landmarks, current_points).transpose(0, 2, 1).reshape(-1, len(joint_columns))
            hessian = hand_jac.T @ hand_jac
            hessian.flat[:: len(joint_columns) + 1] += 0.0015
            rhs = hand_jac.T @ (current_points - target).ravel() + 0.0015 * (
                q[joint_columns] - ref[joint_columns] - 0.18 * previous
            )
            separation = np.einsum("nij,nj->ni", point_jacobian(body, contact), normal)
            movable = np.max(np.abs(separation), axis=1) > 0.00001
            active_constraints = separation[movable]
            # One high-penalty slack permits a bounded step out of initially deep intersections.
            # The measured, nonlinear clearance below determines whether that step succeeded.
            cost = np.zeros((len(joint_columns) + 1, len(joint_columns) + 1))
            cost[:-1, :-1] = hessian
            cost[-1, -1] = 1e5
            inequality = np.column_stack([active_constraints, np.ones(len(active_constraints))])
            upper_bounds = np.r_[np.minimum(0.16, upper - q[joint_columns]), 1, np.full(len(active_constraints), 1e3)]
            gap = np.full(len(distances), clearance)
            if role.startswith("violin"):
                # The bow hand travels past the bridge and fine tuners. Leave room
                # through the stroke while keeping the fingers close to the bow itself.
                right = np.array([scene.names[b].startswith(("r_", "right_")) for b in body], dtype=bool)
                on_case = model.body_mocapid[model.geom_bodyid[geoms]] == scene.case
                gap[right & on_case] = 0.006
            lower_bounds = np.r_[np.maximum(-0.16, lower - q[joint_columns]), 0, (gap - distances)[movable]]
            step, _, status, _ = daqp.solve(cost, np.r_[rhs, 0.0], inequality, upper_bounds, lower_bounds)
            if status < 0:
                raise RuntimeError(f"{role} at {tick}: clearance QP failed ({status})")
            q[joint_columns] = np.clip(q[joint_columns] + step[:-1], lower, upper)
            if np.max(abs(step[:-1])) < 0.0007:
                break
        summary.append(float(scene.contacts(q)[0].min(initial=scene.margin)))
        corrected[tick] = q
        previous = q[joint_columns] - ref[joint_columns]
    return corrected, np.array(summary), scene.fps * rate


def blend_pose(a, b, u):
    """Blender uses linear pose channels with quaternion signs unwrapped and normalized."""
    end = np.where((a[..., 3:] * b[..., 3:]).sum(axis=-1, keepdims=True) < 0, -b[..., 3:], b[..., 3:])
    pos = a[..., :3] + u * (b[..., :3] - a[..., :3])
    quat = a[..., 3:] + u * (end - a[..., 3:])
    return np.concatenate((pos, quat / np.linalg.norm(quat, axis=-1, keepdims=True)), axis=-1)


def motion_bound(a, b, radius):
    # 2*sin(theta/2) bounds the motion of any point on a rotating rigid shell.
    # Use the quaternion difference for precision when angles are very small.
    sign = np.where((a[..., 3:] * b[..., 3:]).sum(-1) < 0, -1, 1)
    chord = np.linalg.norm(a[..., 3:] - b[..., 3:] * sign[..., None], axis=-1)
    return np.linalg.norm(a[..., :3] - b[..., :3], axis=-1) + 2 * radius * chord


def exterior_radii(model):
    radius = np.zeros(model.nbody)
    np.maximum.at(radius, model.geom_bodyid, np.linalg.norm(model.geom_pos, axis=1) + model.geom_rbound)
    return radius


def check_playback(xml, take, role):
    """Bound relative motion over every interpolated interval, including the camera shutter."""

    margin = 0.012
    scene = InstrumentClearance(xml, take, role, margin)
    native = scene.model
    root = scene.xml
    stage = json.loads((take / "stage.json").read_text())
    labels = stage["bodies"]
    with np.load(take / "body-poses.npz") as f:
        frames = f["world_xyzw"]
        high = dict(zip(f["piano_bodies"], f["piano_world_xyzw"].transpose(1, 0, 2), strict=True))
        rate = float(f["fps"])
        high_rate = float(f["piano_fps"])
        for group in ("string", "drum"):
            if group + "_bodies" in f:
                if not np.isclose(high_rate, float(f[group + "_fps"])):
                    raise ValueError("Incompatible detail sample clocks")
                high.update(zip(f[group + "_bodies"], f[group + "_world_xyzw"].transpose(1, 0, 2), strict=True))
    radii = exterior_radii(native)
    instrument_radii = radii[native.body_mocapid >= 0]
    instrument_low = (scene.tracks[:, :, :3].min(axis=0) - instrument_radii[:, None]).min(0)
    instrument_high = (scene.tracks[:, :, :3].max(axis=0) + instrument_radii[:, None]).max(0)
    world = root.find("worldbody")
    pelvis = world.find("body")
    parts = {b.get("name"): b for b in pelvis.iter("body")}
    world.remove(pelvis)
    robot_ids = []
    robot_radii = []
    robot_names = []
    for i, label in enumerate(labels):
        if "/agile_one_sn/" not in label:
            continue
        name = label.rsplit("/", 1)[-1]
        body = parts[name]
        if not body.findall("geom"):
            continue
        radius = radii[native.body(name).id]
        track = high.get(i, frames[:, i])
        if np.any(track[:, :3].max(0) + radius < instrument_low - 0.002) or np.any(
            track[:, :3].min(0) - radius > instrument_high + 0.002
        ):
            continue
        link = ET.SubElement(world, "body", name=f"shell_{i}")
        ET.SubElement(link, "freejoint")
        ET.SubElement(link, "inertial", mass="1", pos="0 0 0", diaginertia=".1 .1 .1")
        link.extend(deepcopy(geom) for geom in body.findall("geom"))
        robot_ids.append(i)
        robot_radii.append(radius)
        robot_names.append(label)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    robot_radii = np.array(robot_radii)
    radii_by_pose = np.r_[robot_radii, instrument_radii]
    body_index = np.empty(model.nbody, dtype=int)
    for k, i in enumerate(robot_ids):
        body_index[model.body(f"shell_{i}").id] = k
    for k in range(len(instrument_radii)):
        body_index[model.body(f"obstacle_{k}").id] = len(robot_ids) + k
    coarse = np.concatenate([frames[:, robot_ids], scene.tracks], axis=1).astype(float)
    detailed = [k for k, i in enumerate(robot_ids) if i in high]
    fine = np.stack([high[robot_ids[k]] for k in detailed], axis=1) if detailed else None
    ratio = round(high_rate / rate) if detailed else 1
    intervals = (len(frames) - 1) * ratio
    if detailed and (not np.isclose(ratio * rate, high_rate) or len(fine) != intervals + 1):
        raise ValueError(f"{role} has inconsistent recording clocks")

    def pose_at(tick):
        # Evaluate each original Blender curve directly. Splitting a normalized
        # linear quaternion interpolation and interpolating it again changes its timing.
        i = min(int(tick / ratio), len(coarse) - 2)
        pose = blend_pose(coarse[i], coarse[i + 1], tick / ratio - i)
        if detailed:
            j = min(int(tick), len(fine) - 2)
            pose[detailed] = blend_pose(fine[j], fine[j + 1], tick - j)
        return pose

    if not np.isfinite(coarse).all() or (detailed and not np.isfinite(fine).all()):
        raise ValueError(f"{role} has nonfinite film poses")
    smallest = np.inf
    # Links excluded by the stage-wide swept AABB have at least 2 mm clearance.
    certified = 0.002
    checks = 0
    end = pose_at(0)
    for n in range(intervals):
        begin, end = end, pose_at(n + 1)
        pending = [(0.0, 1.0, begin, end)]
        while pending:
            lo, hi, a, b = pending.pop()
            mid = (lo + hi) * 0.5
            pose = pose_at(n + mid)
            robot = pose[: len(robot_ids)]
            obj = pose[len(robot_ids) :]
            free = data.qpos.reshape(-1, 7)
            free[:, :3] = robot[:, :3]
            free[:, 3:] = np.roll(robot[:, 3:], 1, axis=1)
            data.mocap_pos[:] = obj[:, :3]
            data.mocap_quat[:] = np.roll(obj[:, 3:], 1, axis=1)
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_collision(model, data)
            # The distance between any two shells can decrease by at most the sum
            # of their point displacements. Pairs outside the query margin are
            # bounded too, even when the midpoint yields no contact records.
            displacement = np.maximum(motion_bound(pose, a, radii_by_pose), motion_bound(pose, b, radii_by_pose))
            bound = margin - displacement[: len(robot_ids)].max() - displacement[len(robot_ids) :].max()
            contacts = data.contact
            checks += 1
            if len(contacts):
                geom = contacts.geom
                pose_ids = body_index[model.geom_bodyid[geom]]
                signed = contacts.dist
                smallest = min(smallest, signed.min())
                if signed.min() <= 0:
                    j = signed.argmin()
                    names = [model.geom(k).name or model.body(model.geom_bodyid[k]).name for k in geom[j]]
                    raise ValueError(
                        f"{role} intersects at {(n + mid) / (ratio * rate):.6f} s: {signed[j] * 1000:.3f} mm, {names}"
                    )
                bound = min(bound, (signed - displacement[pose_ids].sum(axis=1)).min())
            # Resolve submillimetre passes more finely, retaining a 50 µm
            # allowance for geometry compilation and float32 playback channels.
            if bound > 0.0005 or (hi - lo < 0.001 and bound > 0.00006):
                certified = min(certified, bound - 0.00005)
            else:
                if hi - lo < 1 / 65536:
                    raise RuntimeError(f"Unresolved clearance at {(n + mid) / (ratio * rate):.6f} s")
                pending.extend([(lo, mid, a, pose), (mid, hi, pose, b)])
    return dict(
        intervals=intervals,
        distance_queries=checks,
        minimum_sample_mm=float(1000 * smallest) if np.isfinite(smallest) else None,
        conservative_lower_bound_mm=float(1000 * certified),
        shell_links_in_narrow_phase=len(robot_ids),
        players_in_narrow_phase=sorted({n.split("/")[0] for n in robot_names}),
        players_screened=sorted({n.split("/")[0] for n in labels if "/agile_one_sn/" in n}),
    )


def check_solver_steps(xml, take, role):
    """Measure the exterior at each Newton state, including states between recorded film poses."""
    scene = InstrumentClearance(xml, take, role)
    with np.load(take / (role + "-newton.npz")) as recording:
        positions = recording["physics_qpos"]
        dt = float(recording["dt"])
    if not np.isfinite(positions).all() or not np.isfinite(scene.tracks).all():
        raise ValueError(f"{role} has nonfinite solver or instrument poses")
    ticks = np.arange(len(positions)) * (dt * scene.fps)
    if not math.isclose(ticks[-1], len(scene.tracks) - 1, abs_tol=1e-7):
        raise ValueError(f"{role} solver and instrument recordings have different durations")
    begin = np.minimum(ticks.astype(int), len(scene.tracks) - 2)
    instruments = blend_pose(scene.tracks[begin], scene.tracks[begin + 1], (ticks - begin)[:, None, None])
    minimum = np.inf
    closest = {}
    for tick, (q, pose) in enumerate(zip(positions, instruments, strict=True)):
        scene.set_instruments(pose)
        distances, bodies, geoms, _, _ = scene.contacts(q)
        if len(distances) and distances.min() < minimum:
            i = distances.argmin()
            minimum = float(distances[i])
            closest = dict(
                time_s=tick * dt, robot_link=scene.names[bodies[i]], instrument_shape=scene.model.geom(geoms[i]).name
            )
            if minimum <= 0:
                raise ValueError(f"{role} penetrates at solver step {tick} by {-minimum * 1000:.3f} mm: {closest}")
    return dict(
        states=len(positions),
        hz=1 / dt,
        minimum_sample_mm=minimum * 1000 if np.isfinite(minimum) else None,
        closest=closest,
    )


def check_station(job):
    xml, take, role = job
    return role, dict(solver=check_solver_steps(xml, take, role), film=check_playback(xml, take, role))


def verify_quartet(xml, take, jobs):
    """Write a passing report only after all four stations clear both checks."""
    path = take / "string-clearance.json"
    path.unlink(missing_ok=True)
    with ProcessPoolExecutor(max_workers=min(jobs, len(QUARTET))) as pool:
        stations = dict(pool.map(check_station, [(xml, take, role) for role in QUARTET]))
    report = dict(
        scope="Quartet instruments, vibrating string envelopes and free bows against Agile ONE SN visual shells",
        solver="Recorded state at every Newton step for the player at each string desk",
        film="All six players, including interpolated poses and the static audio tail",
        stations=stations,
    )
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def verify_drumsticks(xml, take):
    """Check both recorded mallets and report the realized normal contact load on each."""
    report = take / "drumstick-clearance.json"
    report.unlink(missing_ok=True)
    _, checks = check_station((xml, take, "drums"))
    with np.load(take / "drums-newton.npz") as recording:
        dt = float(recording["dt"])
        load = recording["stick_normal_load_N"]
    checks["scope"] = "Both driven mallets against the drummer at solver steps and all six robots during film playback"
    checks["normal_load_N"] = {}
    for index, side in enumerate(("left", "right")):
        sample = load[:, index]
        checks["normal_load_N"][side] = dict(
            median=float(np.median(sample)),
            p95=float(np.percentile(sample, 95)),
            peak=float(np.max(sample)),
            peak_time_s=float(np.argmax(sample) * dt),
        )
    report.write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n")
