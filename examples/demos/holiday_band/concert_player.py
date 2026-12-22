# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Two-handed, torque-driven Agile ONE SN station for the live concert grand."""

import mujoco
import mujoco_warp as mjw
import newton
import numpy as np
import warp as wp
from agile_practice import hand_model
from instruments import KEY_X, KEY_Z, PIANO_Y, dress_stage
from lutherie import grand_case
from newton.sensors import SensorTactile
from players import ARM_JOINTS
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")
SPLIT = 60 - 21


def seat(model):
    """Register the pelvis, feet and relaxed hands at the band bench."""
    data = mujoco.MjData(model)
    data.qpos[:3] = (0, PIANO_Y, 0.641)
    for side, sign in zip(SIDES, (1, -1), strict=True):
        for joint, angle in zip(ARM_JOINTS, (-0.15, 0.0, 0.0, 0.18, 1.5 * sign, 0.0, -0.37 * sign), strict=True):
            data.joint(f"{side}_{joint}_joint").qpos[0] = angle
        for name, value in (
            ("hip_pitch", -1.5255),
            ("hip_roll", 0.0014 * sign),
            ("hip_yaw", -0.0061 * sign),
            ("knee", 1.738),
            ("ankle_pitch", -0.3732),
            ("ankle_roll", -0.0063 * sign),
        ):
            data.joint(f"{side}_{name}_joint").qpos[0] = value
        for joint, value in (("mcp_flex", 0.5), ("pip", 0.30), ("dip", 0.3)):
            data.joint(f"{side[0]}_index_finger_{joint}").qpos[0] = value
        # Oppose the thumbs so they clear each other when B3 and C4 are played together.
        for joint, value in (("cmc_flex", 0.60), ("cmc_abd", 0.03), ("mcp", 0.52), ("ip", 0.29)):
            data.joint(f"{side[0]}_thumb_{joint}").qpos[0] = value
        for finger in ("middle_finger", "ring_finger", "pinky"):
            data.joint(f"{side[0]}_{finger}_pip").qpos[0] = 0.26
            data.joint(f"{side[0]}_{finger}_mcp_flex").qpos[0] = -0.06
    data.joint("head_pitch_joint").qpos[0] = 0.28
    mujoco.mj_forward(model, data)
    return data


def index_surface(model, data, side):
    name = side[0] + "_index_finger_tip_sensor_frame"
    body = model.body(name).id
    g = next(g for g in np.flatnonzero(model.geom_group == 3) if model.geom_bodyid[g] == body)
    mi = model.geom_dataid[g]
    vertices = model.mesh_vert[model.mesh_vertadr[mi] :][: model.mesh_vertnum[mi]]
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    flip = np.sum(normals * hull.equations[:, :3], axis=1) < 0
    faces[flip] = faces[flip, ::-1]
    axes = data.geom_xmat[g].reshape(3, 3)
    world = vertices @ axes.T + data.geom_xpos[g]
    point = world[world[:, 2] < world[:, 2].min() + 0.0002].mean(axis=0)
    rot = data.xmat[body].reshape(3, 3).copy()
    offset = (point - data.xpos[body]) @ rot
    xy = np.mgrid[-2:3, -2:3].reshape(2, -1).T * 0.00075
    origins = (np.column_stack((xy, np.zeros(25))) + point - data.geom_xpos[g]) @ axes
    normal = hull.equations[:, :3]
    slope = normal @ axes[2]
    low = slope < -1.0e-6
    heights = -(origins @ normal.T + hull.equations[:, 3])[:, low] / slope[low]
    points = origins + heights.max(axis=1)[:, None] * axes[2]
    return (
        name,
        body,
        rot,
        offset,
        vertices,
        faces,
        points.astype(np.float32),
        np.tile(-axes[2], (25, 1)).astype(np.float32),
    )


class Reach:
    """Calibrate inverse kinematics against each physical key surface without recording trajectories."""

    def __init__(self, model, data, side, surface, voices, qids):
        self.name, self.body, rot, self.offset = surface[:4]
        names = [f"{side}_{j}_joint" for j in ARM_JOINTS]
        names += [side[0] + "_index_finger_" + n for n in ("mcp_flex", "mcp_abd", "pip", "dip")]
        joints = np.array([model.joint(n).id for n in names])
        coords = model.jnt_qposadr[joints]
        self.ids = np.array([int(np.flatnonzero(qids == c)[0]) for c in coords])
        rest = data.qpos[coords].copy()
        bounds = model.jnt_range[joints].T + np.array([[0.02], [-0.02]])
        self.poses = {}
        self.index = 48 - 21 if side == "left" else 64 - 21
        self.region = slice(0, SPLIT) if side == "left" else slice(SPLIT, len(voices))
        placement = np.arange(len(voices))[self.region]
        seed = rest.copy()
        seed[:7] = [-0.55, 0.02, 0.0, -0.15, rest[4], 0.0, -np.sign(rest[4]) * 1.06]
        seed[0] -= 0.16
        jac = np.zeros((3, model.nv))
        for i in sorted(placement, key=lambda j: abs(voices[j].target[1] - PIANO_Y)):
            voice = voices[i]
            _, y, z = voice.target
            black = z > KEY_Z
            x = KEY_X + (0.042 if black else -0.015)
            yaw = 0.86 * np.arctan2(y - PIANO_Y - (0.15 if side == "left" else -0.15), 0.44)
            desired = Rotation.from_euler("z", yaw).as_matrix() @ rot
            target = np.array([x, y, z + 0.008])

            def residual(q):
                data.qpos[coords] = q
                mujoco.mj_kinematics(model, data)
                r = data.xmat[self.body].reshape(3, 3)
                return np.r_[
                    data.xpos[self.body] + r @ self.offset - target,
                    0.022 * (r - desired).ravel(),
                    0.0025 * (q[:7] - seed[:7]),
                    0.018 * (q[7:] - rest[7:]),
                ]

            fit = least_squares(residual, seed, bounds=bounds, max_nfev=35)
            seed = fit.x.copy()
            data.qpos[coords] = seed
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            point = data.xpos[self.body] + data.xmat[self.body].reshape(3, 3) @ self.offset
            mujoco.mj_jac(model, data, jac, None, point, self.body)
            # Prefer distal flexion for a stroke. The wrist compensates lateral fingertip travel.
            j = jac[:, model.jnt_dofadr[joints]]
            weights = np.array([0.08, 0.08, 0.08, 0.1, 0.2, 0.2, 0.25, 1, 0.15, 0.65, 0.4])
            direction = weights * (np.linalg.pinv(j * weights)[:, 2])
            self.poses[int(i)] = (seed, direction, z, black, float(np.linalg.norm(point - target)))
        self.select(self.index)
        self.lifting = False
        self.pressing = False
        self.aim = None

    def select(self, i):
        self.index = i
        self.center, self.direction, self.z, self.black, self.error = self.poses[i]
        self.up = self.center + self.direction * (KEY_Z + 0.034 - self.z - 0.008)

    def target(self, requests, current, depth):
        active = np.flatnonzero(requests[self.region] > 0)
        if len(active) or self.aim is not None:
            i = int(active[-1] + self.region.start) if len(active) else self.aim
            if not len(active):
                self.pressing = False
            if i != self.index:
                self.lifting = True
                self.pressing = False
            if self.lifting and np.max(abs(current - self.up)) < 0.026:
                self.select(int(np.clip(i, self.index - 9, self.index + 9)))
                self.lifting = self.index != i
        else:
            self.pressing = False
            self.lifting = False
        load = requests[self.index]
        if not self.pressing and not self.lifting and load > 0 and np.max(abs(current - self.up)) < 0.022:
            self.pressing = True
        if not self.pressing:
            return self.up, 7.0
        load = max(0.0, load - 900 * depth)
        distance = 0.008 + min(0.0041 if self.black else 0.0078, (0.00155 if self.black else 0.0031) * load)
        return self.center - self.direction * distance, 0.35 + 0.42 * load


@wp.kernel
def motor_acceleration(
    q: wp.array[float],
    v: wp.array[float],
    reference: wp.array[float],
    speed: wp.array[float],
    acceleration: wp.array2d[float],
    start: int,
):
    i = wp.tid()
    j = start + i
    omega = 130.0
    a = wp.clamp(0.5 * omega * (reference[i] - q[j]), -speed[i], speed[i])
    acceleration[0, j] = 2.0 * omega * (a - v[j])


@wp.kernel
def torque_margin(
    inertia: wp.array2d[float],
    bias: wp.array2d[float],
    passive: wp.array2d[float],
    limits: wp.array[float],
    scale: wp.array[float],
    start: int,
):
    # A clipped shoulder torque alone can send the much lighter wrist flying.
    # Reduce the commanded acceleration coherently before applying hard limits.
    i = wp.tid()
    j = start + i
    base = bias[0, j] - passive[0, j]
    extra = inertia[0, j]
    if wp.abs(base + extra) > limits[i] and wp.abs(extra) > 0.00001:
        room = limits[i] - wp.sign(extra) * base
        wp.atomic_min(scale, 0, wp.clamp(room / wp.abs(extra), 0.04, 1.0))


@wp.kernel
def motor_torque(
    inertia: wp.array2d[float],
    bias: wp.array2d[float],
    passive: wp.array2d[float],
    limits: wp.array[float],
    effort: wp.array[float],
    scale: wp.array[float],
    start: int,
):
    i = wp.tid()
    j = start + i
    effort[j] = wp.clamp(scale[0] * inertia[0, j] + bias[0, j] - passive[0, j], -limits[i], limits[i])


class Pianist:
    def __init__(self, xml, builder, voices):
        self.xml, self.builder = xml, builder
        native = mujoco.MjModel.from_xml_path(str(xml))
        data = seat(native)
        surfaces = [index_surface(native, data, side) for side in SIDES]
        data.joint("waist_pitch_joint").qpos[0] = 0.16
        self.home = data.qpos.copy()
        _, arm, links, self.qids, _, skins = hand_model(xml, self.home, "piano", both_hands=True)
        self.start = len(builder.joint_q)
        self.limits = np.asarray(arm.joint_effort_limit, dtype=np.float32)
        self.hands = []
        self.arrays = []
        self.ankles = []
        self.skins = []
        self.tip_ids = []
        for side, surface in zip(SIDES, surfaces, strict=True):
            hand = Reach(native, data, side, surface, voices, self.qids)
            self.hands.append(hand)
            self.home[self.qids[hand.ids]] = hand.up
            tip = arm.shape_label.index(hand.name)
            mesh = newton.Mesh(surface[4], surface[5].ravel(), compute_inertia=False)
            mesh.build_sdf(target_voxel_size=0.0005, narrow_band_range=(-0.009, 0.009), margin=0.002)
            arm.shape_source[tip] = mesh
            arm.shape_flags[tip] |= int(newton.ShapeFlags.HYDROELASTIC)
            arm.shape_material_kh[tip] = 2.4e7
            self.arrays.append((tip + builder.shape_count, *surface[6:]))
            self.tip_ids.append(links[hand.name] + len(builder.body_q))
            ankle = native.joint(side + "_ankle_pitch_joint").qposadr[0]
            self.ankles.append(int(np.flatnonzero(self.qids == ankle)[0]))
        arm.joint_q[:] = self.home[self.qids].tolist()
        self.rest = self.home[self.qids].astype(np.float32)
        for g in np.flatnonzero(native.geom_group == 3):
            label = native.body(native.geom_bodyid[g]).name
            if not label.endswith("_ankle_roll_link"):
                continue
            r, h = native.geom_size[g, :2]
            xf = wp.transform(native.geom_pos[g], np.roll(native.geom_quat[g], -1))
            cfg = newton.ModelBuilder.ShapeConfig(density=0.0, gap=0.0, margin=0.0, ke=6e4, kd=50, mu=0.6)
            sole = arm.add_shape_capsule(
                links[label], xform=xf, radius=r, half_height=h, cfg=cfg, label=label + "_sole"
            )
            for old in skins:
                arm.add_shape_collision_filter_pair(old, sole)
            skins.append(sole)
        self.skins = [s + builder.shape_count for s in skins]
        builder.add_builder(arm)
        dress_stage(builder, PIANO_Y, piano_only=True)
        grand_case(builder, PIANO_Y, fixed=True)

    def attach(self, be, keys):
        model = be.model
        self.device = model.device
        self.solver = be.solver
        mj, data = self.solver.mjw_model, self.solver.mjw_data
        mapping = self.solver.mjc_dof_to_newton_dof.numpy()[0]
        if not np.array_equal(mapping, np.arange(len(mapping))):
            raise ValueError("Expected matching MJWarp and Newton motor order")
        data.qpos.assign(be.state_0.joint_q.numpy()[None, :])
        mjw.forward(mj, data)
        self.a = wp.zeros((1, mj.nv), device=self.device)
        self.inertia = wp.zeros_like(self.a)
        self.scale = wp.ones(1, device=self.device)
        self.reference = wp.array(self.rest, device=self.device)
        self.speed = wp.full(len(self.rest), value=5.0, device=self.device)
        self.bound = wp.array(self.limits, device=self.device)
        pipeline = newton.CollisionPipeline(model, broad_phase="sap")
        self.sensors = [
            SensorTactile(model, pipeline, [s], p, n, counterpart_shapes=keys, max_depth=0.005)
            for s, p, n in self.arrays
        ]
        self.sense(be.state_0)

    def sense(self, state):
        for sensor in self.sensors:
            sensor.update(state)

    def update(self, state, requests):
        current = state.joint_q.numpy()[self.start :]
        ref = self.rest.copy()
        speed = np.full(len(ref), 4.0, np.float32)
        for hand, sensor in zip(self.hands, self.sensors, strict=True):
            depth = sensor.deformation.numpy()[0][sensor.status.numpy()[0] == 1].max(initial=0)
            target, rate = hand.target(requests, current[hand.ids], depth)
            ref[hand.ids] = target
            error = abs(target - current[hand.ids])
            speed[hand.ids] = np.maximum(0.15, rate * error / max(error.max(), 0.001))
        ref[self.ankles] += requests[-2:] * 0.0204
        speed[self.ankles] = 1.1
        self.reference.assign(ref)
        self.speed.assign(speed)

    def drive(self, state, effort):
        mj, data = self.solver.mjw_model, self.solver.mjw_data
        wp.launch(
            motor_acceleration,
            len(self.rest),
            [state.joint_q, state.joint_qd, self.reference, self.speed, self.a, self.start],
            device=self.device,
        )
        mjw.mul_m(mj, data, self.inertia, self.a)
        self.scale.fill_(1.0)
        wp.launch(
            torque_margin,
            len(self.rest),
            [self.inertia, data.qfrc_bias, data.qfrc_passive, self.bound, self.scale, self.start],
            device=self.device,
        )
        wp.launch(
            motor_torque,
            len(self.rest),
            [self.inertia, data.qfrc_bias, data.qfrc_passive, self.bound, effort, self.scale, self.start],
            device=self.device,
        )
