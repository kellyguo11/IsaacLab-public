# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Position-controlled G1 musicians and their contact-aware stroke trajectories."""

from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import newton
import numpy as np
import warp as wp
from controller import PedalController, StrokeController
from instruments import (
    GOLD,
    MALLET_OFFSET,
    MALLET_RADIUS,
    PAD_HALF,
    PAD_OFFSET,
    PICK_KH,
    PICK_RADIUS,
    RED,
    SOLE_KH,
    WOOD,
    box,
    compliant,
    pose,
)
from posture import QUARTET, SEAT_Z, held_model, string_frame
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
PAD_KH = 2.4e7
MALLET_KH = 2.4e7
TAXEL_WIDTH = 0.004
REVISION = "a03e87bf13502b0b48ebbf2808928fd96ebf9cf3"


def instrument_mesh(robot, shape, modulus, voxel):
    """Use the existing CAD surface for both force transmission and tactile sampling."""
    mesh = robot.shape_source[shape]
    if mesh.sdf is None:
        mesh.build_sdf(target_voxel_size=voxel, narrow_band_range=(-0.009, 0.009), margin=0.002)
    robot.shape_flags[shape] |= int(newton.ShapeFlags.COLLIDE_SHAPES | newton.ShapeFlags.HYDROELASTIC)
    robot.shape_material_kh[shape] = modulus
    robot.shape_margin[shape] = robot.shape_gap[shape] = 0.0


def register_cap(hand, robot, shape):
    """Register the IK contact target and sample directions in the manufacturer's cap frame."""
    mujoco.mj_kinematics(hand.model, hand.data)
    distal = hand.model.body("right_finger2_link4").id
    pose = np.asarray(robot.shape_transform[shape])
    mesh_axes = Rotation.from_quat(pose[3:]).as_matrix()
    wrist_axes = hand.data.xmat[hand.body].reshape(3, 3)
    if hand.role == "piano":
        # The Wuji palm's local +X faces the keys and +Z points toward the fingers.
        palm = hand.model.body("right_palm_link").id
        tip_to_palm = wrist_axes.T @ hand.data.xmat[palm].reshape(3, 3)
        hand.rotation = Rotation.from_euler("y", np.pi / 2 + 0.10) * Rotation.from_matrix(tip_to_palm).inv()
    finger_axes = hand.data.xmat[distal].reshape(3, 3)
    relative = wrist_axes.T @ finger_axes
    cap_axes = relative @ mesh_axes
    cap_origin = wrist_axes.T @ (hand.data.xpos[distal] - hand.data.xpos[hand.body]) + relative @ pose[:3]
    vertices = np.asarray(robot.shape_source[shape].vertices)
    outward = cap_axes.T @ hand.rotation.inv().apply(-hand.normal)
    reach = vertices @ outward
    point = vertices[reach > reach.max() - 0.00025].mean(axis=0)
    hand.offset = cap_origin + cap_axes @ point
    hand.clearance = 0.0
    hand.cap_vertices = vertices
    hand.cap_outward = outward


def piano_rest_posture(wuji):
    """Park the idle palm over the left thigh, clear of the bass keys."""
    if wuji:
        angles = (0.33361, 0.43913, -0.58322, 0.22976, 1.14966, 0.19673, 0.71711)
        return {f"left_{joint}_joint": q for joint, q in zip(ARM_JOINTS, angles, strict=True)}
    return dict(
        left_shoulder_pitch_joint=-0.67,
        left_shoulder_roll_joint=0.25,
        left_shoulder_yaw_joint=0.03,
        left_elbow_joint=0.57,
    )


def add_robot(builder, directory, pianist, base_y, role=None, wuji_dir=None):
    """Import the manufacturer's link inertias, joint limits, actuator force limits and geometry."""
    role = role or ("piano" if pianist else "drums")
    pluck = role not in ("piano", "drums")
    source = directory / ("g1_with_hands.xml" if pianist else "g1.xml")
    robot = newton.ModelBuilder()
    robot.rigid_gap = 0.001
    support = {}
    with TemporaryDirectory() as scratch:
        model_file = source
        if wuji_dir is not None:
            from wuji import assemble

            model_file = Path(scratch) / "wuji.xml"
            support.update(assemble(directory, wuji_dir, model_file, role))
        if pluck:
            source = model_file
            model_file = Path(scratch) / "musician.xml"
            support.update(held_model(source, model_file, QUARTET.index(role)))
        loaded_model = mujoco.MjModel.from_xml_path(str(model_file))
        robot.add_mjcf(str(model_file), floating=False, parse_sites=False, enable_self_collisions=True)
    offsets = {}
    for j, label in enumerate(robot.joint_label):
        if robot.joint_dof_dim[j][0] + robot.joint_dof_dim[j][1]:
            offsets[label.rsplit("/", 1)[-1]] = robot.joint_q_start[j]
    if pianist and wuji_dir is None:
        # Curl the adjacent finger clear of the instrument, leaving the distal index extended.
        for name in ("right_hand_middle_0_joint", "right_hand_middle_1_joint"):
            robot.joint_q[offsets[name]] = robot.joint_target_q[offsets[name]] = 1.1
    for side in ("left", "right"):
        robot.joint_q[offsets[f"{side}_elbow_joint"]] = robot.joint_target_q[offsets[f"{side}_elbow_joint"]] = 0.85
    if role in SEAT_Z:
        for side in ("left", "right"):
            for joint, q in (("hip_pitch", -1.39), ("knee", 1.73), ("ankle_pitch", -0.34)):
                support[f"{side}_{joint}_joint"] = q
        if role == "piano":
            support.update(piano_rest_posture(wuji_dir is not None))
        # Level the idle shoes on the stage. The working ankles use the raised pedal treads.
        if role == "drums":
            support.update(left_hip_pitch_joint=-1.28527, left_knee_joint=1.59670, left_ankle_pitch_joint=-0.31150)
        if role == "cello":
            for side, sign in (("left", 1), ("right", -1)):
                leg = {
                    "hip_pitch": -1.27898,
                    "hip_roll": sign * 0.34813,
                    "hip_yaw": sign * 0.03650,
                    "knee": 1.59720,
                    "ankle_pitch": -0.31125,
                    "ankle_roll": sign * -0.00352,
                }
                support.update({f"{side}_{joint}_joint": q for joint, q in leg.items()})
    if pluck and wuji_dir is None:
        support.update(right_hand_thumb_0_joint=0.25, right_hand_thumb_1_joint=-0.20, right_hand_thumb_2_joint=-0.28)
    for name, q in support.items():
        j = offsets[name]
        robot.joint_q[j] = robot.joint_target_q[j] = float(
            np.clip(q, robot.joint_limit_lower[j], robot.joint_limit_upper[j])
        )
    roles = ["right"] if pianist else ["left", "right"]
    hands = []
    start_shape = builder.shape_count
    for side in roles:
        distal = f"{side}_hand_index_1_link" if pianist else f"{side}_wrist_yaw_link"
        if wuji_dir is not None and pianist:
            distal = side + "_playing_tip"
        body = next(i for i, name in enumerate(robot.body_label) if name.rsplit("/", 1)[-1] == distal)
        native_cap = wuji_dir is not None and pianist
        if native_cap:
            tip = next(i for i, label in enumerate(robot.shape_label) if label.endswith("/right_finger2_link4_geom_1"))
            instrument_mesh(robot, tip, PICK_KH if pluck else PAD_KH, 0.00055)
        elif pluck:
            pick_offset = (0.063, 0, -0.041)
            delta = np.asarray(pick_offset) - PAD_OFFSET
            robot.add_shape_capsule(
                body,
                xform=wp.transform(
                    wp.vec3(*((np.asarray(PAD_OFFSET) + pick_offset) / 2)),
                    wp.quat_between_vectors(wp.vec3(0, 0, 1), wp.vec3(*(delta / np.linalg.norm(delta)))),
                ),
                radius=0.0016,
                half_height=float(np.linalg.norm(delta) / 2),
                color=GOLD,
                cfg=newton.ModelBuilder.ShapeConfig(density=1090, gap=0.0),
            )
            core = robot.add_shape_sphere(
                body,
                xform=pose(*pick_offset),
                radius=PICK_RADIUS - 0.0005,
                color=WOOD,
                cfg=newton.ModelBuilder.ShapeConfig(density=1050, ke=3e4, kd=12, gap=0),
            )
            skin = compliant(PICK_KH)
            skin.density = 260
            skin.sdf_target_voxel_size = 0.00040
            tip = robot.add_shape_sphere(
                body,
                xform=pose(*pick_offset),
                radius=PICK_RADIUS,
                cfg=skin,
                color=GOLD,
                label="finger_pick",
            )
        elif pianist:
            tip = robot.add_shape_box(
                body,
                xform=wp.transform(wp.vec3(*PAD_OFFSET), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), -0.42)),
                hx=PAD_HALF[0],
                hy=PAD_HALF[1],
                hz=PAD_HALF[2],
                color=RED,
                cfg=compliant(PAD_KH),
                label="index_pad",
            )
            box(robot, body, (0.039, 0, -0.014), (0.008, 0.004, 0.012), GOLD)
        else:
            delta = np.asarray(MALLET_OFFSET) - np.array([0.07, 0, 0])
            center = np.asarray(MALLET_OFFSET) - delta / 2
            rot = wp.quat_between_vectors(wp.vec3(0, 0, 1), wp.normalize(wp.vec3(*delta)))
            robot.add_shape_capsule(
                body,
                xform=wp.transform(wp.vec3(*center), rot),
                radius=0.005,
                half_height=float(np.linalg.norm(delta)) / 2,
                cfg=newton.ModelBuilder.ShapeConfig(density=590, gap=0.0),
                color=WOOD,
            )
            core = robot.add_shape_sphere(
                body,
                xform=pose(*MALLET_OFFSET),
                radius=0.0115,
                color=WOOD,
                cfg=newton.ModelBuilder.ShapeConfig(density=270, ke=1e5, kd=75, gap=0),
                label=side + "_mallet_core",
            )
            tip = robot.add_shape_sphere(
                body,
                xform=pose(*MALLET_OFFSET),
                radius=MALLET_RADIUS,
                color=GOLD,
                cfg=compliant(MALLET_KH),
                label=side + "_tactile_mallet",
            )
        hand = Hand(loaded_model, side, distal, pianist, base_y)
        if wuji_dir is not None:
            for name, q in support.items():
                if "_finger" in name:
                    hand.data.qpos[loaded_model.joint(name).qposadr[0]] = q
        hand.base_z = SEAT_Z.get(role, 0.0)
        hand.role = role
        hand.wuji = wuji_dir is not None
        hand.pluck = pluck
        if pluck:
            _, axes = string_frame(QUARTET.index(role))
            hand.normal, hand.lateral = axes[:, 2], axes[:, 1]
            # Right wrist approaches from the player's front-right, with positive elbow flexion.
            # These register a comfortable mid-string pose on the manufacturer's G1 hand.
            if role == "cello":
                hand.pluck_seed = np.array([-0.596, -0.443, 0.405, 0.652, 0.532, 0.331, 1.614])
            else:
                hand.pluck_seed = np.array([-1.249, -0.511, 0.484, 0.187, -0.313, -1.208, 0.299])
            hand.data.qpos[hand.qidx] = hand.pluck_seed
            mujoco.mj_kinematics(hand.model, hand.data)
            hand.rotation = Rotation.from_matrix(hand.data.xmat[hand.body].reshape(3, 3))
            hand.limits[0, 3] = 0.05
            if not native_cap:
                hand.offset = np.asarray(pick_offset)
            hand.clearance, hand.stroke_height, hand.lift = 0.0034, -0.007, 0.022
        if native_cap:
            register_cap(hand, robot, tip)
        if role == "drums" or (pluck and not native_cap):
            hand.core = start_shape + core
        hand.tip = start_shape + tip
        hand.joints = np.array([len(builder.joint_q) + offsets[name] for name in hand.names])
        hands.append(hand)
    hands.extend(pedal_feet(builder, robot, role, offsets, start_shape))
    builder.add_builder(robot, xform=pose(0, base_y, SEAT_Z.get(role, 0.0)), label_prefix=role)
    return hands


def pedal_feet(builder, robot, role, offsets, start_shape):
    """Instrument the factory soles under the working ankles."""
    pedals = {"piano": ("left", "right"), "drums": ("right",)}
    for side in pedals.get(role, ()):
        name = side + "_ankle_pitch_joint"
        robot.joint_q[offsets[name]] = robot.joint_target_q[offsets[name]] = -0.52
        robot.joint_effort_limit[offsets[name]] = 9.0
        foot = Foot()
        foot.role = role
        distal = side + "_ankle_roll_link"
        ankle = next(i for i, label in enumerate(robot.body_label) if label.rsplit("/", 1)[-1] == distal)
        sole = next(
            i
            for i, label in enumerate(robot.shape_label)
            if robot.shape_body[i] == ankle and label.endswith("_geom_0_visual")
        )
        instrument_mesh(robot, sole, SOLE_KH, 0.0012)
        foot.tip = start_shape + sole
        foot.names = [name]
        foot.joints = np.array([len(builder.joint_q) + offsets[name]])
        yield foot


def setup_holding_efforts(builder, hands, target, efforts, wuji):
    """Set gravity support for the loaded arms and bounded position bias for the Wuji servo interface."""
    holding_efforts = {}
    dof_labels = {
        builder.joint_qd_start[j]: label for j, label in enumerate(builder.joint_label) if sum(builder.joint_dof_dim[j])
    }
    finger_targets = {}
    for hand in ([hands[0], hands[1]] if wuji else []) + hands[4:8]:
        for dof, torque in hand.holding_torques(builder).items():
            name = dof_labels[dof].rsplit("/", 1)[-1]
            if wuji and "_finger" in name:
                # The Wuji position interface can compensate steady gravity via servo deflection.
                bias = torque / builder.joint_target_ke[dof]
                target[dof] = np.clip(
                    target[dof] + bias, builder.joint_limit_lower[dof], builder.joint_limit_upper[dof]
                )
                finger_targets[hand.role + "/" + name] = float(target[dof])
                continue
            if hand.role in ("piano", "drums"):
                continue
            efforts[dof] = torque
            holding_efforts[dof_labels[dof]] = torque
    return holding_efforts, finger_targets


class Hand:
    def __init__(self, model, side, distal, piano, base_y):
        self.normal, self.lateral = np.eye(3)[2], np.eye(3)[1]
        self.side = side
        self.piano = piano
        self.base_y = base_y
        self.names = [f"{side}_{joint}_joint" for joint in ARM_JOINTS]
        self.model = model
        self.data = mujoco.MjData(self.model)
        self.body = self.model.body(distal).id
        self.qidx = [self.model.joint(name).qposadr[0] for name in self.names]
        self.limits = np.array([self.model.joint(name).range for name in self.names]).T
        self.offset = np.asarray(PAD_OFFSET if piano else MALLET_OFFSET)
        self.rotation = Rotation.from_euler("y", 0.42 if piano else 0.24)
        self.lift = 0.020 if piano else 0.052
        # The moving arm continues to descend after reversal. Allow for measured tracking lag.
        self.stroke_height = 0.008 if piano else -0.008
        self.clearance = PAD_HALF[2] if piano else MALLET_RADIUS

    def holding_torques(self, builder):
        """Gravity feedforward at the registered playing pose, including the instrument payload."""
        model = self.model
        data = mujoco.MjData(model)
        axes = {}
        for j, label in enumerate(builder.joint_label):
            name = label.rsplit("/", 1)[-1]
            if (
                not sum(builder.joint_dof_dim[j])
                or not label.startswith(self.role + "/")
                or not (name.endswith("_joint") or "_finger" in name and "_joint" in name)
            ):
                continue
            axis = model.joint(name)
            data.qpos[axis.qposadr[0]] = builder.joint_q[builder.joint_q_start[j]]
            axes[builder.joint_qd_start[j]] = axis.dofadr[0]
        mujoco.mj_forward(model, data)
        return {j: float(data.qfrc_bias[k]) for j, k in axes.items()}

    def inverse(self, xyz, seed):
        def error(q):
            self.data.qpos[self.qidx] = q
            mujoco.mj_kinematics(self.model, self.data)
            basis = self.data.xmat[self.body].reshape(3, 3)
            position = self.data.xpos[self.body] + basis @ self.offset
            rotation_error = (self.rotation.inv() * Rotation.from_matrix(basis)).as_rotvec()
            return np.r_[position - xyz, (0.012 if self.pluck else 0.08) * rotation_error, 0.0003 * (q - seed)]

        if self.pluck:

            def local_error(q):
                current = error(q)
                return np.r_[current[:3], 0.75 * current[3:6], 0.003 * (q - seed)]

            solved = least_squares(local_error, seed, bounds=self.limits, max_nfev=160, ftol=1e-11)
            if np.linalg.norm(error(solved.x)[:3]) < 0.0015:
                return solved.x
            reference = solved.x
            solved = least_squares(
                lambda q: np.r_[error(q)[:3], 0.00065 * (q - reference)], reference, bounds=self.limits, max_nfev=160
            )
            if np.linalg.norm(error(solved.x)[:3]) > 0.0015:
                raise ValueError(f"G1 cannot reach {self.role} pluck at {xyz}")
            return solved.x

        solved = least_squares(error, seed, bounds=self.limits, max_nfev=120, ftol=1e-10)
        if np.linalg.norm(error(solved.x)[:3]) > 0.0015:
            solved = least_squares(
                error, np.array([0.05, 0, 0, 1, 0, 0, 0]), bounds=self.limits, max_nfev=180, ftol=1e-10
            )
        if np.linalg.norm(error(solved.x)[:3]) > 0.0015:
            raise ValueError(f"G1 cannot reach {self.role} target {xyz} within 1.5 mm")
        return solved.x

    def prepare(self, part, voices):
        poses = {}
        releases = {}
        preparations = {}
        seed = np.array([0.05, -0.1 if self.piano else 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        if self.pluck:
            seed = self.pluck_seed
        for voice in sorted({s.voice for s in part}):
            target = np.array(voices[voice].target) - [0, self.base_y, self.base_z] + self.normal * self.clearance
            if self.wuji and self.pluck and self.role != "cello":
                treble = voice == max(s.voice for s in part)
                target -= self.lateral * (0.007 if self.role == "violin_1" and treble else 0.004)
            if self.role == "cello":
                target -= self.lateral * 0.0055
                target -= self.normal * 0.0025
            up = self.inverse(target + self.normal * self.lift - self.lateral * (0.006 if self.pluck else 0.0), seed)
            relief = {"snare": 0.002, "rack_tom": 0.006, "floor_tom": 0.004, "ride": 0.007, "hi_hat": 0.001}
            height = self.stroke_height + relief.get(voices[voice].name, 0.0)
            down = self.inverse(target + self.normal * height + self.lateral * (0.005 if self.pluck else 0.0), up)
            if not self.pluck:
                preparations[voice] = self.inverse(target + [0, 0, self.lift + (0.012 if self.piano else 0.018)], up)
            if self.pluck:
                lateral = 0.009 if self.role in ("cello", "viola") else 0.001
                height = self.lift
                if self.wuji and self.role != "cello":
                    # Withdraw the compliant, longer index toward its own side of the string.
                    lateral, height = -0.014, 0.048
                releases[voice] = self.inverse(target + self.lateral * lateral + self.normal * height, down)
            poses[voice] = (up, down)
            seed = up
        keybeds = {}
        if self.wuji and self.role == "piano":
            for voice, (_, down) in poses.items():
                target = np.asarray(voices[voice].target) - [0, self.base_y, self.base_z]
                keybeds[voice] = self.inverse(target - [0, 0, 0.0066], down)
        transfers = {}
        for first, second in zip(part, part[1:]):
            key = (first.voice, second.voice)
            if key[0] == key[1] or key in transfers:
                continue
            middle = (np.array(voices[key[0]].target) + voices[key[1]].target) / 2
            middle = middle - [0, self.base_y, self.base_z] + self.normal * (self.clearance + self.lift + 0.012)
            transfers[key] = self.inverse(middle, poses[key[0]][0])
        self.controller = StrokeController(
            self.names,
            part,
            poses,
            transfers,
            advance_s={
                "violin_1": 0.046,
                "violin_2": 0.027,
                "viola": 0.037,
                "cello": 0.198,
                "piano": 0.048 if self.wuji else 0.011,
            }.get(self.role, 0.011 if self.piano else 0.013 if self.side == "left" else 0.012),
            kind="pluck" if self.pluck else self.role,
            keybeds=keybeds,
            keybed_ramp_s=(0.109, 0.014),
            releases=releases,
            preparations=preparations,
            lift_time=0.052 if self.wuji and self.pluck and self.role != "cello" else 0.065,
        )
        return self.controller.ready(part[0])


class Foot:
    role = "drums"

    def prepare(self, part, voices):
        if self.role == "piano":
            self.controller = PedalController(self.names, part)
            return np.array([self.controller.up])
        up = np.array([-0.395])
        self.controller = StrokeController(
            self.names,
            part,
            {part[0].voice: (up, np.array([0.20]))},
            {},
            -0.066,
            "kick",
            preparations={part[0].voice: np.array([-0.55])},
        )
        return up
