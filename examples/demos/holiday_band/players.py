# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Position-controlled G1 musicians and their contact-aware stroke trajectories."""

import mujoco
import newton
import numpy as np
import warp as wp
from controller import StrokeController
from instruments import (
    GOLD,
    MALLET_OFFSET,
    MALLET_RADIUS,
    PAD_HALF,
    PAD_OFFSET,
    RED,
    WOOD,
    box,
    compliant,
    pose,
)
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
PAD_KH = 2.4e7
TAXEL_WIDTH = 0.004
REVISION = "a03e87bf13502b0b48ebbf2808928fd96ebf9cf3"


def add_robot(builder, directory, pianist, base_y):
    """Import the manufacturer's link inertias, joint limits, actuator force limits and geometry."""
    source = directory / ("g1_with_hands.xml" if pianist else "g1.xml")
    robot = newton.ModelBuilder()
    robot.rigid_gap = 0.001
    robot.add_mjcf(str(source), floating=False, parse_sites=False, enable_self_collisions=True)
    offsets = {}
    for j, label in enumerate(robot.joint_label):
        if robot.joint_dof_dim[j][0] + robot.joint_dof_dim[j][1]:
            offsets[label.rsplit("/", 1)[-1]] = robot.joint_q_start[j]
    if pianist:
        # Curl the adjacent finger clear of the instrument, leaving the distal index extended.
        for name in ("right_hand_middle_0_joint", "right_hand_middle_1_joint"):
            robot.joint_q[offsets[name]] = robot.joint_target_q[offsets[name]] = 1.1
    for side in ("left", "right"):
        robot.joint_q[offsets[f"{side}_elbow_joint"]] = robot.joint_target_q[offsets[f"{side}_elbow_joint"]] = 0.85
    roles = ["right"] if pianist else ["left", "right"]
    hands = []
    start_shape = builder.shape_count
    for side in roles:
        distal = f"{side}_hand_index_1_link" if pianist else f"{side}_wrist_yaw_link"
        body = next(i for i, name in enumerate(robot.body_label) if name.rsplit("/", 1)[-1] == distal)
        if pianist:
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
            tip = robot.add_shape_sphere(
                body,
                xform=pose(*MALLET_OFFSET),
                radius=MALLET_RADIUS,
                color=GOLD,
                cfg=newton.ModelBuilder.ShapeConfig(density=500, ke=6e4, kd=40, gap=0.0),
            )
        hand = Hand(source, side, distal, pianist, base_y)
        hand.tip = start_shape + tip
        hand.joints = np.array([len(builder.joint_q) + offsets[name] for name in hand.names])
        hands.append(hand)
    builder.add_builder(robot, xform=pose(0, base_y, 0), label_prefix="piano" if pianist else "percussion")
    return hands


class Hand:
    def __init__(self, source, side, distal, piano, base_y):
        self.piano = piano
        self.base_y = base_y
        self.names = [f"{side}_{joint}_joint" for joint in ARM_JOINTS]
        self.model = mujoco.MjModel.from_xml_path(str(source))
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

    def inverse(self, xyz, seed):
        def error(q):
            self.data.qpos[self.qidx] = q
            mujoco.mj_kinematics(self.model, self.data)
            basis = self.data.xmat[self.body].reshape(3, 3)
            position = self.data.xpos[self.body] + basis @ self.offset
            rotation_error = (self.rotation.inv() * Rotation.from_matrix(basis)).as_rotvec()
            return np.r_[position - xyz, 0.08 * rotation_error, 0.0003 * (q - seed)]

        solved = least_squares(error, seed, bounds=self.limits, max_nfev=120, ftol=1e-10)
        if np.linalg.norm(error(solved.x)[:3]) > 0.0015:
            raise ValueError(f"G1 cannot reach the playing position {xyz} within 1.5 mm")
        return solved.x

    def prepare(self, part, voices):
        poses = {}
        seed = np.array([0.05, -0.1 if self.piano else 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        for voice in sorted({s.voice for s in part}):
            target = np.array(voices[voice].target) - [0, self.base_y, -self.clearance]
            up = self.inverse(target + [0, 0, self.lift], seed)
            down = self.inverse(target + [0, 0, self.stroke_height], up)
            poses[voice] = (up, down)
            seed = up
        transfers = {}
        for first, second in zip(part, part[1:]):
            key = (first.voice, second.voice)
            if key[0] == key[1] or key in transfers:
                continue
            middle = (np.array(voices[key[0]].target) + voices[key[1]].target) / 2
            middle += [0, -self.base_y, self.clearance + self.lift + 0.012]
            transfers[key] = self.inverse(middle, poses[key[0]][0])
        self.controller = StrokeController(self.names, part, poses, transfers, advance_s=0.055 if self.piano else 0.007)
        return poses[part[0].voice][0]
