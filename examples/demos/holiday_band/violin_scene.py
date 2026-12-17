# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Geometry, Wuji fingertip registration and actuator targets for the violin bench."""

import xml.etree.ElementTree as ET

import mujoco
import newton
import numpy as np
from lutherie import add_strings
from players import ARM_JOINTS
from posture import string_frame, string_offsets
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from violin_string import LENGTH
from wuji import assemble, motor_names, neck_posture

ORIGIN, AXES = string_frame(0)
BRIDGE = 0.22 * LENGTH
NUT = BRIDGE - LENGTH
Y = string_offsets(0)[1]
CROWN = 0.043
BOW_AXIS = np.array([0.0, 1.0, -Y / CROWN])
BOW_AXIS /= np.linalg.norm(BOW_AXIS)
NORMAL = np.cross([1, 0, 0], BOW_AXIS)
BOW_LENGTH = 0.64
HAIR_GAP = 0.018
STOP = LENGTH * (1 - 2 ** (-2 / 12))
HZ = 600
DURATION = 3.6


def text(values):
    return " ".join(f"{v:.9g}" for v in values)


def world(xyz):
    return ORIGIN + AXES @ xyz


def dress_fingerboard(vertices):
    """Raise the ebony board to the measured 0.65 mm first-position action."""
    y = vertices[:, 1]
    correction = 0.00535 + 0.0034 * (y / 0.012) ** 2 + (Y**2 - y**2) / (2 * CROWN)
    vertices[:, 2] += correction * np.clip((-0.02 * LENGTH - vertices[:, 0]) / (0.45 * LENGTH), 0, 1)


def visual_violin(root, *, concert_geometry=False):
    """Reuse the concert luthier's carved shell, scroll, bridge and fingerboard."""
    b = newton.ModelBuilder()
    case = b.add_body(label="violin_1/instrument_case")
    for j in range(4):
        b.add_body(label=f"violin_1/wire_{j}")
    add_strings(b, 0, 0, -1)
    body = ET.SubElement(
        root.find("worldbody"),
        "body",
        name="study_violin",
        pos=text(ORIGIN),
        quat=text(Rotation.from_matrix(AXES).as_quat(scalar_first=True)),
    )
    for i, flags in enumerate(b.shape_flags):
        if b.shape_body[i] != case or not flags & int(newton.ShapeFlags.VISIBLE):
            continue
        label = b.shape_label[i]
        if "speaking_string" in label and not concert_geometry:
            continue
        kind = newton.GeoType(b.shape_type[i]).name.lower()
        pose = np.asarray(b.shape_transform[i])
        size = np.asarray(b.shape_scale[i])
        attrs = dict(
            type=kind,
            pos=text(pose[:3]),
            quat=text(pose[[6, 3, 4, 5]]),
            rgba=text([*b.shape_color[i], 1]),
            contype="0",
            conaffinity="0",
            group="2",
        )
        if kind == "mesh":
            mesh = b.shape_source[i]
            name = f"luthier_{i}"
            vertices = np.array(mesh.vertices, copy=True)
            if label.endswith("_fingerboard") and not concert_geometry:
                dress_fingerboard(vertices)
            ET.SubElement(
                root.find("asset"),
                "mesh",
                name=name,
                vertex=text(vertices.ravel()),
                face=" ".join(map(str, np.asarray(mesh.indices).ravel())),
                inertia="shell",
            )
            attrs["mesh"] = name
        else:
            attrs["size"] = text(size[: {"sphere": 1, "cylinder": 2, "capsule": 2, "box": 3, "ellipsoid": 3}[kind]])
        ET.SubElement(body, "geom", **attrs)
    if concert_geometry:
        return
    for j, y in enumerate(string_offsets(0)):
        z = (Y**2 - y**2) / (2 * CROWN)
        ET.SubElement(
            body,
            "geom",
            name=f"speaking_{j}",
            type="capsule",
            size="0.00043",
            fromto=text([NUT, y, z, BRIDGE, y, z]),
            rgba=".78 .79 .82 1",
            contype="0",
            conaffinity="0",
        )


def scene(directory, g1, hand, bowed):
    path = directory / "study.xml"
    posture = assemble(g1, hand, path, "violin_1")
    tree = ET.parse(path)
    root = tree.getroot()
    pelvis = root.find(".//body[@name='pelvis']")
    pelvis.remove(pelvis.find("freejoint"))
    posture.update(neck_posture(0, [f"left_{j}_joint" for j in ARM_JOINTS]))
    posture.update(
        dict(
            zip(
                [f"right_{j}_joint" for j in ARM_JOINTS],
                [-1.249, -0.511, 0.484, 0.27, -0.313, -1.208, 0.299],
                strict=True,
            )
        )
    )
    if bowed:
        # Joint-space fit to the five manufacturer's CAD caps around the frog and leather.
        arm = (-1.205739, -0.982266, 0.257157, -0.833203, -0.201302, -0.409622, 0.681064)
        fingers = (
            0.861483,
            -0.004390,
            1.382540,
            -0.091607,
            0.801959,
            -0.369395,
            0.430997,
            0.776806,
            1.131760,
            0.002928,
            0.005451,
            0.752389,
            1.362085,
            0.370000,
            0.129732,
            0.852919,
            1.558423,
            0.135988,
            0.265371,
            0.175580,
        )
        posture.update(zip([f"right_{joint}_joint" for joint in ARM_JOINTS], arm, strict=True))
        posture.update(zip(motor_names("right"), fingers, strict=True))
    tree.write(path)
    return tree, path, posture


class Player:
    def __init__(self, model, posture, bowed):
        self.model = model
        self.data = mujoco.MjData(model)
        self.bowed = bowed
        for name, angle in posture.items():
            joint = model.joint(name)
            self.data.qpos[joint.qposadr[0]] = np.clip(angle, *joint.range)
        self.rest = self.data.qpos.copy()
        self.fk(self.rest)
        self.caps = {side: self.cap_mesh(side, 2) for side in ("left", "right")}
        self.bow_fingers = [self.cap_mesh("right", i) for i in range(1, 6)] if bowed else []
        self.poles = {}
        for side in self.caps:
            body, points = self.caps[side]
            direction = self.basis(body).T @ (-AXES[:, 2])
            projection = points @ direction
            self.poles[side] = points[projection > projection.max() - 0.0003].mean(axis=0)
        self.palm = model.body("right_palm_link").id
        self.bow = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "study_bow")
        self.grip_axes = [model.joint(n).qposadr[0] for n in motor_names("right")]
        # Handover registration in the right palm CAD frame. IK uses this nominal grip.
        self.grip = np.array([0.07371316, -0.00232238, 0.10011807])
        self.angle = self.basis(self.palm).copy()
        self.slant = self.angle.T @ (AXES @ BOW_AXIS)
        self.normal = self.angle.T @ (AXES @ NORMAL)

    def cap_mesh(self, side, digit):
        model = self.model
        body = model.body(f"{side}_finger{digit}_link4").id
        mesh = model.mesh(f"{side}_finger{digit}_tip_link")
        geom = next(i for i in range(model.ngeom) if model.geom_bodyid[i] == body and model.geom_dataid[i] == mesh.id)
        points = model.mesh_vert[mesh.vertadr[0] : mesh.vertadr[0] + mesh.vertnum[0]]
        local = Rotation.from_quat(model.geom_quat[geom], scalar_first=True).apply(points) + model.geom_pos[geom]
        return body, local

    def grip_clearances(self):
        """Signed shortest cap-to-frog or cap-to-leather distance for the measured hand pose."""
        grip_basis = self.basis(self.bow) @ np.column_stack(
            (np.cross(-self.slant, self.normal), -self.slant, self.normal)
        )
        distances = []
        for body, points in self.bow_fingers:
            points = (points @ self.basis(body).T + self.data.xpos[body] - self.frog(self.bow)) @ grip_basis
            box = np.abs(points - [0, 0, -0.006]) - [0.006, 0.019, 0.010]
            frog = np.linalg.norm(np.maximum(box, 0), axis=1) + np.minimum(box.max(axis=1), 0)
            rod = points.copy()
            rod[:, 1] -= np.clip(rod[:, 1], -0.035, 0.052)
            distances.append(float(np.minimum(np.linalg.norm(rod, axis=1) - 0.007, frog).min()))
        return distances

    def fk(self, q):
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def basis(self, body):
        return self.data.xmat[body].reshape(3, 3)

    def point(self, side):
        body = self.caps[side][0]
        return self.data.xpos[body] + self.basis(body) @ self.poles[side]

    def frog(self, body=None):
        body = self.palm if body is None else body
        return self.data.xpos[body] + self.basis(body) @ self.grip

    def squeeze(self, initial):
        """Set bounded finger servo preload against the sides of the frog and leather."""
        preload = np.array(
            [
                0.128183,
                0.265982,
                -0.355962,
                -0.118331,
                0.241392,
                -0.126019,
                0.512171,
                -0.655674,
                -0.083828,
                -0.041277,
                0.454008,
                0.077037,
                -0.409996,
                0.165777,
                0.051538,
                -0.191472,
                -0.092862,
                0.017465,
                -0.046656,
                0.060881,
            ]
        )
        limits = np.array([self.model.joint(n).range for n in motor_names("right")]).T
        commands = np.zeros_like(initial)
        fingers = initial[self.grip_axes]
        commands[self.grip_axes] = np.clip(fingers + preload, *limits) - fingers
        return commands

    def solve(self, side, xyz, seed):
        names = [f"{side}_{s}_joint" for s in ARM_JOINTS]
        if side == "left":
            names += [f"left_finger2_joint{i}" for i in range(1, 5)]
        idx = [self.model.joint(n).qposadr[0] for n in names]
        bounds = np.array([self.model.joint(n).range for n in names]).T

        def error(angles):
            q = seed.copy()
            q[idx] = angles
            self.fk(q)
            bow = self.bowed and side == "right"
            tip = self.frog() if bow else self.point(side)
            if bow:
                # Fit the point of actual hair/string intersection as well as the frog.
                basis = self.basis(self.palm)
                along = float((xyz - world([BRIDGE - 0.044, Y, 0])) @ (AXES @ BOW_AXIS))
                tip = (
                    tip
                    - along * (basis @ self.slant - AXES @ BOW_AXIS)
                    - HAIR_GAP * (basis @ self.normal - AXES @ NORMAL)
                )
            rotation = Rotation.from_matrix(self.angle.T @ self.basis(self.palm)).as_rotvec() if bow else []
            weights = np.array([0.0009] * 7 + [0.00012] * (len(idx) - 7))
            return np.r_[tip - xyz, 0.028 * np.asarray(rotation), weights * (angles - seed[idx])]

        result = least_squares(error, seed[idx], bounds=bounds, ftol=1e-11, max_nfev=140)
        q = seed.copy()
        q[idx] = result.x
        residual = np.linalg.norm(error(result.x)[:3])
        if residual > 0.002:
            raise ValueError(f"{side} target {xyz} outside workspace by {residual * 1000:.1f} mm")
        return q
