# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fit the manufacturer's paired first-generation Wuji hands to a Unitree G1."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

REVISION = "9d718e1f9cec3f2916094d2a53d4abc2240505d9"
# Relative to the last index joint, including the manufacturer's fingertip cap.
TIP = (-0.00105, 0.0002, 0.029)


def grip_gains(servo, stiffness_ratio):
    """Increase closed-loop stiffness and preserve the manufacturer's torque saturation."""
    servo.set("kp", str(float(servo.get("kp")) * stiffness_ratio))
    servo.set("kv", str(float(servo.get("kv")) * np.sqrt(stiffness_ratio)))


def motor_names(side):
    """Return the five-by-four native joint ordering, from thumb through little finger."""
    return [f"{side}_finger{i}_joint{j}" for i in range(1, 6) for j in range(1, 5)]


def wuji_axes(builder, roles):
    """Map finger-major manufacturer names to this model's generalized coordinates."""
    axes = {
        label.split("/", 1)[0] + "/" + label.rsplit("/", 1)[-1]: builder.joint_q_start[i]
        for i, label in enumerate(builder.joint_label)
    }
    names = [role + "/" + name for role in roles for side in ("left", "right") for name in motor_names(side)]
    return names, [axes[n] for n in names]


def neck_posture(idx, arm_joints):
    """Five fitted fingertips on each neck and the seven supporting G1 axes."""
    violin = (
        (-0.8395, 0.4495, 0.639, 1.0284, -1.5081, 1.6144, -1.0675),
        (0.9789, -0.1387, 0.8432, 0.7633),
        (0.458, -0.37, 0.9729, 0.7711),
        (0.5432, -0.0154, 0.9485, 0.7219),
        (0.4107, 0.1264, 0.9539, 0.7612),
        (0.1937, 0.267, 0.8913, 0.7857),
    )
    viola = (
        (-0.8756, 0.4377, 0.7553, 1.1132, -1.4151, 1.5167, -1.048),
        (0.9678, -0.1387, 0.7562, 0.707),
        (0.4055, -0.37, 0.8652, 0.6675),
        (0.5564, -0.0185, 0.8371, 0.6395),
        (0.4795, 0.163, 0.8404, 0.6629),
        (0.3032, 0.3587, 0.7717, 0.671),
    )
    cello = (
        (-1.9323, 1.6914, -0.1564, 0.02, -1.9722, 1.6144, -0.3172),
        (1.6033, -0.1083, 0.0883, 0.0216),
        (-0.1585, -0.37, 1.5485, 1.5753),
        (-0.163, 0.2951, 1.2514, 1.3098),
        (-0.1226, 0.3625, 0.8607, 0.885),
        (0.3843, 0.2955, -0.0057, 0.0323),
    )
    groups = (violin, violin, viola, cello)[idx]
    angles = [angle for group in groups for angle in group]
    return dict(zip([*arm_joints, *motor_names("left")], angles, strict=True))


def finger_posture(role, side):
    """Position targets in radians in Wuji's native finger-major motor order."""
    thumb = (0.48, 0.19, 0.25, 0.23)
    index = (0.25, 0.0, 0.36, 0.25)
    others = (0.63, 0.0, 0.83, 0.55)
    if role == "drums":
        # Native motor angles for wrapping each digit around the handle.
        if side == "left":
            fingers = (
                (0.11796, 0.57068, 1.30116, -0.45801),
                (0.84331, -0.29751, 1.54828, 1.56006),
                (1.26068, -0.13101, 1.5203, 1.47537),
                (1.45025, -0.16499, 1.53193, 1.51926),
                (1.40344, -0.14528, 1.54899, 1.57319),
            )
        else:
            fingers = (
                (0.27194, 0.45151, 0.82153, -0.07983),
                (0.95061, 0.13161, 1.54538, 1.52917),
                (1.21939, 0.01446, 1.51348, 1.44146),
                (1.41741, -0.02792, 1.51555, 1.47035),
                (1.43364, -0.04826, 1.54821, 1.57178),
            )
        angles = np.ravel(fingers)
        return dict(zip(motor_names(side), angles, strict=True))
    elif side == "left" and role != "piano":
        thumb, index, others = (0.76, 0.34, 0.30, 0.36), (0.65, 0.04, 0.70, 0.46), (0.55, 0.0, 0.62, 0.48)
    elif side == "right" and role != "piano":
        index = (0.15, 0.0, 0.21, 0.19)
    elif role == "piano":
        if side == "right":
            index = (0.49, 0.0, 0.57, 0.32)
            others = (0.13, 0.0, 0.22, 0.16)
        else:
            index = others = (0.23, 0.0, 0.28, 0.16)
    return {
        f"{side}_finger{i}_joint{j}": q
        for i, angles in enumerate((thumb, index, others, others, others), 1)
        for j, q in enumerate(angles, 1)
    }


def assemble(g1, hand, destination, role):
    """Compose two unscaled MJCF hands, keeping each native motor, inertia and collision mask."""
    tree = ET.parse(g1 / "g1.xml")
    root = tree.getroot()
    root.remove(root.find("keyframe"))
    compiler = root.find("compiler")
    compiler.set("meshdir", str((g1 / "assets").resolve()))
    assets, motors = root.find("asset"), root.find("actuator")
    adapter = hand / "attachment/unitree-g1-attachment/unitree-g1-docking-adapter.stl"
    ET.SubElement(assets, "mesh", name="wuji_g1_adapter", file=str(adapter.resolve()), scale="0.001 0.001 0.001")
    settings = {}
    for side, sign in (("left", -1), ("right", 1)):
        wrist = root.find(f".//body[@name='{side}_wrist_yaw_link']")
        wrist.remove(wrist.find(f"geom[@mesh='{side}_rubber_hand']"))
        # Unitree's separate wrist-yaw inertia from g1_29dof_rev_1_0.urdf, excluding the rubber hand.
        wrist.find("inertial").attrib = {
            "pos": f"0.02200381568 {-sign * 0.00049485096} 0.00053861123",
            "mass": "0.08457647",
            "fullinertia": (
                "4.929128828e-5 5.973338134e-5 3.928083826e-5 "
                f"{sign * 4.5735494e-7} 4.45867591e-6 {-sign * 4.3217198e-7}"
            ),
        }
        adapter_body = ET.SubElement(wrist, "body", name=side + "_wuji_adapter", pos=f"0.045 {-sign * 0.003} 0")
        ET.SubElement(
            adapter_body,
            "geom",
            mesh="wuji_g1_adapter",
            type="mesh",
            density="1200",
            pos="0.0037 -0.00304 0",
            quat="0.70710678 0 0 -0.70710678",
            rgba="0.16 0.17 0.18 1",
        )
        description = ET.parse(hand / "body" / "mjcf" / (side + ".xml")).getroot()
        for mesh in description.findall("asset/mesh"):
            mesh.set("file", str((hand / "body" / "meshes" / side / mesh.get("file")).resolve()))
            assets.append(mesh)
        palm = description.find("worldbody/body")
        palm.set("pos", f"0.0615 {-sign * 0.003} 0")
        palm.set("quat", "0.5 0.5 0.5 0.5" if sign == 1 else "0.5 -0.5 0.5 -0.5")
        wrist.append(palm)
        # Keep Wuji defaults independent from the G1's inherited joint and servo class.
        defaults = ET.SubElement(root.find("default"), "default", {"class": side + "_wuji"})
        defaults.append(description.find("default/joint"))
        palm.set("childclass", defaults.get("class"))
        for servo in description.findall("actuator/position"):
            if role == "drums":
                grip_gains(servo, 6)
            motors.append(servo)
        settings.update(finger_posture(role, side))
    tree.write(destination)
    model = mujoco.MjModel.from_xml_path(str(destination))
    data = mujoco.MjData(model)
    for name, q in settings.items():
        joint = model.joint(name)
        settings[name] = float(np.clip(q, *joint.range))
        data.qpos[joint.qposadr[0]] = settings[name]
    mujoco.mj_kinematics(model, data)
    for side in ("left", "right"):
        # Flat pad frame expressed on the actual distal phalanx at playing flexion.
        wrist = model.body(side + "_wrist_yaw_link").id
        distal = model.body(side + "_finger2_link4").id
        local = data.xmat[distal].reshape(3, 3).T @ data.xmat[wrist].reshape(3, 3)
        quat = Rotation.from_matrix(local).as_quat(scalar_first=True)
        ET.SubElement(
            root.find(f".//body[@name='{side}_finger2_link4']"),
            "body",
            name=side + "_playing_tip",
            pos=" ".join(map(str, TIP)),
            quat=" ".join(map(str, quat)),
        )
    tree.write(destination)
    return settings
