# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Joint-space seating and left-hand registration for the G1 concert."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from resonance import PHYSICS_HZ, Resonator
from scipy.spatial.transform import Rotation

QUARTET = ("violin_1", "violin_2", "viola", "cello")
OPEN_MIDI = ((55, 62, 69, 76), (55, 62, 69, 76), (48, 55, 62, 69), (36, 43, 50, 57))
SCALES = (0.328, 0.328, 0.370, 0.690)
SEAT_Z = {"piano": -0.16, "drums": -0.25680142, "cello": -0.25680142}
# Changes in ankle location from FK with hip/knee (-0.34, 0.68) -> (-1.39, 1.73).
FOOT_X = 0.218861
PIANO_FOOT_Z = 0.09680142


def string_frame(idx):
    """Origin at the pluck point, columns toward tail, across strings, and out of the belly."""
    if idx == 3:
        origin = np.array([0.229, 0.026, 0.614])
        tail = np.array([0.24, -0.20, -0.95])
        up = np.array([0.97, 0.0, 0.24])
    else:
        origin = np.array([0.155, 0.13, 1.167])
        tail = np.array([-0.86, -0.49, 0.075])
        up = np.array([0.18, -0.43, 0.885])
    tail /= np.linalg.norm(tail)
    lateral = np.cross(up, tail)
    lateral /= np.linalg.norm(lateral)
    return origin, np.column_stack((tail, lateral, np.cross(tail, lateral)))


def string_modes(idx, j):
    f = 440 * 2 ** ((OPEN_MIDI[idx][j] - 69) / 12)
    tension = (51, 51, 60, 115)[idx]
    length, pluck = SCALES[idx], 0.22
    density = tension / (2 * length * f) ** 2
    modes = Resonator(True, length, density=density, tension=tension, strike=pluck)
    # A taut string under a point load forms two straight segments. The mass follows
    # from integrating the square of this triangular displacement shape.
    modes.contact_mass = density * length / 3
    string_k = tension / (length * pluck * (1 - pluck))
    # Coupling and distributed string act in series. The parallel support
    # supplies the rest of the static point stiffness at the contact patch.
    modes.coupling_k = 0.20 * string_k
    modes.support_k = string_k / 1.20
    return modes


def string_offsets(idx):
    spacing = (0.0108, 0.0108, 0.0120, 0.018)[idx]
    return [(1.5 - j) * spacing for j in range(4)]


def registration(body_labels, world_poses):
    """Measured stage registration for mounting each robot and registering each instrument neck."""
    result = {}
    for role in ("piano", "drums", *QUARTET):
        links = {name.rsplit("/", 1)[-1]: i for i, name in enumerate(body_labels) if name.startswith(role + "/")}
        station = {"pelvis_world_xyzw": world_poses[links["pelvis"]].tolist()}

        def in_wrist(side, child):
            wrist = world_poses[links[side + "_wrist_yaw_link"]]
            body = world_poses[links[child]]
            inverse = Rotation.from_quat(wrist[3:]).inv()
            return np.r_[
                inverse.apply(body[:3] - wrist[:3]), (inverse * Rotation.from_quat(body[3:])).as_quat()
            ].tolist()

        if role in QUARTET:
            station["instrument_in_left_wrist_xyzw"] = in_wrist("left", "instrument_case")
        if "left_palm_link" in links:
            station["wuji_palm_in_wrist_xyzw"] = {
                side: in_wrist(side, side + "_palm_link") for side in ("left", "right")
            }
        result[role] = station
    return result


def held_model(source, dest, idx):
    """Register the neck in the thumb/index web and put the instrument on that wrist's tree."""
    model = mujoco.MjModel.from_xml_path(str(source))
    data = mujoco.MjData(model)
    origin, axes = string_frame(idx)
    origin = origin - [0, 0, SEAT_Z.get(QUARTET[idx], 0)]
    wrist = model.body("left_wrist_yaw_link").id
    # Joint-space fits to a thumb on the neck and two curved fingers over open strings.
    # The two violins share geometry. Register each case after applying its measured G1 pose.
    names = [
        "left_" + n + "_joint"
        for n in (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
            "hand_thumb_0",
            "hand_thumb_1",
            "hand_thumb_2",
            "hand_index_0",
            "hand_index_1",
            "hand_middle_0",
            "hand_middle_1",
        )
    ]
    violin = (-0.973, 0.599, 0.690, 1.145, -1.329, 1.498, -0.935, 0.265, 0.420, 1.058, -0.451, -1.275, -0.605, -1.076)
    viola = (-1.027, 0.610, 0.779, 1.292, -1.285, 1.391, -0.894, 0.194, 0.347, 1.142, -0.447, -1.090, -0.614, -1.044)
    cello = (-2.200, 1.287, -0.464, 0.020, -1.972, 1.573, 0.446, 0.130, -0.398, 0.014, -1.571, -1.745, -1.125, -1.430)
    setup = {}
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_palm_link") >= 0:
        from wuji import neck_posture

        targets = neck_posture(idx, names[:7])
    else:
        targets = dict(zip(names, (violin, violin, viola, cello)[idx], strict=True))
    for name, angle in targets.items():
        joint = model.joint(name)
        setup[name] = float(np.clip(angle, *joint.range))
        data.qpos[joint.qposadr[0]] = setup[name]
    mujoco.mj_kinematics(model, data)
    basis = data.xmat[wrist].reshape(3, 3)
    relative = basis.T @ (origin - data.xpos[wrist])
    quat = Rotation.from_matrix(basis.T @ axes).as_quat(scalar_first=True)

    def vec(v):
        return " ".join(f"{i:.10g}" for i in v)

    tree = ET.parse(source)
    tree.find("compiler").set("meshdir", str((source.parent / tree.find("compiler").get("meshdir", ".")).resolve()))
    hand = tree.find(".//body[@name='left_wrist_yaw_link']")
    case = ET.SubElement(hand, "body", name="instrument_case", pos=vec(relative), quat=vec(quat))
    mass = (0.46, 0.46, 0.55, 2.6)[idx]
    length = SCALES[idx]
    ET.SubElement(
        case,
        "inertial",
        mass=str(mass),
        pos="0 0 -0.04",
        diaginertia=vec(mass * length**2 * np.array([0.037, 0.147, 0.17])),
    )
    for j, dy in enumerate(string_offsets(idx)):
        wire = ET.SubElement(case, "body", name=f"wire_{j}", pos=vec([0, dy, 0]))
        modes = string_modes(idx, j)
        ET.SubElement(wire, "inertial", mass=str(modes.contact_mass), pos="0 0 0", diaginertia="1e-7 1e-7 1e-7")
        ET.SubElement(
            wire,
            "joint",
            type="slide",
            name=f"wire_{j}_motion",
            axis="0 0 1",
            stiffness=str(modes.support_k + modes.coupling_k),
            # At the contact rate, k*(q + dt*v) adds k*dt to implicit velocity damping.
            damping=str(1.20 * modes.support_k / PHYSICS_HZ + 2 * modes.decay[0] * modes.contact_mass),
            armature="0",
            limited="false",
        )
    tree.write(dest)
    return setup
