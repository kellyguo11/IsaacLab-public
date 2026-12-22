# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Grand piano actions, concert drum hardware and stage geometry."""

import math
from dataclasses import dataclass

import newton
import numpy as np
import warp as wp
from resonance import PHYSICS_HZ, STRIKE_FRACTION, WIRE_DENSITY, WIRE_TENSION, Resonator

PIANO_Y = 0.55
KEY_Z = 0.72
KEY_X = 0.405
KEY_PITCH = 0.0235
PAD_OFFSET = (0.046, 0.0, -0.026)
PAD_HALF = (0.006, 0.006, 0.004)
MALLET_OFFSET = (0.245, 0.0, -0.055)
MALLET_RADIUS = 0.015
KICK_RADIUS = 0.021
KICK_KH = 5.0e7
SOLE_KH = 2.4e7
PICK_KH = 7.0e6
PICK_RADIUS = 0.0034
WOOD = (0.29, 0.095, 0.047)
GOLD = (0.89, 0.62, 0.21)
GREEN = (0.035, 0.21, 0.13)
RED = (0.57, 0.064, 0.075)
IVORY = (0.96, 0.91, 0.79)


def pose(x, y, z):
    return wp.transform(wp.vec3(x, y, z), wp.quat_identity())


def passive(**kwargs):
    return newton.ModelBuilder.ShapeConfig(
        density=0.0, has_shape_collision=False, has_particle_collision=False, **kwargs
    )


def fixture():
    return newton.ModelBuilder.ShapeConfig(density=0.0, gap=0.0, margin=0.0, mu=0.65)


def compliant(kh):
    return newton.ModelBuilder.ShapeConfig(
        kh=kh,
        is_hydroelastic=True,
        gap=0.0,
        margin=0.0,
        density=620,
        sdf_target_voxel_size=0.0015,
        sdf_narrow_band_range=(-0.009, 0.009),
    )


def box(builder, body, xyz, half, color, cfg=None, label=None):
    return builder.add_shape_box(
        body,
        xform=pose(*xyz),
        hx=half[0],
        hy=half[1],
        hz=half[2],
        cfg=passive() if cfg is None else cfg,
        color=color,
        label=label,
    )


@dataclass
class Voice:
    name: str
    target: tuple[float, float, float]  # top of playing surface
    source: tuple[float, float, float]  # acoustic radiation center
    receiver: int  # shape that receives the sound-producing impact
    exciter: int  # hammer or mallet shape
    size: float  # string length or membrane radius
    modes: Resonator
    family: str = "grand"
    axis: int = 2
    normal: tuple[float, float, float] | None = None


def white_key_face(low, high):
    """Closed keytop with shoulders cut around the two adjacent black keys."""
    front, shoulder, rear, width = -0.124, -0.054, 0.029, 0.0112
    outline = list(
        dict.fromkeys(
            (
                (front, -width),
                (shoulder, -width),
                (shoulder, low),
                (rear, low),
                (rear, high),
                (shoulder, high),
                (shoulder, width),
                (front, width),
            )
        )
    )
    n = len(outline)
    vertices = [(x, y, z) for z in (-0.008, 0.008) for x, y in outline]
    vertices.extend([(-0.089, 0, -0.008), (-0.089, 0, 0.008)])
    triangles = []
    for i in range(n):
        j = (i + 1) % n
        triangles.extend((2 * n, j, i, 2 * n + 1, i + n, j + n, i, j, j + n, i, j + n, i + n))
    return newton.Mesh(np.asarray(vertices, dtype=np.float32), triangles, compute_inertia=False)


def add_piano(builder, *, key_range=range(21, 109), physics_hz=PHYSICS_HZ):
    """Each weighted key lifts a jack that throws a hinged felt hammer against its speaking wire."""
    voices, keys = [], []
    felt = newton.ModelBuilder.ShapeConfig(density=520, ke=6e4, kd=50, gap=0.0)
    white_index = -1
    key_faces = {}
    for i, midi in enumerate(range(21, 109)):
        black = midi % 12 in (1, 3, 6, 8, 10)
        white_index += int(not black)
        if midi not in key_range:
            continue
        # A0 and C8 are white keys 0 and 51. Their midpoint faces the seated pelvis.
        y = PIANO_Y + (25.5 - white_index - 0.5 * black) * KEY_PITCH
        hz = 440 * 2 ** ((midi - 69) / 12)
        length = min(1.53, np.sqrt(WIRE_TENSION / WIRE_DENSITY) / (2 * hz))
        density = WIRE_TENSION / (2 * hz * length) ** 2
        pivot = (KEY_X + 0.084, y, KEY_Z - 0.008)
        key = builder.add_link(xform=pose(*pivot), label=f"key_{midi}")
        # Narrow shanks pass between neighboring black actions behind the white key fronts.
        if black:
            box(builder, key, (0.027, 0, 0), (0.077, 0.0048, 0.008), WOOD, felt)
        else:
            # Leave 2 mm above the timber for the white key covering.
            box(builder, key, (0.009, 0, -0.001), (0.095, 0.0048, 0.007), WOOD, felt)
        if not black:
            balance = newton.ModelBuilder.ShapeConfig(
                density=7400, has_shape_collision=False, has_particle_collision=False
            )
            box(builder, key, (0.070, 0, -0.004), (0.012, 0.0046, 0.007), GOLD, balance)
        if black:
            key_x, height, half_length, width = -0.010, 0.013, 0.044, 0.0063
        else:
            key_x, height, half_length, width = -0.092, 0.0, 0.032, 0.0112
        keys.append(
            box(
                builder,
                key,
                (key_x, 0, height),
                (half_length, width, 0.008),
                (0.035, 0.040, 0.046) if black else IVORY,
                compliant(1.8e10),
            )
        )
        if not black:
            # Keep the calibrated collision face and cover the wooden lever
            # with one continuous keytop, including the exposed front lip.
            builder.shape_flags[keys[-1]] &= ~int(newton.ShapeFlags.VISIBLE)
            cut = 0.0052
            low = -cut if (midi + 1) % 12 in (1, 3, 6, 8, 10) else -0.0112
            high = cut if (midi - 1) % 12 in (1, 3, 6, 8, 10) else 0.0112
            if (low, high) not in key_faces:
                key_faces[low, high] = white_key_face(low, high)
            builder.add_shape_mesh(key, mesh=key_faces[low, high], cfg=passive(), color=IVORY, label="white_key_face")
        joint = builder.add_joint_revolute(
            -1,
            key,
            parent_xform=pose(*pivot),
            axis=(0, -1, 0),
            limit_lower=-0.003,
            # The white key front is 124 mm from the balance pin. Its two stops
            # give 10.1 mm of dip, including the -0.003 rad resting angle.
            limit_upper=0.110 if black else 0.0784,
            stiffness=0.28,
            damping=0.003,
            armature=0.00007,
            label=f"key_hinge_{i}",
        )
        key_joint = joint
        x = pivot[0] + 0.088
        # The jack pivots against a stationary regulating button near the end of travel.
        # Its crown rolls clear of the hammer knuckle, allowing the hammer to rebound.
        jack_local = (0.084, 0, 0.007)
        jack_origin = (pivot[0] + jack_local[0], y, pivot[2] + jack_local[2])
        jack = builder.add_link(xform=pose(*jack_origin), label=f"jack_{midi}")
        box(builder, jack, (0.002, 0, 0.008), (0.002, 0.0024, 0.008), WOOD, felt)
        builder.add_shape_sphere(jack, xform=pose(0.006, 0, 0.0165), radius=0.0023, color=IVORY, cfg=felt)
        box(builder, jack, (0.007, 0, 0.003), (0.005, 0.0036, 0.0015), WOOD, felt)
        joint = builder.add_joint_revolute(
            key,
            jack,
            parent_xform=pose(*jack_local),
            axis=(0, 1, 0),
            limit_lower=-0.02,
            limit_upper=0.92,
            stiffness=0.009,
            damping=0.00008,
            armature=0.00000035,
            label=f"jack_pivot_{midi}",
        )
        # Include the jack in the same kinematic tree as its parent.
        builder.add_articulation([key_joint, joint])
        box(
            builder,
            -1,
            (jack_origin[0] + 0.011, y + 0.0026, jack_origin[2] + 0.0095),
            (0.0022, 0.0016, 0.0015),
            GOLD,
        )
        # The key lifts the knuckle near the flange. The longer shank carries the
        # felt head away from the player, across the pinblock to the speaking wire.
        knuckle_arm = 0.036
        head_arm = 0.292
        flange = (x - knuckle_arm, y, KEY_Z + 0.028)
        strike_x = flange[0] + head_arm
        hammer = builder.add_link(xform=pose(*flange), label=f"hammer_{midi}")
        box(builder, hammer, (head_arm / 2, 0, 0.001), (head_arm / 2, 0.0018, 0.0018), WOOD, felt)
        box(builder, hammer, (knuckle_arm, 0, -0.005), (0.0036, 0.0042, 0.005), WOOD, felt)
        tip = builder.add_shape_capsule(
            hammer,
            xform=pose(head_arm, 0, 0.011),
            radius=0.0039,
            half_height=0.0040,
            cfg=newton.ModelBuilder.ShapeConfig(density=520, ke=8.0e5, kd=65.0, gap=0.0),
            color=(0.79, 0.65, 0.56),
        )
        joint = builder.add_joint_revolute(
            -1,
            hammer,
            parent_xform=pose(*flange),
            axis=(0, -1, 0),
            limit_lower=0.0,
            limit_upper=0.28,
            damping=0.00010,
            armature=0.000018,
            collision_filter_parent=False,
            label=f"hammer_flange_{midi}",
        )
        builder.add_articulation([joint])
        # Resting felt-to-wire blow distance in the regulated grand action.
        string_z = flange[2] + 0.0189 + 0.046
        # The lower face is the string's transverse driving point. Back the
        # face in the direction of compression so a fast hammer cannot tunnel
        # through a thin two-sided box and come to rest above the wire.
        strike = (strike_x, y, string_z + 0.001)
        string = builder.add_link(xform=pose(*strike), label=f"string_{i}")
        modes = Resonator(string=True, size=length, density=density, physics_hz=physics_hz)
        mass = float(modes.port_mass)
        receiver = box(
            builder,
            string,
            (-0.005, 0, 0.015),
            (0.020, 0.004, 0.016),
            GOLD,
            newton.ModelBuilder.ShapeConfig(density=mass / (8 * 0.020 * 0.004 * 0.016), ke=8.0e5, kd=65.0, gap=0),
        )
        builder.shape_flags[receiver] &= ~int(newton.ShapeFlags.VISIBLE)
        joint = builder.add_joint_prismatic(
            -1,
            string,
            parent_xform=pose(*strike),
            axis=(0, 0, 1),
            stiffness=0.0,
            damping=0.0,
            armature=0.0,
            label=f"string_displacement_{i}",
        )
        builder.add_articulation([joint])
        start = strike_x - STRIKE_FRACTION * length
        course = 1 if midi < 32 else 2 if midi < 49 else 3
        for strand in range(course):
            box(
                builder,
                -1,
                (start + length / 2, y + (strand - (course - 1) / 2) * 0.0022, string_z + 0.001),
                (length / 2, 0.00075, 0.00075),
                GOLD,
            )
        for side, anchor_x in (("front", start), ("hitch", start + length)):
            box(
                builder,
                -1,
                (anchor_x, y, (string_z + 0.693) / 2),
                (0.003, 0.005, (string_z - 0.693) / 2),
                WOOD,
                label=f"{side}_bearing_{midi}",
            )
            builder.add_shape_sphere(-1, xform=pose(anchor_x, y, string_z), radius=0.002, cfg=passive(), color=GOLD)
        voices.append(
            Voice(
                ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")[midi % 12] + str(midi // 12 - 1),
                (KEY_X + 0.074 * black, y, KEY_Z + height),
                (start + length * 0.65, y, string_z),
                receiver,
                tip,
                length,
                modes,
            )
        )
    return voices, keys


def cymbal_mount(builder, name, center):
    """Two passive tilt axes represent the felt washer and loose center bolt."""
    parent = -1
    hinges = []
    closed = name == "hi_hat"
    for i, axis in enumerate(((1, 0, 0), (0, 1, 0))):
        link = builder.add_link(
            xform=pose(*center),
            mass=0.003,
            inertia=wp.mat33(0.00001, 0, 0, 0, 0.00001, 0, 0, 0, 0.00001),
            label=f"{name}_mount_{i}",
        )
        limit = 0.008 if closed else 0.12
        hinges.append(
            builder.add_joint_revolute(
                parent,
                link,
                parent_xform=pose(*center) if i == 0 else pose(0, 0, 0),
                axis=axis,
                stiffness=26.0 if closed else 1.45,
                damping=0.045 if closed else 0.011,
                limit_lower=-limit,
                limit_upper=limit,
                armature=0.00045,
                label=f"{name}_tilt_{i}",
            )
        )
        parent = link
    return parent, hinges


def stand_foot(builder, x, y):
    builder.add_shape_ellipsoid(
        -1,
        xform=pose(x, y, 0.010),
        rx=0.016,
        ry=0.013,
        rz=0.010,
        color=(0.038, 0.035, 0.031),
        cfg=passive(),
        label="rubber_stand_foot",
    )


def add_drum(builder, name, center, radius, tip, family="drum", *, bass_mount=None):
    x, y, z = center
    body = builder.add_link(xform=pose(x, y, z), label=name)
    modes = Resonator(string=False, size=radius, family=family)
    metal = (0.54, 0.55, 0.56)
    plate = family in ("hat", "ride")
    cfg = compliant(1.8e10)
    cfg.sdf_target_voxel_size = 0.003
    cfg.density = float(modes.contact_mass) / (math.pi * radius**2 * 0.016)
    head = builder.add_shape_cylinder(
        body,
        xform=pose(0, 0, -0.008),
        radius=radius,
        half_height=0.008,
        color=GOLD if plate else IVORY,
        cfg=cfg,
        label=name + "_surface",
    )
    parent, hinges = cymbal_mount(builder, name, center) if plate else (-1, [])
    joint = builder.add_joint_prismatic(
        parent,
        body,
        parent_xform=pose(0, 0, 0) if plate else pose(x, y, z),
        axis=(0, 0, 1),
        stiffness=modes.support_k + modes.coupling_k,
        damping=float(modes.support_d),
        armature=0.0,
        limit_lower=-0.008,
        limit_upper=0.008,
        label=f"{name}_displacement",
    )
    builder.add_articulation([*hinges, joint])
    if plate:
        from lutherie import beam, turned

        builder.shape_flags[head] &= ~int(newton.ShapeFlags.VISIBLE)
        # One continuous sheet of bronze follows the bell and bow down to the lip.
        crown = [
            (0.0055, 0.020),
            (0.11 * radius, 0.0195),
            (0.18 * radius, 0.016),
            (0.24 * radius, 0.010),
            (0.30 * radius, 0.004),
            (0.39 * radius, 0.0017),
            (0.58 * radius, -0.0005),
            (0.80 * radius, -0.0022),
            (radius, -0.0033),
        ]
        thickness = 0.0012 if family == "hat" else 0.0016
        profile = [(r, h - thickness) for r, h in crown] + list(reversed(crown))
        turned(builder, profile, GOLD, name + "_lathed_bronze", body, hollow=True)
        builder.add_shape_cylinder(
            body,
            xform=pose(0, 0, 0.023),
            radius=0.011,
            half_height=0.004,
            cfg=passive(),
            color=(0.035, 0.029, 0.024),
            label="cymbal_felt",
        )
        builder.add_shape_cone(
            body, xform=pose(0, 0, 0.030), radius=0.003, half_height=0.004, color=(0.60, 0.60, 0.61), cfg=passive()
        )
        if family == "hat":
            # The lower seat is slightly tilted. The far lips nearly meet and the
            # audience-facing edges show the vent that prevents an air lock.
            tilt = math.radians(1.25)
            separation = 2 * (0.0033 + thickness) + radius * math.sin(tilt) + 0.0019
            lower_pose = wp.transform(wp.vec3(x, y, z - separation), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), tilt))
            turned(
                builder,
                [(r, -h) for r, h in reversed(profile)],
                GOLD,
                "closed_bottom_hat",
                transform=lower_pose,
                hollow=True,
            )
            # Distributed rim contacts carry the transient strike into the lower stand.
            # The wide upper striking-face proxy is reserved for stick contact.
            stop_cfg = newton.ModelBuilder.ShapeConfig(density=0, ke=2.4e5, kd=28, gap=0)
            for angle in np.arange(12) * math.pi / 6:
                dx, dy = (radius - 0.001) * np.array([math.cos(angle), math.sin(angle)])
                lip = -0.0033 - thickness
                top_stop = builder.add_shape_sphere(
                    body, xform=pose(dx, dy, lip + 0.0006), radius=0.001, cfg=stop_cfg, label="hi_hat_upper_rim_contact"
                )
                lower_z = z - separation - lip - dx * math.tan(tilt)
                seat = builder.add_shape_box(
                    -1,
                    xform=pose(x + dx, y + dy, lower_z - 0.0015),
                    hx=0.003,
                    hy=0.003,
                    hz=0.0015,
                    cfg=stop_cfg,
                    label="hi_hat_lower_rim_contact",
                )
                for shoe in (top_stop, seat):
                    builder.shape_flags[shoe] &= ~int(newton.ShapeFlags.VISIBLE)
                builder.add_shape_collision_filter_pair(head, seat)
            for h, r, length, label in (
                (-separation - 0.028, 0.020, 0.004, "hi_hat_lower_felt"),
                (-separation - 0.034, 0.021, 0.002, "hi_hat_seat_cup"),
                (0.030, 0.008, 0.005, "hi_hat_clutch"),
                (0.052, 0.0025, 0.022, "hi_hat_pullrod"),
            ):
                builder.add_shape_cylinder(
                    -1,
                    xform=pose(x, y, z + h),
                    radius=r,
                    half_height=length,
                    color=(0.04, 0.04, 0.04) if "felt" in label else metal,
                    cfg=passive(),
                    label=label,
                )
            # Hinged tread and linkage of the hi-hat stand, held closed for this score.
            box(builder, -1, (x - 0.065, y, 0.014), (0.073, 0.024, 0.006), metal, label="hat_tread")
            beam(builder, (x - 0.023, y, 0.019), (x, y, 0.052), 0.004, metal)
        beam(builder, (x, y, 0.024), (x, y, z - 0.012), 0.006, metal)
        for angle in np.linspace(0, 2 * np.pi, 3, endpoint=False):
            foot = (x + 0.15 * np.cos(angle), y + 0.15 * np.sin(angle))
            beam(builder, (x, y, 0.17), (*foot, 0.010), 0.006, metal)
            stand_foot(builder, *foot)
        target = (x + 0.052, y + 0.009, z) if family == "hat" else (x - 0.107, y + 0.095, z)
        return Voice(name, target, (x, y, z), head, tip, radius, modes, family)
    shell_depth = {"snare": 0.103, "rack_tom": 0.137, "floor_tom": 0.258}[name]
    from lutherie import turned

    turned(
        builder,
        [
            (radius + 0.006, -shell_depth - 0.005),
            (radius + 0.010, -shell_depth),
            (radius + 0.010, -0.010),
            (radius + 0.006, -0.006),
        ],
        RED,
        "drum_shell",
        transform=pose(x, y, z),
        hollow=True,
    )
    for angle in np.arange(32) * 2 * math.pi / 32:
        stave_radius = radius + 0.007
        stave_center = wp.vec3(
            x + stave_radius * math.cos(angle), y + stave_radius * math.sin(angle), z - shell_depth / 2 - 0.006
        )
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(angle))
        builder.add_shape_box(
            -1,
            xform=wp.transform(stave_center, rotation),
            hx=0.003,
            hy=stave_radius * math.tan(math.pi / 32),
            hz=shell_depth / 2,
            color=RED if family == "snare" else GREEN,
            cfg=fixture(),
        )
        builder.shape_flags[-1] &= ~int(newton.ShapeFlags.VISIBLE)
    # The top hoop stands just proud of the membrane. A metal disk would cover the head.
    for dz in (-0.005, -shell_depth):
        turned(
            builder,
            [(radius - 0.0006, -0.002), (radius + 0.011, -0.004), (radius + 0.010, 0.004), (radius + 0.0015, 0.0055)],
            metal,
            "chrome_hoop",
            transform=pose(x, y, z + dz),
            hollow=True,
        )
    builder.add_shape_cylinder(
        -1,
        xform=pose(x, y, z - shell_depth),
        radius=radius,
        half_height=0.0003,
        cfg=passive(),
        color=IVORY,
        label="drum_bottom_head",
    )
    from lutherie import beam

    for angle in np.arange(8) * math.pi / 4:
        lug_x = x + (radius + 0.010) * math.cos(angle)
        lug_y = y + (radius + 0.010) * math.sin(angle)
        builder.add_shape_ellipsoid(
            -1,
            xform=pose(lug_x, lug_y, z - shell_depth / 2),
            rx=0.007,
            ry=0.007,
            rz=min(0.021, shell_depth / 5),
            color=metal,
            cfg=passive(),
            label="tension_lug",
        )
        beam(builder, (lug_x, lug_y, z - shell_depth + 0.002), (lug_x, lug_y, z - 0.002), 0.0021, metal)
        for dz in (-0.001, -shell_depth):
            box(builder, -1, (lug_x, lug_y, z + dz), (0.0032, 0.0032, 0.0026), metal, label="chrome_lug_head")
    if name == "rack_tom":
        # The upright is socketed into the top of the bass shell.
        mount_x, mount_y = bass_mount
        box(builder, -1, (mount_x, mount_y, 0.53), (0.023, 0.023, 0.010), metal, label="tom_socket")
        beam(builder, (mount_x, mount_y, 0.53), (mount_x, mount_y, z - 0.068), 0.012, metal)
        beam(builder, (mount_x, mount_y, z - 0.068), (x + radius * 0.80, y - radius * 0.62, z - 0.068), 0.010, metal)
    else:
        for angle in np.arange(3) * 2 * np.pi / 3:
            dx, dy = np.cos(angle), np.sin(angle)
            if name == "floor_tom":
                bracket = (x + (radius + 0.011) * dx, y + (radius + 0.011) * dy, z - 0.17)
                foot = (x + (radius + 0.045) * dx, y + (radius + 0.045) * dy)
                box(builder, -1, bracket, (0.010, 0.010, 0.017), metal, label="floor_tom_bracket")
                beam(builder, bracket, (*foot, z - 0.28), 0.006, metal)
                beam(builder, (*foot, z - 0.28), (*foot, 0.010), 0.006, metal)
            else:
                foot = (x + 0.13 * dx, y + 0.13 * dy)
                beam(
                    builder,
                    (x, y, z - shell_depth - 0.075),
                    (x + 0.96 * radius * dx, y + 0.96 * radius * dy, z - shell_depth),
                    0.007,
                    metal,
                )
                beam(builder, (x, y, 0.17), (*foot, 0.010), 0.006, metal)
            stand_foot(builder, *foot)
        if name == "snare":
            beam(builder, (x, y, 0.048), (x, y, z - shell_depth - 0.072), 0.009, metal)
    dx, dy = {"snare": (-0.020, -0.112), "rack_tom": (0, 0), "floor_tom": (-0.090, 0.110)}[name]
    return Voice(name, (x + dx, y + dy, z), (x, y, z), head, tip, radius, modes, family)


def dress_stage(builder, drum_y, *, piano_only=False):
    # The brass-edged riser supports the performers. Leave the floor below it.
    center_y = (PIANO_Y + drum_y) / 2
    radius = max(4.75, (PIANO_Y - drum_y) / 2 + 3.5)
    for height, depth, shade in ((-0.115, 0.075, GREEN), (-0.044, 0.006, GOLD), (-0.020, 0.020, (0.12, 0.18, 0.21))):
        builder.add_shape_cylinder(
            -1,
            xform=pose(0, center_y, height),
            radius=radius,
            half_height=depth,
            color=shade,
            cfg=fixture() if height == -0.020 else passive(),
            label="stage_deck" if height == -0.020 else "stage_riser",
        )
    deck = builder.shape_count - 1
    builder.add_ground_plane(height=-0.195)
    # Slatted acoustic shell and a string of warm bulbs. The microphone model includes this rear wall.
    rear = -1.34
    box(builder, -1, (rear, center_y, 1.07), (0.04, radius + 0.1, 1.27), (0.035, 0.085, 0.12), fixture())
    for y in np.linspace(center_y - radius, center_y + radius, 25):
        box(builder, -1, (rear + 0.047, y, 1.07), (0.01, 0.009, 1.26), (0.105, 0.17, 0.17))
    for z in (0.14, 2.29):
        box(builder, -1, (rear + 0.045, center_y, z), (0.015, radius + 0.11, 0.013), GOLD)
    for y in np.linspace(center_y - radius, center_y + radius, 23):
        z = 1.91 + 0.26 * ((y - center_y) / radius) ** 2
        builder.add_shape_sphere(
            -1, xform=pose(rear + 0.078, y, z), radius=0.022, color=(1.0, 0.87, 0.45), cfg=passive()
        )
    # Contact surfaces and furniture for the three seated musicians.
    from lutherie import quartet_stations
    from posture import FOOT_X, PIANO_FOOT_Z, SEAT_Z

    leather = (0.078, 0.050, 0.036)
    for role, y in (("piano", PIANO_Y), ("drums", drum_y), ("cello", quartet_stations(PIANO_Y, drum_y)[3])):
        if piano_only and role != "piano":
            continue
        seat = 0.639 + SEAT_Z[role]
        if role == "drums":
            builder.add_shape_cylinder(
                -1,
                xform=pose(-0.074, y, seat - 0.024),
                radius=0.138,
                half_height=0.024,
                cfg=fixture(),
                color=leather,
                label="throne_cushion",
            )
            builder.add_shape_cylinder(
                -1,
                xform=pose(-0.032, y, seat * 0.50),
                radius=0.018,
                half_height=seat * 0.46,
                cfg=passive(),
                color=(0.52, 0.54, 0.55),
                label="throne_stem",
            )
            from lutherie import beam

            for angle in np.arange(3) * 2 * np.pi / 3:
                beam(
                    builder,
                    (-0.032, y, 0.21),
                    (-0.032 + 0.17 * np.cos(angle), y + 0.17 * np.sin(angle), 0.015),
                    0.012,
                    (0.52, 0.54, 0.55),
                )
        else:
            width = 0.33 if role == "piano" else 0.194
            box(builder, -1, (-0.068, y, seat - 0.025), (0.118, width, 0.025), leather, fixture(), role + "_cushion")
            for x in (-0.157, 0.062):
                for dy in (-width + 0.032, width - 0.032):
                    box(
                        builder,
                        -1,
                        (x, y + dy, (seat - 0.047) / 2),
                        (0.016, 0.016, (seat - 0.047) / 2),
                        WOOD,
                        fixture(),
                        role + "_chair_leg",
                    )
            if role == "cello":
                box(builder, -1, (-0.187, y, seat + 0.15), (0.014, width, 0.105), WOOD, fixture(), "chair_back")
    box(
        builder,
        -1,
        (FOOT_X + 0.057, PIANO_Y, PIANO_FOOT_Z / 2),
        (0.17, 0.23, PIANO_FOOT_Z / 2),
        (0.115, 0.077, 0.047),
        fixture(),
        "pedal_riser",
    )
    # The G1 pivots its working feet at the ankles. Support its heels when the
    # toes are up and leave room for the heels to lift as the pedals go down.
    heel_rail = box(
        builder,
        -1,
        (0.176, PIANO_Y, PIANO_FOOT_Z + 0.0115),
        (0.038, 0.164, 0.0115),
        WOOD,
        compliant(6e7),
        "piano_heel_rail",
    )
    return heel_rail, deck
