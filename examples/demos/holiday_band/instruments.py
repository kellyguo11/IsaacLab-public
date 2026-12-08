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
from resonance import STRIKE_FRACTION, WIRE_DENSITY, WIRE_TENSION, Resonator

PIANO_Y = 0.55
KEY_Z = 0.88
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


def add_piano(builder):
    """Pressing a lever launches a guided hammer against its own string termination."""
    voices, keys = [], []
    felt = newton.ModelBuilder.ShapeConfig(density=520, ke=6e4, kd=50, gap=0.0)
    white_index = -1
    for i, midi in enumerate(range(21, 109)):
        black = midi % 12 in (1, 3, 6, 8, 10)
        white_index += int(not black)
        y = PIANO_Y - 0.27 + (25 - white_index - 0.5 * black) * KEY_PITCH
        hz = 440 * 2 ** ((midi - 69) / 12)
        length = min(1.67, np.sqrt(WIRE_TENSION / WIRE_DENSITY) / (2 * hz))
        density = WIRE_TENSION / (2 * hz * length) ** 2
        pivot = (KEY_X + 0.084, y, KEY_Z - 0.008)
        key = builder.add_link(xform=pose(*pivot), label=f"key_{midi}")
        # Narrow shanks pass between neighboring black actions behind the white key fronts.
        box(builder, key, (0.027 if black else 0.009, 0, 0), (0.077 if black else 0.095, 0.0048, 0.008), WOOD, felt)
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
        joint = builder.add_joint_revolute(
            -1,
            key,
            parent_xform=pose(*pivot),
            axis=(0, -1, 0),
            limit_lower=-0.003,
            limit_upper=0.110,
            stiffness=0.28,
            damping=0.003,
            armature=0.00007,
            label=f"key_hinge_{i}",
        )
        key_joint = joint
        x = pivot[0] + 0.088
        # The jack pivots against a stationary regulating button near the end of travel.
        # Its crown rolls clear of the hammer knuckle, allowing the hammer to rebound.
        jack_local = (0.084, 0, 0.006)
        jack_origin = (pivot[0] + jack_local[0], y, pivot[2] + jack_local[2])
        jack = builder.add_link(xform=pose(*jack_origin), label=f"jack_{midi}")
        box(builder, jack, (0.002, 0, 0.008), (0.002, 0.0024, 0.008), WOOD, felt)
        builder.add_shape_sphere(jack, xform=pose(0.004, 0, 0.0165), radius=0.0023, color=IVORY, cfg=felt)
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
        hammer_origin = (x, y, KEY_Z + 0.028)
        flange = (x + 0.079, y, hammer_origin[2])
        hammer = builder.add_link(xform=pose(*flange), label=f"hammer_{midi}")
        box(builder, hammer, (-0.043, 0, 0.001), (0.036, 0.0021, 0.0024), WOOD, felt)
        box(builder, hammer, (-0.079, 0, -0.005), (0.006, 0.0042, 0.005), WOOD, felt)
        tip = builder.add_shape_capsule(
            hammer, xform=pose(-0.079, 0, 0.011), radius=0.0039, half_height=0.0040, cfg=felt, color=(0.79, 0.65, 0.56)
        )
        joint = builder.add_joint_revolute(
            -1,
            hammer,
            parent_xform=pose(*flange),
            axis=(0, 1, 0),
            limit_lower=0.0,
            limit_upper=0.28,
            damping=0.00010,
            armature=0.000018,
            collision_filter_parent=False,
            label=f"hammer_flange_{midi}",
        )
        builder.add_articulation([joint])
        string_z = hammer_origin[2] + 0.019 + 0.0020
        # A local contact patch represents the string's transverse driving point.
        strike = (x, y, string_z + 0.001)
        string = builder.add_link(xform=pose(*strike), label=f"string_{i}")
        modes = Resonator(string=True, size=length, density=density)
        mass = float(modes.port_mass)
        receiver = box(
            builder,
            string,
            (0, 0, 0),
            (0.012, 0.004, 0.001),
            GOLD,
            newton.ModelBuilder.ShapeConfig(density=mass / (8 * 0.012 * 0.004 * 0.001), ke=6e4, kd=30, gap=0),
        )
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
        start = x - STRIKE_FRACTION * length
        course = 1 if midi < 32 else 2 if midi < 49 else 3
        for strand in range(course):
            box(
                builder,
                -1,
                (start + length / 2, y + (strand - (course - 1) / 2) * 0.0022, string_z + 0.001),
                (length / 2, 0.00075, 0.00075),
                GOLD,
            )
        for anchor_x in (start, start + length):
            box(builder, -1, (anchor_x, y, (string_z + 0.853) / 2), (0.003, 0.005, (string_z - 0.853) / 2), WOOD)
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


def add_drum(builder, name, center, radius, tip, family="drum"):
    x, y, z = center
    body = builder.add_link(xform=pose(x, y, z), label=name)
    modes = Resonator(string=False, size=radius, family=family)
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
    joint = builder.add_joint_prismatic(
        -1,
        body,
        parent_xform=pose(x, y, z),
        axis=(0, 0, 1),
        stiffness=modes.support_k + modes.coupling_k,
        damping=float(modes.support_d),
        armature=0.0,
        limit_lower=-0.008,
        limit_upper=0.008,
        label=f"{name}_displacement",
    )
    builder.add_articulation([joint])
    if plate:
        builder.add_shape_cone(
            body, xform=pose(0, 0, 0.014), radius=0.043, half_height=0.014, color=GOLD, cfg=passive()
        )
        if family == "hat":
            builder.add_shape_cylinder(
                -1,
                xform=pose(x, y, z - 0.027),
                radius=radius,
                half_height=0.003,
                color=(0.65, 0.42, 0.10),
                cfg=passive(),
            )
        box(builder, -1, (x, y, z / 2), (0.009, 0.009, z / 2 - 0.012), GOLD)
        target = (x + 0.052, y + 0.009, z) if family == "hat" else (x - 0.066, y + 0.030, z)
        return Voice(name, target, (x, y, z), head, tip, radius, modes, family)
    for angle in np.arange(32) * 2 * math.pi / 32:
        stave_radius = radius + 0.007
        center = wp.vec3(x + stave_radius * math.cos(angle), y + stave_radius * math.sin(angle), z - 0.082)
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(angle))
        builder.add_shape_box(
            -1,
            xform=wp.transform(center, rotation),
            hx=0.003,
            hy=stave_radius * math.tan(math.pi / 32),
            hz=0.078,
            color=RED if family == "snare" else GREEN,
            cfg=fixture(),
        )
    for dz in (-0.014, -0.15):
        builder.add_shape_cylinder(
            -1, xform=pose(x, y, z + dz), radius=radius + 0.005, half_height=0.004, color=GOLD, cfg=passive()
        )
    for angle in np.arange(8) * math.pi / 4:
        box(
            builder,
            -1,
            (x + radius * math.cos(angle), y + radius * math.sin(angle), z - 0.08),
            (0.003, 0.003, 0.066),
            GOLD,
        )
    box(builder, -1, (x, y, 0.36), (0.013, 0.013, 0.36), GOLD, fixture())
    box(builder, -1, (x, y, 0.013), (0.103, 0.08, 0.013), GREEN)
    return Voice(name, (x, y, z), (x, y, z), head, tip, radius, modes, family)


def dress_stage(builder, drum_y):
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
        )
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
    for y in (PIANO_Y, drum_y):
        # Visible pelvis bracket for the physical rehearsal fixture.
        box(builder, -1, (-0.115, y, 0.39), (0.022, 0.027, 0.39), GREEN)
        box(builder, -1, (-0.073, y, 0.77), (0.065, 0.043, 0.017), GOLD)
    for x, y, h in ((-0.67, drum_y - 0.46, 1.50), (-0.91, center_y + 0.04, 1.75), (-0.71, PIANO_Y + 0.45, 1.43)):
        box(builder, -1, (x, y, 0.15), (0.04, 0.04, 0.15), WOOD)
        for j in range(3):
            radius = h * (0.18 - 0.035 * j)
            mid = h * (0.34 + 0.20 * j)
            builder.add_shape_cone(
                -1,
                xform=pose(x, y, mid),
                radius=radius,
                half_height=h * 0.22,
                cfg=passive(),
                color=(0.035, 0.22 + 0.04 * j, 0.135),
            )
            for k in range(7):
                a = k * 2 * math.pi / 7 + j
                p = (x + 0.77 * radius * math.cos(a), y + 0.77 * radius * math.sin(a), mid - 0.12 * h)
                builder.add_shape_sphere(-1, xform=pose(*p), radius=0.025, color=GOLD if k % 2 else RED, cfg=passive())
        builder.add_shape_sphere(-1, xform=pose(x, y, 0.96 * h), radius=0.034, color=GOLD, cfg=passive())
