# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Five independently hinged key actions with free hammers, and two mounted concert toms."""

import math
from dataclasses import dataclass

import newton
import numpy as np
import warp as wp
from resonance import STRIKE_FRACTION, WIRE_DENSITY, WIRE_TENSION, Resonator

PIANO_Y = 0.55
KEY_Z = 0.88
KEY_X = 0.405
KEY_PITCH = 0.029
PAD_OFFSET = (0.046, 0.0, -0.026)
PAD_HALF = (0.006, 0.006, 0.004)
MALLET_OFFSET = (0.245, 0.0, -0.055)
MALLET_RADIUS = 0.015
# Common tension and wire gauge, individual speaking lengths. SI units throughout.
LENGTHS = np.sqrt(WIRE_TENSION / WIRE_DENSITY) / (2 * 440 * 2 ** ((np.array([60, 62, 64, 65, 67]) - 69) / 12))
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


def add_piano(builder):
    """Pressing a lever launches a guided hammer against its own string termination."""
    voices, keys = [], []
    felt = newton.ModelBuilder.ShapeConfig(density=520, ke=6e4, kd=50, gap=0.0)
    for i, length in enumerate(LENGTHS.tolist()):
        y = PIANO_Y - 0.27 + (2 - i) * KEY_PITCH
        pivot = (KEY_X + 0.084, y, KEY_Z - 0.008)
        key = builder.add_link(xform=pose(*pivot), label=f"key_{i}")
        keys.append(box(builder, key, (-0.008, 0, 0), (0.112, 0.0136, 0.008), IVORY, compliant(1.8e10)))
        joint = builder.add_joint_revolute(
            -1,
            key,
            parent_xform=pose(*pivot),
            axis=(0, -1, 0),
            limit_lower=-0.003,
            limit_upper=0.13,
            stiffness=0.28,
            damping=0.003,
            armature=0.00007,
            label=f"key_hinge_{i}",
        )
        builder.add_articulation([joint])
        x = pivot[0] + 0.088
        # Free hammer sits on its travel stop with a small clearance above the key tail.
        hammer_origin = (x, y, KEY_Z + 0.012)
        hammer = builder.add_link(xform=pose(*hammer_origin), label=f"hammer_{i}")
        box(builder, hammer, (0, 0, -0.005), (0.007, 0.008, 0.005), WOOD, felt)
        tip = builder.add_shape_sphere(hammer, xform=pose(0, 0, 0.011), radius=0.008, cfg=felt, color=RED)
        joint = builder.add_joint_prismatic(
            -1,
            hammer,
            parent_xform=pose(*hammer_origin),
            axis=(0, 0, 1),
            limit_lower=0.0,
            limit_upper=0.022,
            damping=0.012,
            armature=0.003,
            collision_filter_parent=False,
            label=f"hammer_guide_{i}",
        )
        builder.add_articulation([joint])
        string_z = hammer_origin[2] + 0.019 + 0.0030
        # A local contact patch represents the string's transverse driving point.
        strike = (x, y, string_z + 0.001)
        string = builder.add_link(xform=pose(*strike), label=f"string_{i}")
        modes = Resonator(string=True, size=length)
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
        box(builder, -1, (start + length / 2, y, string_z + 0.001), (length / 2, 0.00075, 0.00075), GOLD)
        for anchor_x in (start, start + length):
            box(builder, -1, (anchor_x, y, (string_z + 0.853) / 2), (0.003, 0.005, (string_z - 0.853) / 2), WOOD)
            builder.add_shape_sphere(-1, xform=pose(anchor_x, y, string_z), radius=0.002, cfg=passive(), color=GOLD)
        voices.append(
            Voice(
                "CDEFG"[i] + "4", (KEY_X, y, KEY_Z), (start + length * 0.65, y, string_z), receiver, tip, length, modes
            )
        )
    mid = PIANO_Y - 0.27
    box(builder, -1, (0.81, mid, 0.836), (0.46, 0.103, 0.017), WOOD, fixture())
    for side in (-1, 1):
        box(builder, -1, (0.80, mid + side * 0.094, 0.873), (0.45, 0.009, 0.039), GREEN, fixture())
        box(builder, -1, (0.80, mid + side * 0.094, 0.915), (0.45, 0.009, 0.003), GOLD)
        for x in (0.43, 1.18):
            box(builder, -1, (x, mid + side * 0.078, 0.411), (0.019, 0.017, 0.411), WOOD, fixture())
    return voices, keys


def add_drum(builder, y, side, radius, tip):
    x, y, z = 0.42, y + side * 0.205, 0.873
    body = builder.add_link(xform=pose(x, y, z), label=f"tom_{side}")
    modes = Resonator(string=False, size=radius)
    head = builder.add_shape_cylinder(
        body,
        radius=radius,
        half_height=0.002,
        color=IVORY,
        cfg=newton.ModelBuilder.ShapeConfig(
            density=float(modes.port_mass) / (math.pi * radius**2 * 0.004), ke=7e4, kd=55, gap=0.0
        ),
    )
    joint = builder.add_joint_prismatic(
        -1,
        body,
        parent_xform=pose(x, y, z),
        axis=(0, 0, 1),
        stiffness=0.0,
        damping=0.0,
        armature=0.0,
        label=f"drumhead_{side}",
    )
    builder.add_articulation([joint])
    # A hollow shell leaves the vibrating head free to travel below the bearing edge.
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
            color=RED if side > 0 else GREEN,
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
    return Voice("low_tom" if side > 0 else "high_tom", (x, y, z + 0.002), (x, y, z), head, tip, radius, modes)


def dress_stage(builder, drum_y):
    # The brass-edged riser supports the performers. Leave the floor below it.
    center_y = (PIANO_Y + drum_y) / 2
    radius = max(1.63, (PIANO_Y - drum_y) / 2 + 0.88)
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
