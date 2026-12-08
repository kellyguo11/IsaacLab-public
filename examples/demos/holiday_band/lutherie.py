# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resonant string instruments, their supports and the grand's curved case."""

import math

import newton
import numpy as np
import warp as wp
from instruments import (
    GOLD,
    GREEN,
    KICK_KH,
    KICK_RADIUS,
    PIANO_Y,
    RED,
    WOOD,
    Voice,
    box,
    compliant,
    fixture,
    passive,
    pose,
)
from resonance import Resonator

# Offsets from the two front musicians. All stations use the same audience coordinate frame.
QUARTET = ("violin_1", "violin_2", "viola", "cello")
OPEN_MIDI = ((55, 62, 69, 76), (55, 62, 69, 76), (48, 55, 62, 69), (36, 43, 50, 57))
SCALES = (0.328, 0.328, 0.370, 0.690)


def quartet_stations(piano_y, drum_y):
    return (piano_y + 1.06, piano_y + 1.93, drum_y - 0.84, drum_y - 1.73)


def boards(builder, rings, color, label, solid=False):
    """Join transverse rings into a watertight visual mesh, including both ends."""
    vertices = np.asarray(rings, dtype=np.float32).reshape(-1, 3)
    faces = []
    for i in range(len(rings) - 1):
        for j in range(4):
            a, b = 4 * i + j, 4 * i + (j + 1) % 4
            faces.extend((a, b, b + 4, a, b + 4, a + 4))
    last = len(vertices) - 4
    faces.extend((0, 2, 1, 0, 3, 2, last, last + 1, last + 2, last, last + 2, last + 3))
    mesh = newton.Mesh(vertices, np.asarray(faces, dtype=np.int32), compute_inertia=False)
    builder.add_shape_mesh(-1, mesh=mesh, color=color, cfg=fixture() if solid else passive(), label=label)


def ring(x, y0, y1, z0, z1, thick):
    return [(x, y0, z0), (x, y1, z1), (x, y1, z1 + thick), (x, y0, z0 + thick)]


def grand_case(builder, mid):
    lacquer = (0.035, 0.048, 0.061)
    widths = [
        (0.27, 0.63),
        (0.50, 0.63),
        (0.86, 0.61),
        (1.03, 0.52),
        (1.20, 0.34),
        (1.40, 0.22),
        (1.68, 0.14),
        (1.90, 0.10),
        (2.09, 0.04),
        (2.20, -0.10),
        (2.25, -0.30),
        (2.23, -0.46),
        (2.14, -0.58),
    ]
    # Long straight bass rim, concave treble rim and radiused tail.
    rows = [(x, mid + 0.65, mid - w) for x, w in widths]
    boards(builder, [ring(x, a, b, 0.74, 0.74, 0.094) for x, a, b in rows], lacquer, "bent_rim", solid=True)
    boards(builder, [ring(x, a - 0.012, b + 0.012, 0.835, 0.835, 0.008) for x, a, b in rows], WOOD, "soundboard")
    for i, (x, a, b) in enumerate(rows[1:]):
        px, pa, pb = rows[i]
        for before, after in ((pa, a), (pb, b)):
            beam(builder, (px, before, 0.858), (x, after, 0.858), 0.016, lacquer)
    lid = []
    for x, a, b in rows[1:]:
        lid.append(ring(x, a, a + (b - a) * 0.63, 0.97, 0.97 + (a - b) * 0.76, 0.024))
    boards(builder, lid, lacquer, "raised_grand_lid")
    beam(builder, (1.05, mid - 0.32, 0.853), (1.05, mid + 0.04, 1.72), 0.013, WOOD)
    for x, y in ((0.42, mid - 0.55), (0.42, mid + 0.55), (2.05, mid + 0.37)):
        builder.add_shape_cone(-1, xform=pose(x, y, 0.42), radius=0.048, half_height=0.34, color=lacquer, cfg=passive())
        builder.add_shape_sphere(-1, xform=pose(x, y, 0.077), radius=0.043, color=GOLD, cfg=passive())
    # A split pedal extension brings the middle and right pedals under the mounted G1's feet.
    box(builder, -1, (0.19, PIANO_Y, 0.035), (0.019, 0.23, 0.014), lacquer)
    beam(builder, (0.19, PIANO_Y, 0.04), (0.48, mid, 0.74), 0.017, lacquer)
    box(builder, -1, (0.125, PIANO_Y + 0.193, 0.036), (0.060, 0.015, 0.007), GOLD)
    pedals = []
    for name, dy in (("sostenuto", 0.119), ("sustain", -0.119)):
        pivot = (0.193, PIANO_Y + dy, 0.033)
        body = builder.add_link(xform=pose(*pivot), label=name + "_lever")
        core = newton.ModelBuilder.ShapeConfig(density=620, ke=1e5, kd=70, gap=0)
        box(builder, body, (-0.052, 0, -0.002), (0.053, 0.042, 0.005), GOLD, core)
        cfg = compliant(1.5e10)
        shape = box(builder, body, (-0.052, 0, 0), (0.053, 0.042, 0.005), GOLD, cfg, name + "_tread")
        joint = builder.add_joint_revolute(
            -1,
            body,
            parent_xform=pose(*pivot),
            axis=(0, -1, 0),
            stiffness=4.2,
            damping=0.12,
            limit_lower=0.0,
            limit_upper=0.16,
            limit_ke=6000,
            limit_kd=12,
            armature=0.0008,
            label=name + "_hinge",
        )
        builder.add_articulation([joint])
        pedals.append(shape)
    return pedals


def beam(builder, a, b, radius, color):
    v = np.asarray(b) - a
    rot = wp.quat_between_vectors(wp.vec3(0, 0, 1), wp.vec3(*(v / np.linalg.norm(v))))
    builder.add_shape_cylinder(
        -1,
        xform=wp.transform(wp.vec3(*((np.asarray(a) + b) / 2)), rot),
        radius=radius,
        half_height=np.linalg.norm(v) / 2,
        color=color,
        cfg=passive(),
    )


def add_strings(builder, idx, station, pick):
    name, scale = QUARTET[idx], SCALES[idx]
    gap = (0.015, 0.015, 0.016, 0.022)[idx]
    x, mid, z = 0.385, station - 0.255, 0.922
    slope = (0.12, 0.12, 0.18, 0.89)[idx]
    orientation = -1 if idx == 3 else 1
    axis = np.array([orientation * math.cos(slope), 0, -math.sin(slope)])
    normal = np.array([orientation * math.sin(slope), 0, math.cos(slope)])
    origin = np.array([x, mid, z])

    def point(s, y, h):
        return origin + axis * s + [0, y, 0] + normal * h

    scale_body = scale / 0.328
    ribs = []
    outline = np.array(
        (
            (-0.18, 0.025),
            (-0.16, 0.071),
            (-0.12, 0.080),
            (-0.08, 0.073),
            (-0.045, 0.047),
            (-0.018, 0.045),
            (0.012, 0.070),
            (0.055, 0.095),
            (0.098, 0.104),
            (0.145, 0.090),
            (0.169, 0.042),
        )
    )
    from scipy.interpolate import PchipInterpolator

    widths = PchipInterpolator(outline[:, 0], outline[:, 1])
    for s in np.linspace(outline[0, 0], outline[-1, 0], 32):
        width = float(widths(s))
        s, width = s * scale_body, width * scale_body
        ribs.append(
            [
                point(s, -width, -0.025),
                point(s, width, -0.025),
                point(s, width, -0.025 - 0.042 * scale_body),
                point(s, -width, -0.025 - 0.042 * scale_body),
            ]
        )
    boards(builder, ribs, (0.52, 0.16 + 0.025 * idx, 0.048), name + "_maple", solid=True)
    # Purfling follows the outline of the maple ribs on both plates.
    for previous, current in zip(ribs[:-1], ribs[1:], strict=True):
        for corner in (0, 1, 2, 3):
            beam(builder, previous[corner], current[corner], 0.0016 * scale_body, (0.20, 0.079, 0.039))
    bridge = 0.22 * scale
    beam(
        builder,
        point(-0.12 * scale_body, 0, -0.032),
        point(bridge - scale - 0.067, 0, -0.007),
        0.016 * scale_body,
        WOOD,
    )
    beam(
        builder,
        point(bridge - scale - 0.077, 0, -0.007),
        point(-0.065, 0, -0.012),
        0.010 * scale_body,
        (0.075, 0.046, 0.038),
    )
    for dy in (-1.45 * gap, 1.45 * gap):
        beam(builder, point(bridge, dy, -0.024), point(bridge, dy, -0.003), 0.004 * scale_body, (0.83, 0.57, 0.28))
    beam(builder, point(bridge, -2 * gap, -0.003), point(bridge, 2 * gap, -0.003), 0.003, (0.78, 0.52, 0.25))
    tail = []
    for length, width in ((0.045, 0.015), (0.100, 0.020), (0.138, 0.008)):
        s = length * scale_body
        tail.append(
            [point(s, -width, -0.020), point(s, width, -0.020), point(s, width, -0.014), point(s, -width, -0.014)]
        )
    boards(builder, tail, (0.09, 0.05, 0.035), name + "_tailpiece")
    scroll = point(bridge - scale - 0.059, 0, -0.008)
    builder.add_shape_sphere(-1, xform=pose(*scroll), radius=0.013 * scale_body, color=WOOD, cfg=passive())
    for peg in range(4):
        side = (-1) ** peg
        a = point(bridge - scale - 0.012 - peg * 0.009, 0, -0.008)
        b = a + [0, side * 0.028 * scale_body, 0]
        beam(builder, a, b, 0.0028, (0.12, 0.07, 0.04))
        builder.add_shape_ellipsoid(
            -1, xform=pose(*b), rx=0.006 * scale_body, ry=0.005, rz=0.008 * scale_body, color=WOOD, cfg=passive()
        )
    for side in (-1, 1):
        for dist in (-0.002, 0.010, 0.022):
            beam(
                builder,
                point(dist, side * (0.045 + 1.4 * dist) * scale_body, -0.024),
                point(dist + 0.015, side * (0.055 + 0.65 * dist) * scale_body, -0.024),
                0.0028,
                (0.080, 0.032, 0.018),
            )
    box(builder, -1, (x + 0.06, mid, 0.39), (0.018, 0.025, 0.39), GREEN, fixture())
    voices = []
    for j, midi in enumerate(OPEN_MIDI[idx]):
        dy = (1.5 - j) * gap
        at = point(0, dy, 0)
        frequency = 440 * 2 ** ((midi - 69) / 12)
        tension = (51, 51, 60, 115)[idx]
        modes = Resonator(True, scale, density=tension / (2 * scale * frequency) ** 2, tension=tension, strike=0.22)
        body = builder.add_link(xform=pose(*at), label=f"{name}_{midi}")
        half = np.array([0.016, 0.0016, 0.0016])
        cfg = compliant(1.8e10)
        cfg.ke, cfg.kd = 3e4, 12.0
        cfg.sdf_target_voxel_size = 0.00045
        cfg.density = float(modes.port_mass / (8 * np.prod(half)))
        shape = box(builder, body, (0, 0, 0), half.tolist(), (0.88, 0.79, 0.62), cfg)
        joint = builder.add_joint_prismatic(
            -1, body, parent_xform=pose(*at), axis=(0, 0, 1), armature=0.0, label=f"{name}_{midi}_motion"
        )
        builder.add_articulation([joint])
        beam(builder, point(bridge - scale, dy, 0), point(bridge, dy, 0), 0.00085, (0.81, 0.74, 0.62))
        beam(builder, point(bridge, dy, 0), point(bridge + 0.065 * scale_body, dy / 2, -0.014), 0.00085, GOLD)
        beam(
            builder,
            point(bridge - scale, dy, 0),
            point(bridge - scale - 0.035 - j * 0.007, (1 if j % 2 else -1) * 0.037, -0.012),
            0.002,
            WOOD,
        )
        voices.append(Voice(f"{name}_{midi}", tuple(at), tuple(point(0.06, 0, -0.03)), shape, pick, scale, modes, name))
    return voices


def add_kick(builder, station):
    """A footboard, axle and beater share a physical hinge in a direct-drive pedal."""
    x, y, z = 0.025, station - 0.119, 0.032
    origin = (x, y, z)
    cfg = newton.ModelBuilder.ShapeConfig(density=670, ke=6e4, kd=70, gap=0.0)
    axle = builder.add_link(xform=pose(*origin), label="kick_pedal")
    # A full-width rigid footboard carries the original G1 sole contact points.
    box(builder, axle, (0.071, 0, 0), (0.068, 0.036, 0.005), GOLD, cfg)
    cover = compliant(1.5e10)
    cover.density = 30
    tread = box(builder, axle, (0.071, 0, 0.0008), (0.068, 0.017, 0.005), RED, cover)
    # The bumper sets maximum beater overtravel to about 6 mm past the head.
    box(builder, -1, (x + 0.116, y, 0.0049), (0.011, 0.030, 0.0049), GREEN, fixture())
    lateral = -0.078
    box(builder, axle, (0, lateral / 2, 0), (0.008, -lateral / 2, 0.009), GOLD, cfg)
    box(builder, axle, (0, lateral, 0.037), (0.006, 0.006, 0.037), GOLD, cfg)
    box(builder, axle, (0.32, lateral, 0.177), (0.004, 0.004, 0.102), WOOD, cfg)
    box(builder, axle, (0.16, lateral, 0.075), (0.16, 0.006, 0.006), GOLD, cfg)
    tip = builder.add_shape_sphere(
        axle, xform=pose(0.32, lateral, 0.28), radius=KICK_RADIUS, cfg=compliant(KICK_KH), color=(0.88, 0.82, 0.67)
    )
    joint = builder.add_joint_revolute(
        -1,
        axle,
        parent_xform=pose(*origin),
        axis=(0, 1, 0),
        limit_lower=-0.06,
        limit_upper=0.147,
        limit_ke=14000.0,
        limit_kd=35.0,
        stiffness=8.5,
        damping=0.20,
        armature=0.001,
    )
    builder.add_articulation([joint])
    y += lateral
    cx, cz, r = x + 0.373, z + 0.28, 0.218
    modes = Resonator(False, r, family="kick")
    head = builder.add_link(xform=pose(cx, y, cz), label="kick_head")
    rot = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), -math.pi / 2)
    skin_cfg = compliant(1.8e10)
    skin_cfg.sdf_target_voxel_size = 0.003
    skin_cfg.density = float(modes.contact_mass / (math.pi * r * r * 0.016))
    skin = builder.add_shape_cylinder(
        head,
        xform=wp.transform(wp.vec3(0.008, 0, 0), rot),
        radius=r,
        half_height=0.008,
        color=(0.19, 0.18, 0.16),
        cfg=skin_cfg,
    )
    joint = builder.add_joint_prismatic(
        -1,
        head,
        parent_xform=pose(cx, y, cz),
        axis=(1, 0, 0),
        stiffness=modes.support_k + modes.coupling_k,
        damping=float(modes.support_d),
        limit_lower=-0.008,
        limit_upper=0.008,
    )
    builder.add_articulation([joint])
    for a in np.linspace(0, 2 * math.pi, 48, endpoint=False):
        dy, dz = (r + 0.005) * math.sin(a), (r + 0.005) * math.cos(a)
        beam(builder, (cx + 0.003, y + dy, cz + dz), (cx + 0.33, y + dy, cz + dz), 0.015, WOOD)
    builder.add_shape_cylinder(
        -1,
        xform=wp.transform(wp.vec3(cx + 0.33, y, cz), rot),
        radius=r,
        half_height=0.003,
        cfg=fixture(),
        color=(0.085, 0.11, 0.12),
    )
    return Voice("kick", (cx, y, cz), (cx + 0.16, y, cz), skin, tip, r, modes, "kick", 0), tread
