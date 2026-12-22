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
from posture import FOOT_X, OPEN_MIDI, PIANO_FOOT_Z, QUARTET, SCALES, SEAT_Z, string_frame, string_modes, string_offsets
from resonance import Resonator


def quartet_stations(piano_y, drum_y):
    return (piano_y + 1.06, piano_y + 1.93, drum_y - 0.84, drum_y - 1.73)


def boards(builder, rings, color, label, solid=False, body=-1):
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
    builder.add_shape_mesh(body, mesh=mesh, color=color, cfg=fixture() if solid else passive(), label=label)


def ring(x, y0, y1, z0, z1, thick):
    return [(x, y0, z0), (x, y1, z1), (x, y1, z1 + thick), (x, y0, z0 + thick)]


def turned(builder, profile, color, label, body=-1, transform=None, hollow=False):
    """Revolve a radial cross section around the local z axis for castings and turned wood."""
    n = 96
    angles = np.arange(n) * 2 * np.pi / n
    verts = [(r * np.cos(a), r * np.sin(a), z) for r, z in profile for a in angles]
    faces = []
    for j in range(len(profile) - 1):
        for i in range(n):
            a = j * n + i
            b = j * n + (i + 1) % n
            faces.extend((a, b, b + n, a, b + n, a + n))
    last = n * (len(profile) - 1)
    if hollow:
        for i in range(n):
            j = (i + 1) % n
            faces.extend((last + i, last + j, j, last + i, j, i))
    else:
        for i in range(1, n - 1):
            faces.extend((0, i + 1, i, last, last + i, last + i + 1))
    mesh = newton.Mesh(np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32), compute_inertia=False)
    return builder.add_shape_mesh(body, mesh=mesh, xform=transform, color=color, cfg=passive(), label=label)


def grand_case(builder, mid, *, fixed=False):
    # The touring grand rolls on locked wheels. The live station anchors the cabinet with the action.
    # The nominal cabinet mass and principal inertias exclude the stage-mounted action.
    case = (
        -1
        if fixed
        else builder.add_body(
            com=wp.vec3(1.03, mid + 0.12, 0.72),
            inertia=wp.mat33(43.0, 0, 0, 0, 95.0, 0, 0, 0, 121.0),
            mass=300.0,
            lock_inertia=True,
            label="grand_cabinet",
        )
    )
    shell_start = builder.shape_count
    lacquer = (0.035, 0.048, 0.061)
    widths = [
        (0.328, 0.63),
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
    boards(builder, [ring(x, a, b, 0.74, 0.74, 0.094) for x, a, b in rows], lacquer, "bent_rim", solid=True, body=case)
    # The spruce soundboard begins inside the rim, behind the exposed keys.
    boards(
        builder,
        [ring(x, a - 0.012, b + 0.012, 0.835, 0.835, 0.008) for x, a, b in rows[1:]],
        WOOD,
        "soundboard",
        body=case,
    )
    for side in (1, 2):
        boards(
            builder,
            [ring(x, row[side] - 0.012, row[side] + 0.012, 0.835, 0.835, 0.124) for row in rows[1:] for x in [row[0]]],
            lacquer,
            "lacquered_inner_rim",
            body=case,
        )
    # The cheek blocks, key slip and fallboard frame the action without covering the key tops.
    for dy in (-0.635, 0.635):
        box(builder, case, (0.410, mid + dy, 0.889), (0.120, 0.020, 0.033), lacquer, label="grand_cheek")
    box(builder, case, (0.345, mid, 0.853), (0.014, 0.635, 0.014), lacquer, label="key_slip")
    # Put the nameboard in front of the hammer flanges, with clearance under
    # its lower edge for the raised black keys. The folded top covers the action.
    box(builder, case, (0.488, mid, 0.922), (0.004, 0.614, 0.023), lacquer, label="fallboard")
    box(builder, case, (0.515, mid, 0.947), (0.031, 0.614, 0.003), lacquer, label="fallboard_cap")
    box(builder, case, (0.541, mid, 0.951), (0.003, 0.614, 0.0015), GOLD, label="fallboard_hinge")
    desk = []
    for x, z in ((0.554, 0.944), (0.634, 1.126)):
        desk.append(ring(x, mid - 0.288, mid + 0.288, z, z, 0.010))
    boards(builder, desk, lacquer, "music_desk", body=case)
    box(builder, case, (0.554, mid, 0.949), (0.024, 0.296, 0.006), lacquer, label="desk_lip")
    lid = []
    for x, a, b in rows[1:]:
        lid.append(ring(x, a, a + (b - a) * 0.63, 0.97, 0.97 + (a - b) * 0.76, 0.024))
    boards(builder, lid, lacquer, "raised_grand_lid", body=case)
    beam(builder, (1.05, mid - 0.32, 0.853), (1.05, mid + 0.04, 1.72), 0.013, WOOD, case)
    for shape in range(shell_start, builder.shape_count):
        builder.shape_transform[shape] = wp.transform_multiply(
            pose(0, 0, SEAT_Z["piano"]), builder.shape_transform[shape]
        )
    casters = []
    axle_rotation = wp.quat_from_axis_angle(wp.vec3(1, 0, 0), math.pi / 2)
    for x, y in ((0.42, mid - 0.55), (0.42, mid + 0.55), (2.05, mid + 0.37)):
        turned(
            builder,
            [(0.017, 0.065), (0.023, 0.092), (0.025, 0.17), (0.034, 0.45), (0.046, 0.54), (0.052, 0.58)],
            lacquer,
            "grand_leg",
            body=case,
            transform=pose(x, y, 0),
        )
        turned(
            builder,
            [(0.020, 0.055), (0.026, 0.062), (0.026, 0.090), (0.023, 0.094)],
            GOLD,
            "caster_ferrule",
            body=case,
            transform=pose(x, y, 0),
        )
        wheel_pair = []
        for sign in (-1, 1):
            wheel_pair.append(
                builder.add_shape_cylinder(
                    case,
                    xform=wp.transform(wp.vec3(x, y + sign * 0.017, 0.033), axle_rotation),
                    radius=0.033,
                    half_height=0.008,
                    cfg=fixture(),
                    color=(0.43, 0.30, 0.11),
                    label="caster_wheel",
                )
            )
            beam(builder, (x, y + sign * 0.027, 0.033), (x, y + sign * 0.010, 0.068), 0.0055, GOLD, case)
        beam(builder, (x, y - 0.033, 0.033), (x, y + 0.033, 0.033), 0.0065, GOLD, case)
        casters.append(wheel_pair)
    return casters


def grand_pedals(builder, mid):
    lacquer = (0.035, 0.048, 0.061)
    # A split pedal extension brings the middle and right pedals under the mounted G1's feet.
    box(builder, -1, (0.19 + FOOT_X, PIANO_Y, 0.035 + PIANO_FOOT_Z), (0.019, 0.23, 0.014), lacquer)
    beam(builder, (0.19 + FOOT_X, PIANO_Y, 0.04 + PIANO_FOOT_Z), (0.48, mid, 0.58), 0.017, lacquer)
    box(builder, -1, (0.125 + FOOT_X, PIANO_Y + 0.193, 0.036 + PIANO_FOOT_Z), (0.060, 0.015, 0.007), GOLD)
    pedals = []
    for name, dy in (("sostenuto", 0.119), ("sustain", -0.119)):
        pivot = (0.193 + FOOT_X, PIANO_Y + dy, 0.033 + PIANO_FOOT_Z)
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


def beam(builder, a, b, radius, color, body=-1):
    v = np.asarray(b) - a
    rot = wp.quat_between_vectors(wp.vec3(0, 0, 1), wp.vec3(*(v / np.linalg.norm(v))))
    builder.add_shape_cylinder(
        body,
        xform=wp.transform(wp.vec3(*((np.asarray(a) + b) / 2)), rot),
        radius=radius,
        half_height=np.linalg.norm(v) / 2,
        color=color,
        cfg=passive(),
    )


def carved_bridge(builder, body, at, scale, name, top):
    """Maple bridge with feet, kidneys and heart cut through both faces."""
    from scipy.spatial import Delaunay

    # Millimetres in the violin bridge plane. The cello and viola scale with their bodies.
    half = [
        (0, 5.8),
        (4.8, 7.3),
        (8, 8.4),
        (11.4, 8),
        (13.1, 5.5),
        (11, 0.8),
        (10, 0),
        (20.7, 0),
        (20.5, 2.6),
        (16.7, 3.3),
        (15.5, 6.5),
        (17.7, 9),
        (19.8, 9.7),
        (19.7, 11.7),
        (15.5, 11.4),
        (15.9, 13.3),
        (19.8, 15.7),
        (21.3, 20.8),
        (20.1, 22.1),
        (13, 23.7),
        (6, 24.7),
        (0, 25),
    ]
    boundary = np.array(half + [(-y, z) for y, z in half[-2:0:-1]])
    kidney = np.array(
        [
            (8.1, 10.1),
            (10.5, 10.8),
            (13.8, 13.7),
            (14.3, 16.2),
            (13.4, 17.6),
            (11.7, 17.3),
            (10.8, 15.3),
            (10.0, 13.7),
            (7.3, 12),
            (6.8, 10.6),
        ]
    )
    heart = np.array(
        [
            (0, 12.7),
            (-2, 14.7),
            (-4, 16.8),
            (-4.1, 18.4),
            (-3.2, 19.1),
            (-1.3, 18.7),
            (0, 17.3),
            (1.3, 18.7),
            (3.2, 19.1),
            (4.1, 18.4),
            (4, 16.8),
            (2, 14.7),
        ]
    )
    loops = [boundary, kidney, kidney * [-1, 1], heart]

    def inside(points, loop):
        x, y = points.T
        result = np.zeros(len(points), dtype=bool)
        for a, b in zip(loop, np.roll(loop, -1, axis=0), strict=True):
            if a[1] != b[1]:
                result ^= ((a[1] > y) != (b[1] > y)) & (x < a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]))
        return result

    points = []
    edges = []
    for loop in loops:
        start = len(points)
        for a, b in zip(loop, np.roll(loop, -1, axis=0), strict=True):
            count = max(1, math.ceil(np.linalg.norm(b - a) / 1.0))
            for u in np.arange(count) / count:
                points.append(a + (b - a) * u)
        edges.extend((j, j + 1 if j + 1 < len(points) else start) for j in range(start, len(points)))
    points = np.array(points)
    tri = Delaunay(points).simplices
    centers = points[tri].mean(axis=1)
    keep = inside(centers, boundary)
    for hole in loops[1:]:
        keep &= ~inside(centers, hole)
    tri = tri[keep]
    n = len(points)
    vertices = [
        (
            at + sign * (0.0023 - 0.0010 * z / 25) * scale,
            y * 0.001 * scale,
            (1 - z / 25) * top(at / scale, y * 0.001) * scale,
        )
        for sign in (-1, 1)
        for y, z in points
    ]
    faces = [*tri[:, ::-1].reshape(-1), *(tri + n).reshape(-1)]
    for a, b in edges:
        faces.extend((a, b, b + n, a, b + n, a + n))
    mesh = newton.Mesh(np.array(vertices, dtype=np.float32), np.array(faces, dtype=np.int32), compute_inertia=False)
    builder.add_shape_mesh(body, mesh=mesh, cfg=passive(), color=(0.78, 0.53, 0.26), label=name + "_carved_bridge")


def add_fingerboard(builder, body, scale, k, name):
    # The crowned ebony board extends just past the plucking hand. Its neck ends at the heel.
    vertices = []
    faces = []
    rows = [(-0.84, 0.011), (-0.56, 0.013), (-0.32, 0.016), (-0.13, 0.017), (-0.020, 0.018)]
    divisions = 16
    for x, w in rows:
        for i in range(divisions + 1):
            u = -1 + 2 * i / divisions
            vertices.append((x * scale, u * w * k, (-0.006 - 0.0034 * u * u) * k))
        for u in (1, -1):
            vertices.append((x * scale, u * w * k, -0.014 * k))
    n = divisions + 3
    for row in range(len(rows) - 1):
        for j in range(n):
            a = row * n + j
            b = row * n + (j + 1) % n
            faces.extend((a, b + n, b, a, a + n, b + n))
    for start in (0, (len(rows) - 1) * n):
        for j in range(1, n - 1):
            faces.extend((start, start + j, start + j + 1))
    board = newton.Mesh(
        np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32), compute_inertia=False
    )
    builder.add_shape_mesh(body, mesh=board, cfg=passive(), color=(0.031, 0.026, 0.022), label=name + "_fingerboard")


def pierced_table(builder, body, name, stations, width, top, bridge, k):
    """Carve both soundholes through a 2.8 mm arched plate, with the inner nicks at the bridge."""
    import shapely
    from shapely.geometry import LineString, Point, Polygon

    # Cubic centerline in millimetres. Each wing curls back into its eye.
    curves = [
        [(-31.5, 21.5), (-41, 21), (-40, 32), (-29, 31)],
        [(-29, 31), (-20, 31), (-10, 27.5), (0, 29)],
        [(0, 29), (12, 30), (27, 31), (34, 36)],
        [(34, 36), (41, 41), (35, 47), (31, 41.5)],
    ]
    t = np.linspace(0, 1, 25)[:, None]
    path = np.concatenate(
        [
            (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t**2 * c + t**3 * d
            for a, b, c, d in np.asarray(curves)
        ]
    )
    cuts = []
    for side in (-1, 1):

        def xy(dx, y):
            return (bridge + dx * 0.001, side * y * 0.001)

        cuts.append(
            shapely.union_all(
                [
                    LineString([xy(x, y) for x, y in path]).buffer(0.00145),
                    Point(xy(*path[0])).buffer(0.00345),
                    Point(xy(*path[-1])).buffer(0.0042),
                    Polygon([xy(-2.1, 29), xy(0, 24.4), xy(1.2, 29)]),
                    Polygon([xy(-0.5, 29.5), xy(1.2, 34.0), xy(3.4, 30)]),
                ]
            )
        )
    across = np.linspace(-1, 1, 19)
    grid = np.stack(np.broadcast_arrays(stations[:, None], width(stations)[:, None] * across), axis=-1)
    cells = shapely.polygons(
        np.stack((grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]), axis=-2).reshape(-1, 4, 2)
    )
    triangles = shapely.get_parts(
        shapely.constrained_delaunay_triangles(shapely.difference(cells, shapely.union_all(cuts)))
    )
    coords = shapely.get_coordinates(triangles).reshape(-1, 4, 2)[:, :3]
    xy_points, indices = np.unique(np.round(coords.reshape(-1, 2), 10), axis=0, return_inverse=True)
    z = top(xy_points[:, 0], xy_points[:, 1])
    vertices = np.vstack([np.column_stack((xy_points, z - depth)) for depth in (0.0, 0.0028)])
    n = len(xy_points)
    faces = indices.reshape(-1, 3)
    # GEOS triangles are clockwise. Close both the outer edge and the aperture walls.
    faces = faces[:, ::-1]
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, first, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    a, b = edges[first[counts == 1]].T
    indices = np.vstack((faces, faces[:, ::-1] + n, np.column_stack((b, a, a + n)), np.column_stack((b, a + n, b + n))))
    mesh = newton.Mesh((vertices * k).astype(np.float32), indices.astype(np.int32).ravel(), compute_inertia=False)
    builder.add_shape_mesh(body, mesh=mesh, cfg=passive(), color=(0.55, 0.22, 0.077), label=name + "_spruce_table")


def add_strings(builder, idx, station, pick):
    from scipy.interpolate import PchipInterpolator

    name, scale = QUARTET[idx], SCALES[idx]
    links = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(builder.body_label) if label.startswith(name + "/")}
    body = links["instrument_case"]
    origin, axes = string_frame(idx)
    origin = origin + [0, station, 0]
    k = scale / 0.328
    size = np.array(
        [
            -0.18,
            -0.173,
            -0.153,
            -0.120,
            -0.091,
            -0.072,
            -0.069,
            -0.057,
            -0.030,
            -0.004,
            0.010,
            0.017,
            0.021,
            0.034,
            0.061,
            0.097,
            0.129,
            0.154,
            0.168,
            0.174,
        ]
    )
    widths = np.array(
        [
            0.009,
            0.043,
            0.065,
            0.080,
            0.082,
            0.072,
            0.074,
            0.062,
            0.052,
            0.054,
            0.062,
            0.073,
            0.080,
            0.083,
            0.098,
            0.103,
            0.094,
            0.074,
            0.046,
            0.010,
        ]
    )
    bridge = 0.22 * scale
    # A 195 mm body stop locates the bridge relative to the top edge on the violin.
    size += bridge / k - 0.195 - size[0]
    width = PchipInterpolator(size, widths)

    def top(s, y):
        w = width(np.clip(s, *size[[0, -1]]))
        return (
            -0.035
            + 0.015
            * np.maximum(0, 1 - (y / w) ** 2)
            * np.sin(np.pi * (np.clip(s, *size[[0, -1]]) - size[0]) / (size[-1] - size[0])) ** 0.65
        )

    def wire(a, b, r, color):
        beam(builder, np.asarray(a) * k, np.asarray(b) * k, r * k, color, body)

    def oval(position, radii, color, label, cfg=None):
        builder.add_shape_ellipsoid(
            body,
            xform=pose(*(np.asarray(position) * k)),
            rx=radii[0] * k,
            ry=radii[1] * k,
            rz=radii[2] * k,
            color=color,
            cfg=cfg or passive(),
            label=name + "_" + label,
        )

    # Arch both plates, turn the edges into ribs, and join the ends into a closed body.
    vertices = []
    faces = []
    stations = np.unique(np.r_[np.linspace(size[0], size[-1], 63), size])
    lateral = np.linspace(-1, 1, 19)
    for s0 in stations:
        w = width(s0)
        ring = [(s0, u * w, top(s0, u * w)) for u in lateral]
        ring.extend((s0, u * w, -0.066 - (top(s0, u * w) + 0.035) * 0.62) for u in lateral[::-1])
        vertices.extend(ring)
    n = 2 * len(lateral)
    for i in range(len(stations) - 1):
        for j in range(len(lateral) - 1, n):
            a = i * n + j
            b = i * n + (j + 1) % n
            faces.extend((a, b + n, b, a, a + n, b + n))
    for end, sign in ((0, False), ((len(stations) - 1) * n, True)):
        for j in range(1, n - 1):
            tri = (end, end + j, end + j + 1)
            faces.extend(tri[::-1] if sign else tri)
    maple = (0.43, 0.147, 0.054)
    mesh = newton.Mesh(
        np.asarray(vertices, dtype=np.float32) * k, np.array(faces, dtype=np.int32), compute_inertia=False
    )
    builder.add_shape_mesh(body, mesh=mesh, cfg=passive(), color=maple, label=name + "_varnished_plates")
    for side in (-1, 1):
        for offset, r, color in ((0.0021, 0.00062, (0.079, 0.040, 0.018)), (0.0035, 0.00048, WOOD)):
            path = [(u, side * (width(u) - offset), top(u, side * (width(u) - offset)) + 0.00025) for u in stations]
            for a, b in zip(path, path[1:]):
                wire(a, b, r, color)
    pierced_table(builder, body, name, stations, width, top, bridge / k, k)
    add_fingerboard(builder, body, scale, k, name)
    # Maple neck and heel below the ebony playing surface.
    for z, color, thickness, label in ((-0.015, (0.63, 0.37, 0.18), 0.009, "neck"),):
        rows = []
        for u, w in ((-0.84, 0.011), (-0.55, 0.014), (-0.21, 0.020), (-0.15, 0.021)):
            x = u * scale
            rows.append(
                [
                    (x, -w * k, (z - thickness) * k),
                    (x, w * k, (z - thickness) * k),
                    (x, w * k, z * k),
                    (x, -w * k, z * k),
                ]
            )
        boards(builder, rows, color, name + "_" + label, body=body)
    scroll_x = (bridge - scale) / k - 0.043
    wire((scroll_x + 0.045, 0, -0.010), (scroll_x - 0.010, 0, -0.018), 0.011, (0.40, 0.14, 0.043))
    for side in (-1, 1):
        spiral = [
            (
                scroll_x + 0.015 * np.exp(-0.15 * u) * np.cos(u),
                side * 0.010,
                -0.014 + 0.015 * np.exp(-0.15 * u) * np.sin(u),
            )
            for u in np.linspace(0, 2.6 * np.pi, 28)
        ]
        for a, b in zip(spiral, spiral[1:]):
            wire(a, b, 0.0032, maple)
    for j in range(4):
        side = (-1) ** j
        p = (scroll_x + 0.014 + j * 0.009, side * 0.028, -0.012)
        wire((p[0], 0, p[2]), p, 0.0027, (0.062, 0.039, 0.021))
        oval(p, (0.0064, 0.004, 0.0085), (0.075, 0.042, 0.021), "peg")
    carved_bridge(builder, body, bridge, k, name, top)
    tail = []
    for x, w, z in (
        (0.123, 0.0155, -0.008),
        (0.128, 0.016, -0.008),
        (0.153, 0.012, -0.011),
        (0.200, 0.007, -0.021),
        (0.218, 0.004, -0.026),
    ):
        tail.append(
            [
                (x * k, -w * k, (z - 0.004) * k),
                (x * k, w * k, (z - 0.004) * k),
                (x * k, w * k, z * k),
                (x * k, -w * k, z * k),
            ]
        )
    boards(builder, tail, (0.035, 0.030, 0.024), name + "_tailpiece", body=body)
    for side in (-1, 1):
        wire((0.215, side * 0.0035, -0.026), (size[-1], side * 0.002, -0.043), 0.0009, (0.08, 0.06, 0.04))
    for dy in string_offsets(idx):
        oval((0.128, (dy / k) * 0.66, -0.0064), (0.0017, 0.0017, 0.0011), (0.65, 0.66, 0.65), "fine_tuner")
    if idx != 3:
        oval((0.199, 0.036, -0.026), (0.050, 0.034, 0.012), (0.052, 0.037, 0.028), "chinrest")
        oval((0.169, 0, -0.073), (0.055, 0.029, 0.009), (0.055, 0.047, 0.039), "shoulder_pad")
    else:
        # Register the rubber tip on the floor with the upper bout between the knees.
        local_y = 0.0
        pin_z = -0.050 * k
        length = (-origin[2] - axes[2, 2] * pin_z) / axes[2, 0]
        beam(
            builder, (size[-1] * k, local_y, pin_z), (length - 0.010, local_y, pin_z), 0.0038, (0.65, 0.66, 0.65), body
        )
        builder.add_shape_sphere(
            body,
            xform=pose(length - 0.003, local_y, pin_z),
            radius=0.008,
            color=(0.035, 0.029, 0.024),
            cfg=fixture(),
            label="cello_endpin",
        )
    voices = []
    for j, dy in enumerate(string_offsets(idx)):
        midi = OPEN_MIDI[idx][j]
        modes = string_modes(idx, j)
        at = origin + axes @ [0, dy, 0]
        receiver_body = links[f"wire_{j}"]
        cfg = compliant(1.8e10)
        cfg.ke, cfg.kd = 3e4, 12.0
        cfg.sdf_target_voxel_size = 0.00045
        cfg.density = 0.0
        shape = box(builder, receiver_body, (0, 0, 0), (0.016, 0.0016, 0.0016), (0.75, 0.76, 0.71), cfg)
        builder.shape_flags[shape] &= ~int(newton.ShapeFlags.VISIBLE)
        radius = 0.00044 if idx != 3 else 0.00072
        angles = 2 * np.pi * np.arange(8) / 8
        verts = [
            (bridge - u * scale, dy + radius * np.cos(a), radius * np.sin(a))
            for u in np.linspace(0, 1, 49)
            for a in angles
        ]
        faces = []
        for ring_index in range(48):
            for face in range(8):
                v0 = ring_index * 8 + face
                v1 = ring_index * 8 + (face + 1) % 8
                faces.extend((v0, v1 + 8, v1, v0, v0 + 8, v1 + 8))
        mesh = newton.Mesh(np.asarray(verts, dtype=np.float32), faces, compute_inertia=False)
        builder.add_shape_mesh(
            body, mesh=mesh, cfg=passive(), color=(0.74, 0.73, 0.68), label=f"{name}_{midi}_speaking_string"
        )
        beam(builder, (bridge, dy, 0), (0.128 * k, dy * 0.66, -0.0064 * k), 0.00057, GOLD, body)
        voice = Voice(
            f"{name}_{midi}",
            tuple(at),
            tuple(origin + axes @ [0.06 * k, 0, -0.03 * k]),
            shape,
            pick,
            scale,
            modes,
            name,
        )
        voice.normal = tuple(axes[:, 2])
        voices.append(voice)
    return voices


def add_kick(builder, station):
    """A footboard, axle and beater share a physical hinge in a direct-drive pedal."""
    x, y, z = 0.025 + FOOT_X, station - 0.119, 0.032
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
    # Lacquered ply shell, counterhoops, tension claws and angled bass-drum spurs.
    forward = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), math.pi / 2)

    def shell(profile, color, label):
        turned(builder, profile, color, label, transform=wp.transform(wp.vec3(cx, y, cz), forward), hollow=True)

    shell(
        [(r, 0.002), (r + 0.006, 0.003), (r + 0.009, 0.012), (r + 0.009, 0.322), (r + 0.006, 0.332), (r, 0.333)],
        RED,
        "kick_drum_shell",
    )
    for x0 in (0.001, 0.316):
        shell(
            [(r - 0.002, x0), (r + 0.015, x0), (r + 0.015, x0 + 0.017), (r - 0.002, x0 + 0.017)],
            (0.041, 0.035, 0.030),
            "bass_hoop",
        )
    metal = (0.53, 0.56, 0.58)
    for angle in np.arange(10) * 2 * np.pi / 10:
        dy, dz = (r + 0.016) * math.sin(angle), (r + 0.016) * math.cos(angle)
        for start, end in ((0.006, 0.118), (0.218, 0.328)):
            beam(builder, (cx + start, y + dy, cz + dz), (cx + end, y + dy, cz + dz), 0.0023, metal)
            x0 = cx + (end if start < 0.1 else start)
            box(builder, -1, (x0, y + dy, cz + dz), (0.015, 0.005, 0.006), metal, label="kick_lug")
    for sign in (-1, 1):
        beam(builder, (cx + 0.26, y + sign * 0.17, cz - 0.06), (cx + 0.32, y + sign * 0.24, 0.014), 0.006, metal)
        builder.add_shape_sphere(
            -1, xform=pose(cx + 0.32, y + sign * 0.24, 0.009), radius=0.010, cfg=passive(), color=(0.035, 0.03, 0.028)
        )
    builder.add_shape_cylinder(
        -1,
        xform=wp.transform(wp.vec3(cx + 0.33, y, cz), rot),
        radius=r,
        half_height=0.003,
        cfg=fixture(),
        color=(0.085, 0.11, 0.12),
        label="kick_resonant_head",
    )
    return Voice("kick", (cx, y, cz), (cx + 0.16, y, cz), skin, tip, r, modes, "kick", 0), tread
