# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Read Newton tactile arrays on finger picks, shoe soles and instrument playing surfaces."""

import numpy as np
from instruments import PICK_KH, PICK_RADIUS, SOLE_KH
from newton.sensors import SensorTactile
from scipy.spatial import ConvexHull


class SkinBank:
    """Sample equal-area taxels and integrate normal pressure over each instrumented patch."""

    def __init__(
        self,
        backend,
        tips,
        surfaces,
        points,
        normals,
        area,
        modulus,
        max_depth,
        ticks,
        tolerance=None,
        reference_search=0.005,
    ):
        points = np.asarray(points)
        grids = (
            [(tips, points)] if points.ndim == 2 else [([tip], grid) for tip, grid in zip(tips, points, strict=True)]
        )
        self.sensors = []
        for shapes, grid in grids:
            sensor = SensorTactile(
                backend.model,
                backend.collision_pipeline,
                shapes,
                grid,
                normals,
                counterpart_shapes=surfaces,
                max_depth=max_depth,
                reference_search=reference_search,
                tolerance=tolerance or min(0.00006, max_depth / 100),
            )
            self.sensors.append((sensor, [sensor.sensing_indices.index(tip) for tip in shapes]))
        self.depth = np.zeros((ticks, len(tips), points.shape[-2]), np.float32)
        self.status = np.zeros(self.depth.shape, np.uint8)
        self.force = np.zeros((ticks, len(tips)), np.float32)
        self.newtons_per_meter = area * modulus

    def read(self, state, step):
        offset = 0
        for sensor, rows in self.sensors:
            columns = slice(offset, offset + len(rows))
            sensor.update(state)
            self.depth[step, columns] = sensor.deformation.numpy()[rows]
            self.status[step, columns] = sensor.status.numpy()[rows]
            offset += len(rows)
        flags = self.status[step]
        mask = flags & int(SensorTactile.Status.HIT | SensorTactile.Status.DEPTH_LIMIT) != 0
        self.force[step] = self.newtons_per_meter * (self.depth[step] * mask).sum(axis=1)
        return self.force[step]

    def telemetry(self, name, n):
        return {
            name + "_deformation_m": self.depth[:n],
            name + "_taxel_status": self.status[:n],
            name + "_feedback_N": self.force[:n],
        }


def cap_taxels(vertices, directions):
    """Seed rays from the cap interior. Newton refines each surface point against its CAD SDF."""
    hull = ConvexHull(vertices)
    center = vertices[hull.vertices].mean(axis=0)
    normals, offset = hull.equations[:, :3], hull.equations[:, 3]
    denominator = directions @ normals.T
    distance = np.divide(
        -(normals @ center + offset), denominator, out=np.full_like(denominator, np.inf), where=denominator > 1e-9
    )
    return center + directions * distance.min(axis=1)[:, None]


def index_taxels(hand, grid, half_depth):
    if not hand.wuji:
        points = np.array([(x, y, -half_depth) for x in grid for y in grid])
        return points, np.tile([0, 0, -1], (len(points), 1))
    n = hand.cap_outward
    a = np.eye(3)[np.argmin(np.abs(n))]
    tangent = np.cross(n, a)
    tangent /= np.linalg.norm(tangent)
    directions = np.array([n + (x * tangent + y * np.cross(n, tangent)) / 0.008 for x in grid for y in grid])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return cap_taxels(hand.cap_vertices, directions), directions


def pick_skins(backend, hands, receivers, ticks):
    # Equal-area latitude bands resolve both faces of a pick during a lateral release.
    u = 2 * (np.arange(6) + 0.5) / 6 - 1
    if hands[0].wuji:
        # Stay on the exposed rubber, clear of the recessed mounting socket.
        u = 0.30 + 0.62 * u
    a = 2 * np.pi * (np.arange(12) + 0.17) / 12
    z, angle = np.meshgrid(u, a, indexing="ij")
    radius = np.sqrt(1 - z**2)
    normals = np.stack((radius * np.cos(angle), radius * np.sin(angle), z), axis=-1).reshape(-1, 3)
    return SkinBank(
        backend,
        [h.tip for h in hands],
        receivers,
        cap_taxels(hands[0].cap_vertices, normals) if hands[0].wuji else PICK_RADIUS * normals,
        normals,
        (ConvexHull(hands[0].cap_vertices).area if hands[0].wuji else 4 * np.pi * PICK_RADIUS**2) / len(normals),
        PICK_KH,
        2 * PICK_RADIUS,
        ticks,
        reference_search=0.0018 if hands[0].wuji else 0.005,
    )


def sole_skins(backend, tips, treads, ticks):
    pitch = 0.004
    points = np.array([(0.113 + x * pitch, y * pitch, -0.035) for x in range(-2, 3) for y in range(-2, 3)])
    return SkinBank(
        backend, tips, treads, points, np.tile([0, 0, -1], (len(points), 1)), pitch**2, SOLE_KH, 0.008, ticks
    )


def instrument_skins(backend, hands, keys, voices, kick_index, treads, ticks):
    """Place a witness array on the instrument side of every playing interface."""
    banks = {}

    def surface(name, shapes, partners, x, y, z, direction, area, modulus=1.8e10, tolerance=2e-6, offsets=None):
        # Offset from voxel seams before Newton projects the taxels onto the undeformed surface.
        points = np.array([(a + 0.000017, b + 0.000023, z + direction * 0.000013) for a in x for b in y])
        normals = np.tile([0, 0, direction], (len(points), 1))
        if offsets is not None:
            points = points[None, :, :] + np.asarray(offsets)[:, None, :]
        banks[name] = SkinBank(
            backend,
            shapes,
            partners,
            points,
            normals,
            area,
            modulus,
            0.00025,
            ticks,
            tolerance=tolerance,
            reference_search=min(0.005, z),
        )

    surface("key", keys, [hands[0].tip], 0.004 + 0.004 * np.arange(-2, 3), [-0.004, 0, 0.004], 0.008, 1, 0.004**2)
    kit = voices[len(keys) : kick_index]
    xy = np.arange(-3, 4) * 0.004
    surface(
        "kit",
        [v.receiver for v in kit[:3]],
        [h.tip for h in hands[1:3]],
        xy,
        xy,
        0.008,
        1,
        0.004**2,
        offsets=[np.subtract(v.target, v.source) for v in kit[:3]],
    )
    for v in kit[3:]:
        dx, dy, _ = np.subtract(v.target, v.source)
        surface(v.name, [v.receiver], [v.exciter], xy + dx, xy + dy, 0.008, 1, 0.004**2)
    kick = voices[kick_index]
    # The direct-drive beater describes an arc below the head center. Local +x is stage +z.
    surface("kick_head", [kick.receiver], [kick.exciter], xy - 0.055, xy, 0.008, 1, 0.004**2)
    strings = voices[kick_index + 1 :]
    # Wrap each wire contact patch on four faces so a lateral release is observable.
    points, normals = [], []
    for x in np.arange(-3, 4) * 0.003 + 0.000017:
        for axis, side in ((2, 1), (1, 1), (2, -1), (1, -1)):
            for lateral in (-0.001, 0.0, 0.001):
                point, normal = np.zeros(3), np.zeros(3)
                point[0], point[axis], point[3 - axis] = x, side * 0.001613, lateral + 0.000023
                normal[axis] = side
                points.append(point)
                normals.append(normal)
    banks["string"] = SkinBank(
        backend,
        [v.receiver for v in strings],
        [h.tip for h in hands[4:8]],
        np.array(points),
        np.array(normals),
        0.003 * 0.001,
        1.8e10,
        0.00025,
        ticks,
        tolerance=2e-6,
        reference_search=0.00073,
    )
    surface(
        "tread",
        treads,
        [hands[8].tip, hands[9].tip, hands[3].tip],
        np.arange(-5, 6) * 0.006,
        np.arange(-2, 3) * 0.004,
        0.005,
        1,
        0.006 * 0.004,
        1.5e10,
        tolerance=5e-6,
    )
    return banks
