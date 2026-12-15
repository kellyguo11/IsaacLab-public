# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sample the native Wuji distal skins against the solved grand keytops with Newton SensorTactile."""

import newton
import numpy as np
import warp as wp
from instruments import add_piano, compliant
from newton.sensors import SensorTactile
from scipy.spatial import ConvexHull


def surface_taxels(vertices, faces, count):
    """Spread taxels over the original skin, including its sides and nail-facing end."""
    triangles = vertices[faces]
    centers = triangles.mean(axis=1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    size = np.linalg.norm(normals, axis=1)
    centers, normals = centers[size > 1e-11], normals[size > 1e-11] / size[size > 1e-11, None]
    pick = int(np.argmax(np.linalg.norm(centers - centers.mean(axis=0), axis=1)))
    separation = np.full(len(centers), np.inf)
    indexes = []
    for _ in range(count):
        indexes.append(pick)
        separation = np.minimum(separation, np.sum((centers - centers[pick]) ** 2, axis=1))
        pick = int(np.argmax(separation))
    return centers[indexes], normals[indexes]


def record_taxels(native, trajectory, fps, output):
    builder = newton.ModelBuilder()
    caps, native_ids, positions, normals, names = [], [], [], [], []
    for g in np.flatnonzero(native.geom_group == 3):
        body_id = native.geom_bodyid[g]
        name = native.body(body_id).name
        if not name.endswith("_tip_sensor_frame"):
            continue
        mesh = native.geom_dataid[g]
        v = native.mesh_vertadr[mesh]
        vertices = native.mesh_vert[v : v + native.mesh_vertnum[mesh]]
        # MuJoCo collides the convex hull of each native distal collision mesh. Build
        # its watertight SDF so inward-facing CAD triangles cannot carry skin taxels.
        hull = ConvexHull(vertices)
        faces = hull.simplices.copy()
        triangles = vertices[faces]
        face_normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        reverse = np.sum(face_normal * hull.equations[:, :3], axis=1) < 0
        faces[reverse] = faces[reverse, ::-1]
        cap = newton.Mesh(vertices, faces.ravel(), compute_inertia=False)
        cap.build_sdf(target_voxel_size=0.00055, narrow_band_range=(-0.009, 0.009), margin=0.002)
        pose = wp.transform(wp.vec3(*native.geom_pos[g]), wp.quat(*np.roll(native.geom_quat[g], -1)))
        link = builder.add_body(label=name)
        caps.append(
            builder.add_shape_mesh(
                link,
                xform=pose,
                mesh=cap,
                cfg=newton.ModelBuilder.ShapeConfig(is_hydroelastic=True, kh=2.4e7, gap=0, margin=0),
            )
        )
        point, normal = surface_taxels(vertices, faces, 49)
        positions.append(point)
        normals.append(normal)
        native_ids.append(body_id - 1)
        names.append(name)
    concert = newton.ModelBuilder()
    _, sources = add_piano(concert)
    keys = []
    for shape in sources:
        body = concert.shape_body[shape]
        link = builder.add_body(xform=concert.body_q[body], label=concert.body_label[body])
        hx, hy, hz = concert.shape_scale[shape]
        keys.append(
            builder.add_shape_box(
                link, xform=concert.shape_transform[shape], hx=hx, hy=hy, hz=hz, cfg=compliant(1.8e10)
            )
        )
    model = builder.finalize(device="cuda:0")
    pipeline = newton.CollisionPipeline(model, broad_phase="sap")
    sensors = [
        SensorTactile(model, pipeline, [cap], point, normal, counterpart_shapes=keys, max_depth=0.008)
        for cap, point, normal in zip(caps, positions, normals, strict=True)
    ]
    state = model.state()
    poses = state.body_q.numpy()
    with np.load(output / "piano-contact.npz") as contact:
        angles = contact["key_angle"]
        dt = float(contact["dt"])
    depth = np.zeros((len(trajectory), len(caps), len(positions[0])), np.float32)
    status = np.zeros(depth.shape, np.uint8)
    for i, frame in enumerate(trajectory):
        poses[: len(caps)] = frame[native_ids]
        q = angles[min(round(i / (fps * dt)), len(angles) - 1)]
        poses[len(caps) :, 4] = -np.sin(q / 2)
        poses[len(caps) :, 6] = np.cos(q / 2)
        state.body_q.assign(poses)
        for j, sensor in enumerate(sensors):
            sensor.update(state)
            depth[i, j] = sensor.deformation.numpy()[0]
            status[i, j] = sensor.status.numpy()[0]
    np.savez_compressed(
        output / "piano-taxels.npz",
        deformation_m=depth,
        status=status,
        skin_names=names,
        taxel_position_m=positions,
        taxel_normal=normals,
        fps=fps,
    )
