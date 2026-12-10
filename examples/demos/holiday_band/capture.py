# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Export the visible Newton geometry and measured rigid poses for offline photography."""

import json

import newton
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation


def vibrating_meshes(builder, voices):
    by_name = {voice.name: (i, voice) for i, voice in enumerate(voices)}
    surfaces = {}
    for shape, label in enumerate(builder.shape_label):
        if not label.endswith(("_speaking_string", "_lathed_bronze")):
            continue
        name = label.removesuffix("_speaking_string").removesuffix("_lathed_bronze")
        voice_id, voice = by_name[name]
        vertices = np.asarray(builder.shape_source[shape].vertices, dtype=np.float32)
        if voice.modes.string:
            u = np.clip((vertices[:, 0].max() - vertices[:, 0]) / voice.size, 0, 1)
            basis = np.sin(np.pi * u[:, None] * np.arange(1, len(voice.modes.q) + 1))
            basis[(u < 1e-6) | (u > 1 - 1e-6)] = 0
        else:
            r = np.linalg.norm(vertices[:, :2], axis=1) / voice.size
            basis = voice.modes.membrane_shape(r, np.arctan2(vertices[:, 1], vertices[:, 0]))
        surfaces[shape] = (voice_id, name, vertices, basis.astype(np.float32))
    return surfaces


def prepare_surfaces(builder, voices, output):
    meshes = vibrating_meshes(builder, voices)
    if output is not None:
        capture_geometry(builder, output, meshes)
    # The live viewer draws these shapes from their measured deformations.
    for shape in meshes:
        builder.shape_flags[shape] &= ~int(newton.ShapeFlags.VISIBLE)
    return meshes


class LiveSurfaces:
    """Publish moving world-space meshes to the Newton viewer at its refresh rate."""

    def __init__(self, builder, meshes, device):
        self.meshes = []
        for shape, (i, name, rest, basis) in meshes.items():
            points = wp.empty(len(rest), dtype=wp.vec3, device=device)
            tri = wp.array(builder.shape_source[shape].indices, dtype=wp.int32, device=device)
            self.meshes.append(
                (i, name, rest, basis, builder.shape_body[shape], points, tri, builder.shape_color[shape])
            )

    def draw(self, viewers, body_state, q):
        for i, name, rest, basis, body, points, triangles, color in self.meshes:
            vertices = rest.copy()
            vertices[:, 2] += basis @ q[i, : basis.shape[1]]
            pose = body_state[body]
            points.assign(Rotation.from_quat(pose[3:]).apply(vertices) + pose[:3])
            for viewer in viewers:
                viewer.log_mesh(
                    f"/Instruments/{name}", points, triangles, color=tuple(color), metallic=0.70, dynamic=True
                )


def capture_geometry(builder, directory, surfaces):
    shapes, meshes, buffers = [], {}, {}
    for i, flags in enumerate(builder.shape_flags):
        if not int(flags) & int(newton.ShapeFlags.VISIBLE):
            continue
        kind = newton.GeoType(builder.shape_type[i]).name
        if kind == "PLANE":
            continue
        mesh = builder.shape_source[i]
        entry = dict(
            kind=kind,
            body=builder.shape_body[i],
            label=builder.shape_label[i],
            scale=list(builder.shape_scale[i]),
            pose=list(builder.shape_transform[i]),
            color=list(builder.shape_color[i]),
        )
        if kind in ("MESH", "CONVEX_MESH"):
            key = id(mesh)
            if key not in meshes:
                name = f"mesh_{len(meshes)}"
                meshes[key] = name
                buffers[name + "_v"] = np.asarray(mesh.vertices, dtype=np.float32)
                buffers[name + "_f"] = np.asarray(mesh.indices, dtype=np.int32).reshape(-1, 3)
            entry["mesh"] = meshes[key]
            if i in surfaces:
                _, name, _, basis = surfaces[i]
                entry["vibrating_voice"] = name
                buffers[name + "_basis"] = basis
        shapes.append(entry)
    directory.mkdir(exist_ok=True, parents=True)
    (directory / "stage.json").write_text(json.dumps({"shapes": shapes, "bodies": list(builder.body_label)}))
    np.savez_compressed(directory / "geometry.npz", **buffers)
