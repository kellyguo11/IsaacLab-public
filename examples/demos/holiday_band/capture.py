# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Export the visible Newton geometry and measured rigid poses for offline photography."""

import json

import newton
import numpy as np


def capture_geometry(builder, directory):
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
        shapes.append(entry)
    directory.mkdir(exist_ok=True, parents=True)
    (directory / "stage.json").write_text(json.dumps({"shapes": shapes, "bodies": list(builder.body_label)}))
    np.savez_compressed(directory / "geometry.npz", **buffers)
