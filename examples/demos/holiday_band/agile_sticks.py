# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Apply Newton contact between the SN exterior and the two recorded mallets."""

import itertools
import json

import mujoco
import newton
import numpy as np
import warp as wp
from agile_clearance import blend_pose
from scipy.spatial import ConvexHull


class StickContacts:
    """Kinematic mallets preserve the source strikes while contact can deflect the drummer's hand."""

    def __init__(self, builder, native, stage):
        config = newton.ModelBuilder.ShapeConfig(density=0.0, gap=0.0, margin=0.0, ke=2e5, kd=150, mu=0.45)
        links = {name.rsplit("/", 1)[-1]: i for i, name in enumerate(builder.body_label)}
        shells = []
        for geom in np.flatnonzero(native.geom_group == 1):
            name = native.body(native.geom_bodyid[geom]).name
            mesh = native.geom_dataid[geom]
            start = native.mesh_vertadr[mesh]
            vertices = native.mesh_vert[start : start + native.mesh_vertnum[mesh]]
            hull = ConvexHull(vertices)
            faces = hull.simplices.copy()
            triangles = vertices[faces]
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            flip = (normals * hull.equations[:, :3]).sum(axis=1) < 0
            faces[flip] = faces[flip, ::-1]
            shell = newton.Mesh(vertices, faces.ravel(), compute_inertia=False, maxhullvert=len(hull.vertices))
            pose = wp.transform(wp.vec3(*native.geom_pos[geom]), wp.quat(*np.roll(native.geom_quat[geom], -1)))
            shells.append(
                builder.add_shape_mesh(links[name], mesh=shell, xform=pose, cfg=config, label=f"shell_{geom}")
            )

        layout = json.loads((stage / "stage.json").read_text())
        sides = ("left", "right")
        stick_bodies = [layout["bodies"].index("drums/" + side + "_stick") for side in sides]
        with np.load(stage / "body-poses.npz") as take:
            self.poses = take["world_xyzw"][:, stick_bodies]
            self.fps = float(take["fps"])
        mallets = []
        for side, body in zip(sides, stick_bodies, strict=True):
            link = builder.add_link(label=side + "_mallet", is_kinematic=True)
            builder.add_articulation(joints=[builder.add_joint_fixed(-1, link)])
            for shape in layout["shapes"]:
                if shape["body"] != body:
                    continue
                local = shape["pose"]
                pose = wp.transform(wp.vec3(*local[:3]), wp.quat(*local[3:]))
                args = dict(xform=pose, cfg=config, label=shape["label"])
                radius, y, z = shape["scale"]
                if shape["kind"] == "CAPSULE":
                    geom = builder.add_shape_capsule(link, radius=radius, half_height=y, **args)
                elif shape["kind"] == "SPHERE":
                    geom = builder.add_shape_sphere(link, radius=radius, **args)
                elif shape["kind"] == "ELLIPSOID":
                    geom = builder.add_shape_ellipsoid(link, rx=radius, ry=y, rz=z, **args)
                else:
                    raise ValueError(f"Unsupported mallet surface {shape['kind']}")
                mallets.append(geom)
        # The existing SN solve excludes robot self-contact. Enable only exterior–mallet pairs.
        for group in (shells, mallets):
            for a, b in itertools.combinations(group, 2):
                builder.add_shape_collision_filter_pair(a, b)

    def bind(self, solver, times):
        model = solver.mj_model
        self.data = solver.mj_data
        self.ids = [
            next(model.body_mocapid[i] for i in range(model.nbody) if model.body(i).name.endswith(side + "_mallet"))
            for side in ("left", "right")
        ]
        if min(self.ids) < 0:
            raise ValueError("Expected two driven mallet bodies")
        # The two rigid surfaces have a small contact margin, like the skin layer
        # of the hand. Audit the uninflated visible surfaces independently.
        model.geom_margin[:] = 0.0018
        model.geom_gap[:] = 0
        model.geom_solref[:] = [2.2 * (times[1] - times[0]), 1]
        model.geom_solimp[:] = [0.995, 0.999, 0.0005, 0.5, 2]
        ticks = times * self.fps
        first = np.minimum(ticks.astype(int), len(self.poses) - 2)
        self.path = blend_pose(self.poses[first], self.poses[first + 1], (ticks - first)[:, None, None])
        self.side_by_id = np.full(model.nbody, -1, dtype=int)
        for side, mocap in enumerate(self.ids):
            self.side_by_id[model.body_mocapid == mocap] = side
        self.body_by_geom = model.geom_bodyid
        self.normal_load = np.zeros((len(times), 2), dtype=np.float32)
        self.model = model
        self.wrench = np.empty(6)

    def set_pose(self, tick):
        poses = self.path[tick]
        self.data.mocap_pos[self.ids] = poses[:, :3]
        self.data.mocap_quat[self.ids] = np.roll(poses[:, 3:], 1, axis=1)

    def record(self, tick):
        for i, contact in enumerate(self.data.contact):
            side = self.side_by_id[self.body_by_geom[contact.geom]].max()
            if side >= 0 and contact.efc_address >= 0:
                mujoco.mj_contactForce(self.model, self.data, i, self.wrench)
                self.normal_load[tick, side] += self.wrench[0]
