# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Hydroelastic touch along the D string, in the instrument's local coordinates."""

import newton
import numpy as np
import warp as wp
from instruments import compliant
from newton.sensors import SensorTactile
from scipy.spatial.transform import Rotation
from violin_scene import AXES, BOW_LENGTH, HAIR_GAP, NUT, ORIGIN, Y


class StringTouch:
    """Read the measured CAD cap and bow against two narrow tactile strips.

    This observer shares rigid poses with the Newton player. Its hydroelastic
    surfaces measure touch once; the player's reduced string supplies the loads.
    """

    def __init__(self, player, device):
        b = newton.ModelBuilder()
        self.hand_bodies = []
        tools = []
        for side in ("left", "right"):
            body = b.add_body(is_kinematic=True, label=side)
            if side == "right" and player.bowed:
                along, up = -player.slant, player.normal
                basis = np.column_stack((np.cross(along, up), along, up))
                center = player.grip + BOW_LENGTH / 2 * along - HAIR_GAP * up
                pose = wp.transform(center, Rotation.from_matrix(basis).as_quat())
                cfg = compliant(2.5e7)
                cfg.sdf_target_voxel_size = 0.0004
                shape = b.add_shape_box(body, xform=pose, hx=0.0035, hy=BOW_LENGTH / 2, hz=0.00035, cfg=cfg)
                hand = player.palm
            else:
                hand, points = player.caps[side]
                model = player.model
                mesh = model.mesh(side + "_finger2_tip_link")
                faces = model.mesh_face[mesh.faceadr[0] : mesh.faceadr[0] + mesh.facenum[0]]
                cap = newton.Mesh(points, faces.ravel())
                cap.build_sdf(target_voxel_size=0.00045, narrow_band_range=(-0.006, 0.006), margin=0.002)
                shape = b.add_shape_mesh(
                    body, mesh=cap, cfg=newton.ModelBuilder.ShapeConfig(kh=2.5e7, is_hydroelastic=True, margin=0, gap=0)
                )
            self.hand_bodies.append(hand)
            tools.append(shape)
        receivers = []
        self.lanes = []
        for start, end, top in [(NUT + 0.003, NUT + 0.105, -0.00065), (-0.025, 0.065, 0.00043)]:
            center = (start + end) / 2
            cfg = compliant(2.5e7)
            cfg.sdf_target_voxel_size = 0.0004
            shape = b.add_shape_box(
                -1,
                xform=wp.transform((center, Y, top - 0.002), wp.quat_identity()),
                hx=(end - start) / 2,
                hy=0.0007,
                hz=0.002,
                cfg=cfg,
            )
            xs = np.arange(start + 0.001, end - 0.0005, 0.001)
            taxels = np.column_stack((xs - center, np.zeros(len(xs)), np.full(len(xs), 0.002)))
            self.lanes.append(xs)
            receivers.append((shape, taxels))
        self.model = b.finalize(device=device)
        self.state = self.model.state()
        pipeline = newton.CollisionPipeline(self.model, broad_phase="nxn")
        self.sensors = [
            SensorTactile(
                self.model,
                pipeline,
                [receiver],
                points,
                np.tile([0.0, 0.0, 1.0], (len(points), 1)),
                counterpart_shapes=[tool],
                max_depth=0.005,
                tolerance=0.00002,
            )
            for (receiver, points), tool in zip(receivers, tools, strict=True)
        ]
        self.poses = self.state.body_q.numpy()

    def read(self, player):
        for i, body in enumerate(self.hand_bodies):
            self.poses[i, :3] = (player.data.xpos[body] - ORIGIN) @ AXES
            self.poses[i, 3:] = Rotation.from_matrix(AXES.T @ player.basis(body)).as_quat()
        self.state.body_q.assign(self.poses)
        out = []
        for sensor in self.sensors:
            sensor.update(self.state)
            depth = sensor.deformation.numpy()[0]
            status = sensor.status.numpy()[0]
            out.append(np.where(status & int(SensorTactile.Status.HIT | SensorTactile.Status.DEPTH_LIMIT), depth, 0))
        return out
