# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Optional torque-controlled Agile ONE SN index station for the interactive grand."""

import mujoco
import newton
import numpy as np
import warp as wp
from agile_practice import hand_model
from agile_score_policy import station_pose
from instruments import KEY_X, KEY_Z
from newton.sensors import SensorTactile
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


class IndexArm:
    """Fixed base, seven active arm joints and four active index joints with native fingertip geometry."""

    def __init__(self, xml, builder, voices):
        model, data, home, _, self.body, self.offset, _ = station_pose(xml, "piano")
        # Bend the elbow so the arm can reach behind the white key fronts without straightening.
        home[model.joint("right_shoulder_pitch_joint").qposadr] = -0.15
        home[model.joint("right_elbow_joint").qposadr] = 0.18
        home[model.joint("right_wrist_yaw_joint").qposadr] = 0.37
        data.qpos[:] = home
        mujoco.mj_kinematics(model, data)
        origin = data.xpos[self.body] + data.xmat[self.body].reshape(3, 3) @ self.offset
        home[:3] += np.array([KEY_X, voices[64 - 21].target[1], KEY_Z + 0.026]) - origin
        self.inertia = np.zeros((model.nv, model.nv))
        data.qpos[:] = home
        mujoco.mj_forward(model, data)
        self.orientation = data.xmat[self.body].reshape(3, 3).copy()
        self.model, self.data = model, data
        self.home, self.builder, self.xml = home.copy(), builder, xml
        _, arm, _, self.qids, _, skins = hand_model(xml, home, "piano", arm_only=True, active_index=True)
        self.start = len(builder.joint_q)
        self.limits = np.array(arm.joint_effort_limit)
        self.skins = [s + builder.shape_count for s in skins]
        tip = arm.shape_label.index("r_index_finger_tip_sensor_frame")
        self.tip = tip + builder.shape_count
        vertices = arm.shape_source[tip].vertices.reshape(-1, 3)
        hull = ConvexHull(vertices)
        faces = hull.simplices.copy()
        triangles = vertices[faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        back = (normals * hull.equations[:, :3]).sum(axis=1) < 0
        faces[back] = faces[back, ::-1]
        mesh = newton.Mesh(vertices, faces.ravel(), compute_inertia=False)
        mesh.build_sdf(target_voxel_size=0.0005, narrow_band_range=(-0.009, 0.009), margin=0.002)
        arm.shape_source[tip] = mesh
        arm.shape_flags[tip] |= int(newton.ShapeFlags.HYDROELASTIC)
        arm.shape_material_kh[tip] = 2.4e7
        # Intersect parallel sensing rays with the actual convex hull near the lowest vertex.
        geom = next(g for g in range(model.ngeom) if model.geom_bodyid[g] == self.body and model.geom_group[g] == 3)
        axes = data.geom_xmat[geom].reshape(3, 3)
        tip_world = data.xpos[self.body] + self.orientation @ self.offset
        xy = np.mgrid[-2:3, -2:3].reshape(2, -1).T * 0.0007
        origins = (np.column_stack((xy, np.zeros(25))) + tip_world - data.geom_xpos[geom]) @ axes
        normal = hull.equations[:, :3]
        slope = normal @ axes[2]
        low = slope < -1.0e-6
        heights = -(origins @ normal.T + hull.equations[:, 3])[:, low] / slope[low]
        self.points = origins + heights.max(axis=1)[:, None] * axes[2]
        self.normals = np.tile(-axes[2], (25, 1))
        builder.add_builder(arm)
        self.targets = np.array([[KEY_X + (0.043 if "#" in v.name else -0.017), *v.target[1:]] for v in voices])
        self.selected = 64 - 21
        self.aim = self.targets[self.selected].copy()
        self.aim[2] = KEY_Z + 0.026
        self.aim[0] = KEY_X
        self.jac = np.zeros((6, model.nv))
        self.rest = home[self.qids]
        self.previous = np.zeros(len(voices))
        self.pressing = False
        self.position = tip_world.copy()

    def attach(self, model, keys):
        self.sensor = SensorTactile(
            model,
            newton.CollisionPipeline(model, broad_phase="sap"),
            [self.tip],
            self.points.astype(np.float32),
            self.normals.astype(np.float32),
            counterpart_shapes=keys,
            max_depth=0.005,
        )
        self.effort = wp.zeros(len(self.limits), device=model.device)

    def update(self, state, requests):
        # MuJoCo supplies differential kinematics of the same native MJCF at the measured Newton pose.
        # The only write to the simulated robot is a bounded motor torque.
        model, data = self.model, self.data
        q = state.joint_q.numpy()[self.start :]
        v = state.joint_qd.numpy()[self.start :]
        data.qpos[self.qids] = q
        data.qvel[self.qids - 1] = v
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_fwdVelocity(model, data)
        rotation = data.xmat[self.body].reshape(3, 3)
        self.position = data.xpos[self.body] + rotation @ self.offset
        mujoco.mj_jac(model, data, self.jac[:3], self.jac[3:], self.position, self.body)
        jac = self.jac[:, self.qids - 1]
        velocity = jac @ v
        changing = np.flatnonzero((requests > 0) & (self.previous <= 0))
        self.previous[:] = requests
        if len(changing):
            self.selected = int(changing[-1])
            self.pressing = False
        surface = self.targets[self.selected]
        load = requests[self.selected]
        if not load:
            self.pressing = False
        # Clear the neighboring black keys before slewing. Descend only over the requested surface.
        if not self.pressing:
            if self.position[2] > KEY_Z + 0.016:
                self.aim[:2] = surface[:2]
            self.aim[2] = KEY_Z + 0.026
            if (
                load
                and np.linalg.norm(self.position[:2] - surface[:2]) < 0.0025
                and np.linalg.norm(velocity[:2]) < 0.10
            ):
                self.pressing = True
        if self.pressing:
            self.aim[:2] = surface[:2]
            self.aim[2] = surface[2] + 0.002
        delta = self.aim - self.position
        angle = Rotation.from_matrix(self.orientation @ rotation.T).as_rotvec()
        mujoco.mj_fullM(model, data, self.inertia)
        inertia = self.inertia[np.ix_(self.qids - 1, self.qids - 1)]
        weighted = np.linalg.solve(inertia, jac.T)
        inverse = weighted @ np.linalg.inv(jac @ weighted)
        # Operational space impedance. During a press the normal axis is force controlled.
        acceleration = np.clip(5000 * delta, -145, 145) - 125 * velocity[:3]
        if self.pressing:
            valid = self.sensor.status.numpy()[0] == 1
            depth = self.sensor.deformation.numpy()[0][valid].max(initial=0)
            mass = inverse[:, 2] @ inertia @ inverse[:, 2]
            acceleration[2] = (150 * delta[2] - 17 * velocity[2] - max(0.0, load - 900 * depth)) / mass
            # Brake as the measured finger approaches the rail instead of loading the hard stop.
            clearance = surface[2] - self.position[2]
            travel = 0.0032 if surface[2] > KEY_Z else 0.0072
            if clearance > 0.0:
                brake = 13000 * (clearance - travel) - 150 * velocity[2]
                acceleration[2] = max(acceleration[2], brake)
        desired = np.concatenate((acceleration, 1600 * angle - 70 * velocity[3:]))
        restore = 500 * (self.rest - q) - 43 * v
        qdd = restore + inverse @ (desired - jac @ restore)
        torque = data.qfrc_bias[self.qids - 1] + inertia @ qdd
        self.effort.assign(np.clip(torque, -self.limits, self.limits).astype(np.float32))
