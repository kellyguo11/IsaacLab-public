# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Step the Agile grand with MJWarp and read contact forces directly from its solved constraints."""

import mujoco_warp as mjw
import numpy as np
import warp as wp


@wp.kernel
def sum_contacts(
    count: wp.array[int],
    geoms: wp.array[wp.vec2i],
    frame: wp.array[wp.mat33],
    forces: wp.array[wp.spatial_vector],
    keys: wp.array[int],
    wires: wp.array[int],
    hammers: wp.array[int],
    skins: wp.array[int],
    key_count: int,
    loads: wp.array[float],
):
    c = wp.tid()
    if c < count[0]:
        a = geoms[c][0]
        b = geoms[c][1]
        f = forces[c]
        if skins[a] >= 0 and keys[b] >= 0:
            wp.atomic_add(loads, keys[b], f[0])
            wp.atomic_add(loads, 2 * key_count + skins[a], f[0])
        elif skins[b] >= 0 and keys[a] >= 0:
            wp.atomic_add(loads, keys[a], f[0])
            wp.atomic_add(loads, 2 * key_count + skins[b], f[0])
        world_z = wp.dot(wp.spatial_top(f), wp.vec3(frame[c][0, 2], frame[c][1, 2], frame[c][2, 2]))
        if wires[a] >= 0 and wires[a] == hammers[b]:
            wp.atomic_add(loads, key_count + wires[a], -world_z)
        elif wires[b] >= 0 and wires[b] == hammers[a]:
            wp.atomic_add(loads, key_count + wires[b], world_z)


@wp.kernel
def add_bias(inertia: wp.array2d[float], bias: wp.array2d[float], passive: wp.array2d[float], effort: wp.array[float]):
    j = wp.tid()
    effort[j] = inertia[0, j] + bias[0, j] - passive[0, j]


class GpuPiano:
    """Use MJWarp's current inertia, bias and contact constraints in the tracking loop."""

    def __init__(self, solver, grand, state, next_state, control, dt):
        device = solver.model.device
        model, data = solver.mjw_model, solver.mjw_data
        self.key_count = len(grand.to_key)
        self.applied = wp.zeros(2 * self.key_count + len(grand.skins), device=device)
        self.effort = wp.empty(grand.start, device=device)
        self.acceleration = wp.zeros((1, model.nv), device=device)
        self.robot_accel = self.acceleration.flatten()[: grand.start]
        self.inertia = wp.empty_like(self.acceleration)
        # Initialize GPU kinematics and inertia at the fitted opening pose before the first motor command.
        data.qpos.assign(state.joint_q.numpy()[None, :])
        mjw.forward(model, data)
        with wp.ScopedCapture(device=device) as capture:
            mjw.mul_m(model, data, self.inertia, self.acceleration)
            wp.launch(
                add_bias, grand.start, [self.inertia, data.qfrc_bias, data.qfrc_passive, self.effort], device=device
            )
        self.inverse_graph = capture.graph

        lookups = [
            grand.to_key,
            {wire: index for wire, (index, _) in grand.to_wire.items()},
            {hammer: index for index, hammer in grand.to_wire.values()},
            grand.skins,
        ]
        # These buffers must outlive both captured steps. CUDA graphs reuse their device addresses.
        self.tags = [
            wp.array([mapping.get(s, -1) for s in grand.shape], dtype=int, device=device) for mapping in lookups
        ]
        capacity = data.contact.geom.shape[0]
        self.contact_ids = wp.array(np.arange(capacity, dtype=np.int32), device=device)
        self.contact_force = wp.empty(capacity, dtype=wp.spatial_vector, device=device)
        self.overflow = solver.observables({solver.ObservableKind.OVERFLOW})
        self.steps = []
        for current, following in ((state, next_state), (next_state, state)):
            with wp.ScopedCapture(device=device) as capture:
                solver.step(current, following, control, None, dt, observables=self.overflow)
                mjw.contact_force(model, data, self.contact_ids, False, self.contact_force)
                self.applied.zero_()
                wp.launch(
                    sum_contacts,
                    capacity,
                    [
                        data.nacon,
                        data.contact.geom,
                        data.contact.frame,
                        self.contact_force,
                        *self.tags,
                        self.key_count,
                        self.applied,
                    ],
                    device=device,
                )
            self.steps.append(capture.graph)

    def inverse_dynamics(self, acceleration):
        self.robot_accel.assign(np.asarray(acceleration, dtype=np.float32))
        wp.capture_launch(self.inverse_graph)
        return self.effort.numpy()

    def step(self, tick):
        wp.capture_launch(self.steps[tick % 2])

    def loads(self):
        flags = self.overflow.overflow.numpy()
        if np.any(flags):
            raise RuntimeError(f"MJWarp grand exceeded solver capacity: {flags.tolist()}")
        return np.split(self.applied.numpy(), [self.key_count, 2 * self.key_count])
