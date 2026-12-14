# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play and record the open–stopped–open violin study with Newton MJWarp."""

import argparse
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import newton
import numpy as np
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from newton.examples import download_external_git_folder
from newton.sensors import SensorContact
from players import ARM_JOINTS, REVISION
from posture import string_offsets
from scipy.interpolate import PchipInterpolator
from scipy.io import wavfile
from scipy.spatial.transform import Rotation
from violin_scene import (
    AXES,
    BOW_AXIS,
    BOW_LENGTH,
    BRIDGE,
    CROWN,
    DURATION,
    HAIR_GAP,
    HZ,
    NORMAL,
    NUT,
    ORIGIN,
    STOP,
    Player,
    Y,
    scene,
    text,
    visual_violin,
    world,
)
from violin_string import RATE, ViolinString, radiate
from violin_touch import StringTouch
from wuji import REVISION as WUJI_REVISION

from isaaclab.app import launch_simulation
from isaaclab.sim import SimulationCfg, build_simulation_context


def trajectories(player, offset):
    """Solve sparse joint targets in advance. The acoustic engine has no access to this score."""
    rest = player.rest.copy()
    left = []
    for t, h in [(0, 0.009), (1.02, 0.009), (1.17, -0.0045), (2.07, -0.0045), (2.22, 0.009), (DURATION, 0.009)]:
        q = player.solve("left", world([NUT + STOP + offset, Y, h]), rest)
        left.append((t, q))
        rest = q
    right = []
    if player.bowed:
        cues = [
            (0, 0.046, 0.013),
            (0.20, 0.046, 0.013),
            (0.34, 0.048, 0.00136),
            *[(0.34 + 2.61 * u, 0.048 + 0.115 * u, 0.00136) for u in np.linspace(0, 1, 17)[1:]],
            (3.11, 0.165, 0.013),
            (DURATION, 0.165, 0.020),
        ]
    else:
        cues = [(0, -0.007, 0.013)]
        for t in (0.49, 1.48, 2.49):
            cues.extend(
                [
                    (t - 0.16, -0.007, 0.013),
                    (t - 0.07, -0.004, -0.003),
                    (t + 0.025, 0.005, -0.003),
                    (t + 0.075, 0.012, 0.004),
                    (t + 0.16, 0.012, 0.016),
                ]
            )
        cues.append((DURATION, 0.012, 0.016))
    rest = player.rest.copy()
    for t, y, h in cues:
        if player.bowed:
            target = np.array([BRIDGE - 0.044, Y, 0]) + y * BOW_AXIS + (h + HAIR_GAP) * NORMAL
        else:
            target = np.array([0, Y + y, h])
        q = player.solve("right", world(target), rest)
        right.append((t, q))
        rest = q
    return left, right


def add_bow(root, player):
    for servo in root.findall("actuator/position"):
        if servo.get("joint", "").startswith("right_finger"):
            # Retune the position loop under load with the original motor torque limits.
            servo.set("kp", str(8 * float(servo.get("kp"))))
            servo.set("kv", str(np.sqrt(8) * float(servo.get("kv"))))
    frog = player.grip
    stick, up = -player.slant, player.normal
    tip = frog + BOW_LENGTH * stick
    bow = ET.SubElement(
        root.find("worldbody"),
        "body",
        name="study_bow",
        pos=text(player.data.xpos[player.palm]),
        quat=text(Rotation.from_matrix(player.basis(player.palm)).as_quat(scalar_first=True)),
    )
    ET.SubElement(bow, "freejoint", name="bow_free")
    ET.SubElement(
        root.find("worldbody"),
        "geom",
        name="bow_study_floor",
        type="plane",
        pos="0 0 -.015",
        contype="4",
        conaffinity="0",
        size="0 0 .1",
        rgba=".24 .21 .18 1",
    )
    # Independent bow inertia about its own center of mass.
    frame = np.column_stack((np.cross(stick, up), stick, up))
    ET.SubElement(
        bow,
        "inertial",
        mass=".060",
        pos=text(frog + 0.22 * stick),
        diaginertia=".0023 .000004 .0023",
        quat=text(Rotation.from_matrix(frame).as_quat(scalar_first=True)),
    )
    for a, b, radius, color, contact in (
        (frog - 0.035 * stick, frog + 0.052 * stick, 0.007, ".08 .06 .05", "1"),
        (tip, tip - HAIR_GAP * up, 0.0045, ".48 .20 .06", "0"),
    ):
        ET.SubElement(
            bow,
            "geom",
            type="capsule",
            size=str(radius),
            fromto=text([*a, *b]),
            rgba=color + " 1",
            contype=contact,
            conaffinity="5" if contact == "1" else "4",
            condim="6",
            friction="1.0 .006 .0015",
            solref=".003 1",
        )
    for i in range(8):

        def stick_point(s):
            return frog + s * BOW_LENGTH * stick - 0.007 * np.sin(np.pi * s) * up

        ET.SubElement(
            bow,
            "geom",
            type="capsule",
            size=str(0.0042 - 0.0019 * i / 8),
            fromto=text([*stick_point(i / 8), *stick_point((i + 1) / 8)]),
            rgba=".31 .12 .045 1",
            contype="0",
            conaffinity="4",
        )
    quat = text(Rotation.from_matrix(frame).as_quat(scalar_first=True))
    ET.SubElement(
        bow,
        "geom",
        type="box",
        pos=text(frog - 0.006 * up),
        size=".006 .019 .010",
        quat=quat,
        rgba=".09 .08 .07 1",
        contype="1",
        conaffinity="5",
        condim="6",
        friction="1.0 .006 .0015",
        solref=".003 1",
    )
    ET.SubElement(
        bow,
        "geom",
        name="bow_hair",
        type="box",
        pos=text((frog + tip) / 2 - HAIR_GAP * up),
        size=".0035 .32 .00035",
        quat=quat,
        rgba=".85 .78 .60 1",
        contype="0",
        conaffinity="0",
    )


def measure(player):
    """Resolve unilateral contact at the registered skin and at the finite hair ribbon."""
    points = {}
    for side, (body, vertices) in player.caps.items():
        cap = (vertices @ player.basis(body).T + player.data.xpos[body] - ORIGIN) @ AXES
        # Evaluate the skin at the D string. Exclude vertices laterally outside its neighbourhood.
        distance = abs(cap[:, 1] - Y)
        cost = cap[:, 2] + 2 * np.maximum(0, distance - 0.00065)
        near = cost < cost.min() + 0.00045
        points[side] = cap[near].mean(axis=0)
    left = points["left"]
    indentation = max(0.0, -left[2])
    x = np.clip(left[0] - NUT, 0.005, 0.18)
    left_force = 51 * indentation * (1 / x + 1 / (BRIDGE - left[0])) + 750 * max(0.0, indentation - 0.00065)
    if abs(left[1] - Y) > 0.002:
        left_force = 0.0
    adjacent_gap = bow_skew = 0.0
    if player.bowed:
        basis = player.basis(player.bow)
        frog = (player.frog(player.bow) - basis @ player.normal * HAIR_GAP - ORIGIN) @ AXES
        axis = AXES.T @ basis @ player.slant
        crossing = abs(axis[1]) > 1e-6
        reach = (frog[1] - Y) / axis[1] if crossing else 0.0
        right = frog - axis * np.clip(reach, 0, BOW_LENGTH)
        neighbors = np.array(string_offsets(0))[[0, 2, 3]]
        crown_height = (Y**2 - neighbors**2) / (2 * CROWN)
        spans = np.clip((frog[1] - neighbors) / axis[1], 0, BOW_LENGTH) if crossing else np.zeros_like(neighbors)
        adjacent_gap = float(np.min(frog[2] - spans * axis[2] - crown_height - 0.00078))
        bow_skew = float(np.degrees(np.arcsin(np.clip(axis[0], -1, 1))))
        travel = frog @ BOW_AXIS
        meets_wire = crossing and 0 <= reach <= BOW_LENGTH and NUT < right[0] < BRIDGE
        force = 480 * max(0.0, 0.00078 - right[2]) if meets_wire else 0.0
    else:
        right = points["right"]
        travel = ((player.point("right") - ORIGIN) @ AXES)[1]
        force = 300 * max(0.0, -right[2]) if abs(right[1] - Y) < 0.0025 else 0.0
    return left, left_force, right, force, travel, adjacent_gap, bow_skew


def prepare_playback(policy, paths, player, builder, joints, source):
    """Use either demonstrated joint paths or the frozen actor's registered home pose."""
    if policy is None:
        paths = [PchipInterpolator([t for t, q in p], np.stack([q for t, q in p]), axis=0) for p in paths]

    def target(t):
        return paths[0](t) + paths[1](t) - player.rest

    if policy is None:
        initial = target(0)
    else:
        initial = player.rest.copy()
        policy.bind(player, source)
        initial[source] = policy.home([builder.joint_label[j] for j in joints])
    return initial, target


def simulate(sim, xml, player, paths, out, name, device, release_at=None, *, concert=None):
    dt = 1 / HZ
    builder = sim.backend_manager.builder
    builder.add_mjcf(str(xml), parse_sites=False, enable_self_collisions=True)
    joints = [j for j in range(builder.joint_count) if sum(builder.joint_dof_dim[j]) == 1]
    addresses = [builder.joint_q_start[j] for j in joints]
    dofs = [builder.joint_qd_start[j] for j in joints]
    source = [player.model.joint(builder.joint_label[j].split("/")[-1]).qposadr[0] for j in joints]
    policy = concert if paths is None else None
    initial, target = prepare_playback(policy, paths, player, builder, joints, source)
    for j, k in zip(joints, source, strict=True):
        builder.joint_q[builder.joint_q_start[j]] = float(initial[k])
        builder.joint_target_q[builder.joint_qd_start[j]] = float(initial[k])
    close_bias = np.zeros_like(initial)
    if player.bowed:
        joint = next(j for j, label in enumerate(builder.joint_label) if label.endswith("/bow_free"))
        bow_body = builder.joint_child[joint]
        bow_start = builder.joint_q_start[joint]
        mj_start = player.model.joint("bow_free").qposadr[0]
        player.fk(initial)
        reset_pose = np.r_[player.data.xpos[player.palm], Rotation.from_matrix(player.basis(player.palm)).as_quat()]
        builder.joint_q[bow_start : bow_start + 7] = reset_pose.tolist()
        if policy is None:
            close_bias = player.squeeze(initial)
        arm = [player.model.joint(f"right_{axis}_joint") for axis in ARM_JOINTS]
        arm_q = [j.qposadr[0] for j in arm]
        arm_dof = [j.dofadr[0] for j in arm]
        arm_limits = np.array([j.range for j in arm]).T
        draw_depth = 0.0
        sim.backend_manager.request_solver_observables(*SensorContact.solver_observable_kinds, owner=simulate)
    sim.reset()
    backend = sim.backend_manager.backend
    ctrl = backend.control
    positions = ctrl.joint_target_q.numpy()
    external = backend.state_0.body_f.numpy()
    tool_motion = []
    grip_load = []
    if player.bowed:
        handle_shapes = [
            i
            for i, b in enumerate(builder.shape_body)
            if b == bow_body and builder.shape_flags[i] & newton.ShapeFlags.COLLIDE_SHAPES
        ]
        hand_shapes = [
            i
            for i, label in enumerate(builder.shape_label)
            if "right_finger" in label and builder.shape_flags[i] & newton.ShapeFlags.COLLIDE_SHAPES
        ]
        grip_sensor = SensorContact(
            backend.model, sensing_shapes=handle_shapes, counterpart_shapes=hand_shapes, measure_total=False
        )
    touching_from_above = False
    efforts = ctrl.joint_f.numpy()
    wave = ViolinString()
    samples, poses, telemetry = [], [], []
    string_frames = []
    grip_clearance = []
    sample_positions = np.linspace(NUT, BRIDGE, 49)
    touch = StringTouch(player, device)
    maps = [[], []]
    previous_travel = None
    last_height = None
    seated = False
    duration = DURATION if concert is None else concert.duration
    training_actions, training_sensors = [], []
    for step in range(round(duration * HZ)):
        t = step * dt
        if concert is None:
            stop_load = np.interp(t, [1.02, 1.17, 2.07, 2.22], [0, 1.65, 1.65, 0], left=0, right=0)
            bow_load = 0.22 if 0.34 < t < 2.95 else 0.0
        elif policy is None:
            stop_load, bow_load = concert.loads(t)
        q = initial.copy()
        q[source] = backend.state_0.joint_q.numpy()[addresses]
        if player.bowed:
            pose = backend.state_0.body_q.numpy()[bow_body]
            q[mj_start : mj_start + 7] = pose[[0, 1, 2, 6, 3, 4, 5]]
        if not np.isfinite(q).all():
            raise RuntimeError(f"Newton returned an invalid joint pose at {t:.3f} s.")
        player.fk(q)
        left, lf, right, rf, travel, adjacent_gap, bow_skew = measure(player)
        if player.bowed:
            # A released bow can subsequently pass beneath the wire. Start contact only on a
            # crossing from the playing side, then retain it until the finite ribbon clears.
            if rf:
                touching_from_above = touching_from_above or (last_height is not None and last_height >= 0.00078)
                if not touching_from_above:
                    rf = 0.0
            else:
                touching_from_above = False
        speed = 0 if previous_travel is None else (travel - previous_travel) / dt
        previous_travel = travel
        depths = touch.read(player)
        for bank, depth in zip(maps, depths, strict=True):
            bank.append(depth)
        weights = depths[0]
        seated = lf > (0.72 if seated else 1.0) and weights.max() > (0.00001 if seated else 0.000025)
        stop = float(weights @ (touch.lanes[0] - NUT) / weights.sum()) if seated else 0.0
        if step % (HZ // 30) == 0:
            lateral = wave.displacement(sample_positions - NUT)
            # Linear small-deflection equilibrium on each side of the two contact points.
            bearing = NUT + stop
            along = np.clip(right[0], bearing + 0.001, BRIDGE - 0.001)
            height = max(-0.00065, min(0.0, left[2])) if seated else 0.0
            wire_stiffness = 51 * (1 / (along - bearing) + 1 / (BRIDGE - along))
            support_x = [NUT, along, BRIDGE]
            support_z = [0, -rf / wire_stiffness, 0]
            if seated:
                support_x.insert(1, bearing)
                support_z.insert(1, height)
            z = np.interp(sample_positions, support_x, support_z)
            string_frames.append(np.column_stack([sample_positions, Y + lateral, z]))
        block, friction = wave.block(dt, stop, BRIDGE - right[0], speed, rf, player.bowed)
        samples.extend(block)
        # Apply the string reactions to the stopping finger and to the independent bow or plucking finger.
        bias = np.empty(player.model.nv)
        mujoco.mj_rne(player.model, player.data, 0, bias)
        sensors = [lf, rf, travel, speed, grip_load[-1] if grip_load else 0.0]
        if policy is None:
            desired_q = target(t) + close_bias
        else:
            if step % (HZ // 200) == 0:
                observed = [*sensors[:-1], stop, sensors[-1]]
                if getattr(policy, "stop_gain", 0.0):
                    observed.extend([left[1] - Y, left[0] - NUT])
                action = policy.command(step // (HZ // 200), observed)
            stop_load, bow_load = action[-2:]
            desired_q = initial.copy()
            desired_q[source] = action[:-2]
        for side, p, f in (("left", left, [0, 0, lf]), ("right", right, NORMAL * rf - BOW_AXIS * friction)):
            body = player.palm if player.bowed and side == "right" else player.caps[side][0]
            jac = np.empty((3, player.model.nv))
            mujoco.mj_jac(player.model, player.data, jac, None, world(p), body)
            if player.bowed and side == "right":
                force = AXES @ f
                com = player.data.xipos[player.bow]
                external[bow_body] = np.r_[force, np.cross(world(p) - com, force)]
                backend.state_0.body_f.assign(external)
            else:
                bias += jac.T @ (AXES @ f)
            # A force feedforward seats the string under the compliant finger servos.
            if side == "left":
                bias -= jac.T @ (AXES[:, 2] * stop_load)
            if side == "right" and player.bowed:
                # Admittance on the arm: advance the wrist when measured bow pressure falls.
                # The command goes to the seven G1 motors. The hair and frog remain passive.
                drawing = bow_load > 0 and (release_at is None or t < release_at)
                rate = np.clip(0.04 * (bow_load - rf), -0.012, 0.012) if drawing else -0.04
                draw_depth = np.clip(draw_depth + dt * rate, 0.0, 0.008)
                arm_jac = jac[:, arm_dof]
                direction = np.linalg.solve(arm_jac @ arm_jac.T + 0.0001 * np.eye(3), AXES @ NORMAL)
                desired_q[arm_q] = np.clip(desired_q[arm_q] - draw_depth * (arm_jac.T @ direction), *arm_limits)
        last_height = right[2]
        efforts[dofs] = bias[source]
        ctrl.joint_f.assign(efforts)
        if player.bowed and release_at is not None and t >= release_at:
            desired_q[player.grip_axes] = 0.0
        positions[dofs] = desired_q[source]
        ctrl.joint_target_q.assign(positions)
        if concert is not None and step % (HZ // 200) == 0:
            training_actions.append(np.r_[desired_q[source], stop_load])
            training_sensors.append(sensors)
        if step % (HZ // 30) == 0:
            poses.append(q.copy())
            if player.bowed:
                grip_clearance.append(player.grip_clearances())
                tool_motion.append(
                    np.r_[
                        player.frog(player.bow),
                        player.frog(),
                        (Rotation.from_matrix(player.basis(player.palm).T @ player.basis(player.bow))).magnitude(),
                    ]
                )
        telemetry.append([t, *left, lf, stop, *right, rf, travel, speed, friction, adjacent_gap, bow_skew])
        sim.step(render=False)
        if player.bowed:
            grip_sensor.update(
                backend.state_0, backend.contacts, observables=sim.backend_manager.get_solver_observables()
            )
            grip_load.append(np.linalg.norm(grip_sensor.force_matrix.numpy(), axis=-1).sum())
    signal = radiate(np.array(samples), chamber_body=concert is not None)
    np.savez_compressed(
        out / (name + ".npz"),
        q=poses,
        telemetry=telemetry,
        bridge_N=samples,
        fingerboard_taxel_m=maps[0],
        excitation_taxel_m=maps[1],
        string_xyz_m=string_frames,
        grip_clearance_m=grip_clearance,
        bow_and_hand=tool_motion,
        hand_contact_N=grip_load,
        release_s=np.nan if release_at is None else release_at,
        fingerboard_x_m=touch.lanes[0] - NUT,
        excitation_x_m=touch.lanes[1] - NUT,
    )
    if concert is not None:
        np.savez_compressed(
            out / (name + "-actions.npz"),
            actions=np.asarray(training_actions, dtype=np.float32),
            sensors=np.asarray(training_sensors, dtype=np.float32),
            home=initial[source],
            joints=[builder.joint_label[j] for j in joints],
            rate=200,
        )
    wavfile.write(out / (name + ".wav"), RATE, signal.astype(np.float32))
    return np.array(poses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--technique", choices=("arco", "pizzicato", "both"), default="both")
    parser.add_argument(
        "--offset-mm", type=float, default=0, help="Displace the player's left-hand target toward the bridge."
    )
    parser.add_argument("--release-at", type=float, help="Open the bow hand at this simulation time (s).")
    parser.add_argument("--movie", action="store_true")
    parser.add_argument("--render-only", action="store_true", help="Photograph an existing trajectory.")
    args = parser.parse_args()
    if args.release_at is not None and (not np.isfinite(args.release_at) or not 0 <= args.release_at < DURATION):
        parser.error("--release-at must fall within the recorded study.")
    if not np.isfinite(args.offset_mm) or not 0.003 < STOP + args.offset_mm / 1000 < 0.104:
        parser.error("Requested stop is outside the sensed fingerboard.")
    args.output.mkdir(parents=True, exist_ok=True)
    g1 = download_external_git_folder(
        "https://github.com/google-deepmind/mujoco_menagerie.git", "unitree_g1", ref=REVISION
    )
    hand = download_external_git_folder(
        "https://github.com/wuji-technology/wuji-description.git", "hand", ref=WUJI_REVISION
    )
    wp.set_device(args.device)
    for name in ("pizzicato", "arco") if args.technique == "both" else [args.technique]:
        with tempfile.TemporaryDirectory() as tmp:
            tree, xml, posture = scene(Path(tmp), g1, hand, name == "arco")
            player = Player(mujoco.MjModel.from_xml_path(str(xml)), posture, name == "arco")
            if player.bowed:
                add_bow(tree.getroot(), player)
                tree.write(xml)
                player = Player(mujoco.MjModel.from_xml_path(str(xml)), posture, True)
            if args.render_only:
                poses = np.load(args.output / (name + ".npz"))["q"]
            else:
                paths = trajectories(player, args.offset_mm / 1000)
                cfg = SimulationCfg(
                    device=args.device,
                    dt=1 / HZ,
                    visualizer_cfgs=[],
                    physics=NewtonCfg(
                        solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=True, njmax=1536, nconmax=3072, iterations=12)
                    ),
                )
                with launch_simulation(cfg), build_simulation_context(sim_cfg=cfg) as sim:
                    poses = simulate(sim, xml, player, paths, args.output, name, args.device, args.release_at)
            if args.movie or args.render_only:
                from violin_review import movie

                root = tree.getroot()
                visual_violin(root)
                for geom in root.iter("geom"):
                    mesh = geom.get("mesh", "")
                    if "_finger" in mesh or "_palm" in mesh:
                        if geom.get("contype") == "1":
                            geom.set("group", "3")
                        rubber = "tip" in mesh
                        geom.set("rgba", ".10 .10 .105 1" if rubber else ".33 .32 .30 1")
                worldbody = root.find("worldbody")
                if not player.bowed:
                    ET.SubElement(
                        worldbody,
                        "geom",
                        type="plane",
                        size="0 0 .1",
                        rgba=".24 .21 .18 1",
                        contype="0",
                        conaffinity="0",
                    )
                ET.SubElement(
                    worldbody, "light", pos="1 1 2", dir="-1 -1 -1", diffuse=".5 .47 .43", specular=".22 .2 .18"
                )
                visual = root.find("visual")
                if visual is None:
                    visual = ET.SubElement(root, "visual")
                ET.SubElement(visual, "rgba", haze=".28 .27 .25 1")
                ET.SubElement(
                    root.find("asset"),
                    "texture",
                    type="skybox",
                    builtin="gradient",
                    rgb1=".37 .39 .41",
                    rgb2=".17 .16 .15",
                    width="256",
                    height="1536",
                )
                tree.write(xml)
                movie(xml, poses, args.output, name)
    if args.technique == "both" and (args.movie or args.render_only):
        from violin_review import join_movies

        join_movies(args.output)


if __name__ == "__main__":
    main()
