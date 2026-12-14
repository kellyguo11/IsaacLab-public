# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Perform Jingle Bells with a G1 chamber ensemble in Isaac Lab's Newton backend."""

import argparse
import hashlib
import json
import math
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import newton
import numpy as np
from capture import LiveSurfaces, prepare_surfaces
from controller import drum_finger_command
from film import ConcertFilm
from instruments import (
    KICK_KH,
    KICK_RADIUS,
    MALLET_RADIUS,
    PAD_HALF,
    PIANO_Y,
    add_drum,
    add_piano,
    dress_stage,
)
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.physics.newton_collision_cfg import NewtonCollisionPipelineCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg
from lutherie import QUARTET, add_kick, add_strings, grand_case, grand_pedals, quartet_stations
from newton.examples import download_external_git_folder
from newton.sensors import SensorContact, SensorTactile
from players import (
    MALLET_KH,
    PAD_KH,
    REVISION,
    TAXEL_WIDTH,
    add_drumstick,
    add_robot,
    place_drumstick,
    setup_holding_efforts,
)
from posture import FOOT_X, registration
from resonance import PHYSICS_HZ as HZ
from resonance import ModalContacts
from score import KICK, SNARE, arrangement, pedal_phrases
from tactile import index_taxels, instrument_skins, pick_skins, sole_skins

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.visualizers import VisualizerCfg, WindowCfg

CONTROL_HZ = 200


def filter_sole_contacts(builder, feet, treads, heel_rail):
    """Keep each working sole on its pedal and allow the pianist's heels to bear on the rail."""
    for foot, tread in zip(feet, treads, strict=True):
        allowed = {foot.tip, tread}
        if foot.role == "piano":
            allowed.add(heel_rail)
        for shape, flags in enumerate(builder.shape_flags):
            if shape not in allowed and flags & newton.ShapeFlags.COLLIDE_SHAPES:
                builder.add_shape_collision_filter_pair(foot.tip, shape)


def command_players(hands, time_s, forces, poses, target, release_s):
    """Send arm and ankle commands and record the free-stick tracking corrections."""
    trims = []
    for i, hand in enumerate(hands):
        command = hand.controller.command(time_s, forces[i], 1 / CONTROL_HZ)
        if i in (1, 2):
            if release_s is None or time_s < release_s:
                corrected = hand.aim_stick(command, poses[hand.wrist_body], poses[hand.tool], 1 / CONTROL_HZ)
            else:
                corrected = hand.withdraw(command, time_s - release_s)
            trims.append(corrected - command)
            command = corrected
        target[hand.joints] = command
    return trims


def mallet_feedback(pressure, reactions, drum_part):
    """Bound oblique-stroke pressure estimates by the felt reaction and include the core load."""
    if drum_part == "fills":
        return np.minimum(pressure, reactions[:, 0]) + reactions[:, 1]
    return pressure


def validate_recording(steps, arrays):
    """Save and render only completed, finite solver steps."""
    if not steps:
        raise RuntimeError("The simulation stopped before the first physics step.")
    if not all(np.isfinite(array).all() for array in arrays):
        raise RuntimeError("Non-finite simulated state or sensor output.")


def load_performance(args):
    """Decode the conductor score and choose the playback controller."""
    phrases = pedal_phrases(args.bpm) if args.pedals == "score" else [[], []]
    score_tempi = [{"score_s": 0.0, "bpm": args.bpm}]
    if args.midi:
        from performance_score import read_score, strike_parts, tempo_map

        notation, score_pedals, duration = read_score(args.midi)
        parts = strike_parts(notation, bowed=args.bowed_desks)
        score_tempi = tempo_map(args.midi)
        args.bpm = score_tempi[0]["bpm"]
        phrases = score_pedals if args.pedals == "score" else [[], []]
    else:
        parts, duration = arrangement(args.bpm, drum_part=args.drum_part)
    if args.midi and not args.policies and any(not part for part in parts):
        raise ValueError("The demonstration teacher needs at least one note per playing lane.")
    actors = None
    if args.policies:
        from free_players import load_players

        actors = load_players(args.policies, parts, duration, CONTROL_HZ, phrases)
    return parts, phrases, duration, score_tempi, actors


def register_players(builder, hands, parts, phrases, voices, actors):
    """Place each player and their free tools at the trained handover pose."""
    from wuji import wuji_axes

    for i, (hand, part) in enumerate(zip(hands, [*parts, *phrases], strict=True)):
        if actors and i >= len(parts):
            pedal = i - len(parts)
            if pedal in actors.ankles:
                joint = hand.joints[0]
                builder.joint_q[joint] = builder.joint_target_q[joint] = actors.ankles[pedal][0]
            continue
        if hasattr(actors, "bind"):
            actors.bind(i, hand, voices)
        up = actors.home(i, hand.names)[: len(hand.joints)] if actors else hand.prepare(part, voices)
        for idx, q in zip(hand.joints, up, strict=True):
            builder.joint_q[idx] = builder.joint_target_q[idx] = float(q)
    for hand in hands[1:3]:
        place_drumstick(builder, hand)
    if actors and "grasp" in actors.lanes[1]:
        _, opening = wuji_axes(builder, ["drums"])
        if hasattr(actors, "bind"):
            initial = np.concatenate([actors.lanes[i]["fraction"] * actors.lanes[i]["grasp"] for i in (1, 2)])
        else:
            initial = np.asarray(builder.joint_q)[opening] * (1.0 - float(actors.lanes[1]["opening"]))
        for j, q in zip(opening, initial, strict=True):
            builder.joint_q[j] = builder.joint_target_q[j] = float(q)


def describe_players(hands, parts, phrases, actors):
    roles = ("piano_right", "drums_left", "drums_right", "drums_foot", *QUARTET, "piano_sostenuto", "piano_sustain")
    if actors is None:
        return {role: hand.controller.to_dict() for role, hand in zip(roles, hands, strict=True)}
    records = {}
    for i, (role, hand) in enumerate(zip(roles, hands, strict=True)):
        commands = (
            {"strokes": [vars(s) for s in parts[i]]} if i < len(parts) else {"windows_s": phrases[i - len(parts)]}
        )
        records[role] = dict(joints=hand.names, **commands)
    return records


def command_policies(actors, hands, lane_count, tick, last_force, target, drum_axes, body_state, recent_forces):
    """Write learned joint targets and finger commands into the Newton control buffer."""
    if hasattr(actors, "observe_contacts"):
        actors.observe_contacts(tick, recent_forces, 1 / HZ)
    for i, hand in enumerate(hands[:lane_count]):
        command = actors.command(i, tick, last_force[i])
        target[hand.joints] = command[: len(hand.joints)]
        if i in (1, 2):
            target[drum_axes[(i - 1) * 20 : i * 20]] = command[len(hand.joints) :]
    for pedal, trajectory in actors.ankles.items():
        target[hands[lane_count + pedal].joints] = trajectory[tick]

    correction = np.zeros((2, 7))
    if hasattr(actors, "bind"):
        for side, hand in enumerate(hands[1:3]):
            q = target[hand.joints]
            tracked = hand.aim_stick(
                q,
                body_state[hand.wrist_body],
                body_state[hand.tool],
                1 / CONTROL_HZ,
                actors.stick_target(side + 1, tick),
            )
            correction[side] = tracked - q
            target[hand.joints] = tracked
    return correction


def prepare_recording(args, actors):
    """Record stable score and actor fingerprints at the start of each physical take."""
    args.output.mkdir(exist_ok=True, parents=True)
    if hasattr(actors, "actor_sha256"):
        inputs = dict(
            family=actors.family,
            actors=actors.actor_sha256,
            midi_sha256=hashlib.sha256(args.midi.read_bytes()).hexdigest(),
        )
        (args.output / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")


def perform(args):
    directory = args.robot_dir or download_external_git_folder(
        "https://github.com/google-deepmind/mujoco_menagerie.git", "unitree_g1", ref=REVISION
    )
    from wuji import REVISION as WUJI_REVISION
    from wuji import wuji_axes

    drum_hand_dir = args.wuji_dir or download_external_git_folder(
        "https://github.com/wuji-technology/wuji-description.git", "hand", ref=WUJI_REVISION
    )
    wuji_dir = drum_hand_dir if args.hand == "wuji" else None
    parts, phrases, duration, score_tempi, actors = load_performance(args)
    cfg = SimulationCfg(
        device=args.device,
        dt=1 / HZ,
        render_interval=HZ // 30,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                use_mujoco_contacts=False, iterations=20, ls_iterations=50, njmax=8192, nconmax=2048
            ),
            collision_cfg=NewtonCollisionPipelineCfg(broad_phase="sap", rigid_contact_max=8192),
        ),
    )
    cfg.visualizer_cfgs = VisualizerCfg(
        backend=NewtonGLBackendCfg(), headless=args.movie, window=WindowCfg(size=(1280, 720))
    )
    with launch_simulation(cfg, args), ExitStack() as stack:
        sim = SimulationContext(cfg)
        mgr = sim.backend_manager
        builder = mgr.builder
        builder.rigid_gap = 0.001
        drum_y = PIANO_Y - args.spacing
        piano_hand, sostenuto_foot, sustain_foot = add_robot(builder, directory, True, PIANO_Y, wuji_dir=wuji_dir)
        hands = [piano_hand, *add_robot(builder, directory, False, drum_y, wuji_dir=drum_hand_dir)]
        stations = quartet_stations(PIANO_Y, drum_y)
        for role, station in zip(QUARTET, stations, strict=True):
            hands += add_robot(builder, directory, True, station, role=role, wuji_dir=wuji_dir)
        hands += [sostenuto_foot, sustain_foot]
        for hand in hands[1:3]:
            add_drumstick(builder, hand)
        first_instrument_joint = builder.joint_count
        voices, keys = add_piano(builder)
        piano_treads = grand_pedals(builder, PIANO_Y)
        for name, x, dy, z, r, hand, family in (
            # Seated drummer frame. Forward is +x and the left hand is on +y.
            ("snare", 0.357, -0.035, 0.6152, 0.150, 2, "snare"),
            ("rack_tom", 0.517, 0.155, 0.759, 0.123, 1, "drum"),
            ("floor_tom", 0.490, -0.348, 0.5972, 0.155, 2, "drum"),
            ("hi_hat", 0.245, 0.365, 0.687, 0.150, 1, "hat"),
            ("ride", 0.520, -0.445, 0.6792, 0.182, 2, "ride"),
        ):
            voices.append(
                add_drum(
                    builder,
                    name,
                    (x, drum_y + dy, z),
                    r,
                    hands[hand].tip,
                    family,
                    bass_mount=(FOOT_X + 0.57, drum_y - 0.197),
                )
            )
        kick, kick_tread = add_kick(builder, drum_y)
        voices.append(kick)
        for idx, station in enumerate(stations):
            voices += add_strings(builder, idx, station, hands[4 + idx].tip)
        heel_rail, deck = dress_stage(builder, drum_y)
        casters = grand_case(builder, PIANO_Y)
        filter_sole_contacts(builder, (sostenuto_foot, sustain_foot, hands[3]), (*piano_treads, kick_tread), heel_rail)
        register_players(builder, hands, parts, phrases, voices, actors)
        mgr.request_solver_observables(*SensorContact.solver_observable_kinds, owner=perform)
        sim.set_camera_view(eye=(2.8, -1.7, 1.8), target=(0.10, 0.03, 0.78))
        meshes = prepare_surfaces(builder, voices, args.output if args.capture_stage else None)
        sim.reset()
        backend = mgr.backend
        # Points and outward normals are expressed in the contact surface's local frame.
        grid = np.arange(-1, 2) * TAXEL_WIDTH
        points, index_normals = index_taxels(hands[0], grid, PAD_HALF[2])
        skin = SensorTactile(
            backend.model,
            backend.collision_pipeline,
            [hands[0].tip],
            points,
            index_normals,
            counterpart_shapes=keys,
            max_depth=2 * PAD_HALF[2],
        )
        # Spherical mallets carry taxels on the striking hemisphere. Rotate the array
        # toward stage-down in the wrist's nominal pitched playing configuration.
        grid = np.arange(-2, 3) * 0.0034
        px, py = np.meshgrid(grid, grid)
        points = np.column_stack(
            (px.ravel(), py.ravel(), -np.sqrt(MALLET_RADIUS**2 - px.ravel() ** 2 - py.ravel() ** 2))
        )
        from scipy.spatial.transform import Rotation

        drum_skin = SensorTactile(
            backend.model,
            backend.collision_pipeline,
            [hands[1].tip, hands[2].tip],
            points,
            points / MALLET_RADIUS,
            counterpart_shapes=[v.receiver for v in voices[SNARE:KICK]],
            max_depth=0.012,
        )
        pitch = 0.0048
        ky, kz = np.meshgrid(np.arange(-2, 3) * pitch, np.arange(-2, 3) * pitch)
        points = np.column_stack((np.sqrt(KICK_RADIUS**2 - ky.ravel() ** 2 - kz.ravel() ** 2), ky.ravel(), kz.ravel()))
        beater_skin = SensorTactile(
            backend.model,
            backend.collision_pipeline,
            [voices[KICK].exciter],
            points,
            points / KICK_RADIUS,
            counterpart_shapes=[voices[KICK].receiver],
            max_depth=0.016,
        )
        cores = {hand.tip: hand.core for hand in [*hands[1:3], *hands[4:8]] if hasattr(hand, "core")}
        impacts = SensorContact(
            backend.model,
            sensing_shapes=[v.receiver for v in voices],
            counterpart_shapes=sorted({v.exciter for v in voices} | set(cores.values())),
            measure_total=False,
        )
        rows = np.array([impacts.sensing_indices.index(v.receiver) for v in voices])
        cols = np.array(
            [impacts.counterpart_indices[row].index(v.exciter) for row, v in zip(rows, voices, strict=True)]
        )
        core_voices = np.array([i for i, voice in enumerate(voices) if voice.exciter in cores])
        core_rows = rows[core_voices]
        core_cols = np.array(
            [
                impacts.counterpart_indices[row].index(cores[voice.exciter])
                for row, voice in zip(core_rows, (voices[i] for i in core_voices), strict=True)
            ]
        )
        drum_rows = rows[SNARE:KICK]
        drum_cols = np.array(
            [
                [
                    [impacts.counterpart_indices[row].index(shape) for shape in (hand.tip, hand.core)]
                    for hand in hands[1:3]
                ]
                for row in drum_rows
            ]
        )
        target = backend.control.joint_target_q.numpy()
        ticks = math.ceil(min(duration, args.seconds or duration) * HZ)
        heel_sensor = SensorContact(
            backend.model,
            sensing_shapes=[sostenuto_foot.tip, sustain_foot.tip],
            counterpart_shapes=[heel_rail],
            measure_total=False,
        )
        heel_rows = [heel_sensor.sensing_indices.index(foot.tip) for foot in (sostenuto_foot, sustain_foot)]
        support = SensorContact(
            backend.model, sensing_shapes=np.ravel(casters).tolist(), counterpart_shapes=[deck], measure_total=False
        )
        support_rows = [[support.sensing_indices.index(wheel) for wheel in pair] for pair in casters]
        support_load = np.zeros((ticks, len(casters)), dtype=np.float32)
        heel_load = np.zeros((ticks, 2), dtype=np.float32)
        forces = np.zeros((ticks, len(voices)))
        positions = np.zeros((ticks, len(voices), 3))
        transmitted = np.zeros_like(forces)
        surface_velocity = np.zeros_like(forces, dtype=np.float32)
        touch = np.zeros((ticks, 9))
        drum_touch = np.zeros((ticks, 2, 25), np.float32)
        drum_status = np.zeros((ticks, 2, 25), np.int32)
        drum_force = np.zeros((ticks, 2))
        drum_pressure = np.zeros((ticks, 2))
        head_load = np.zeros((ticks, 2, 2))
        hand_shapes = [
            [
                j
                for j, label in enumerate(builder.shape_label)
                if label.startswith("drums/")
                and f"/{hand.side}_" in label
                and ("_finger" in label or "_palm" in label)
                and builder.shape_flags[j] & newton.ShapeFlags.COLLIDE_SHAPES
            ]
            for hand in hands[1:3]
        ]
        grip_sensor = SensorContact(
            backend.model,
            sensing_bodies=[h.tool for h in hands[1:3]],
            counterpart_shapes=hand_shapes[0] + hand_shapes[1],
            measure_total=False,
        )
        grip_rows = np.array([grip_sensor.sensing_indices.index(h.tool) for h in hands[1:3]])
        grip_cols = np.array(
            [
                [grip_sensor.counterpart_indices[row].index(j) for j in shapes]
                for row, shapes in zip(grip_rows, hand_shapes, strict=True)
            ]
        )
        shaft_loads = np.zeros((ticks, 2))
        kick_touch = np.zeros((ticks, 25), np.float32)
        kick_status = np.zeros((ticks, 25), np.int32)
        kick_force = np.zeros(ticks)
        witnesses = instrument_skins(backend, hands, keys, voices, KICK, [*piano_treads, kick_tread], ticks)
        picks = pick_skins(backend, hands[4:8], [v.receiver for v in voices[KICK + 1 :]], ticks)
        soles = sole_skins(
            backend, [h.tip for h in (sostenuto_foot, sustain_foot, hands[3])], [*piano_treads, kick_tread], ticks
        )
        last_force = np.zeros(len(hands))
        interval_peak = np.zeros(len(hands))
        pedal_active = np.zeros((ticks, 2), dtype=bool)
        sostenuto_latch = np.zeros((ticks, 69), dtype=bool)
        normals = np.array([v.normal if v.normal is not None else np.eye(3)[v.axis] for v in voices])
        status = np.zeros(touch.shape, dtype=np.int32)
        commands, measured, action_state = [], [], []
        instrument_joints = [
            j
            for j, label in enumerate(builder.joint_label)
            if (j >= first_instrument_joint and sum(builder.joint_dof_dim[j]) == 1) or label.endswith("_motion")
        ]
        action_coords = np.asarray(builder.joint_q_start)[instrument_joints]
        digit = SensorContact(
            backend.model, sensing_shapes=[hands[0].tip], counterpart_shapes=keys, measure_total=False
        )
        normal_force = np.zeros(ticks)
        feedback_force = np.zeros(ticks)
        joint_ids = np.concatenate([h.joints for h in hands])
        index_force = 0
        prepare_recording(args, actors)
        film = None
        if args.movie:
            if not sim.visualizers:
                raise ValueError("Recording a movie requires the Newton visualizer.")
            film = ConcertFilm(args.output, stack.enter_context(TemporaryDirectory(dir=args.output)))
            stack.callback(film.close)
        modal = ModalContacts(backend, voices, builder)
        displays = [v for v in sim.visualizers if hasattr(v, "log_mesh")]
        live_surfaces = LiveSurfaces(builder, meshes, backend.model.device) if displays else None
        holding_efforts, finger_targets = setup_holding_efforts(
            builder, hands, target, modal.efforts, wuji_dir is not None
        )
        drum_finger_names, drum_axes = wuji_axes(builder, ["drums"])
        limits = np.asarray([builder.joint_limit_lower, builder.joint_limit_upper])[:, drum_axes]
        grip_targets = np.asarray(builder.joint_q)[drum_axes] + np.tile([0.16, 0, 0.18, 0.16], 10)
        grip_targets = np.clip(grip_targets, *limits)
        open_targets = np.clip(0, *limits)
        target[drum_axes] = grip_targets
        finger_targets.update(zip(drum_finger_names, grip_targets.tolist(), strict=True))
        state = backend.state_0.joint_q.numpy()
        dampers = np.zeros((ticks, modal.num_dampers), dtype=bool)
        key_open = np.zeros_like(dampers)
        port_q = state[modal.coords]
        joint_qd = backend.state_0.joint_qd.numpy()
        port_v = joint_qd[modal.dofs]
        max_modal_error = np.zeros(len(voices))
        player_surfaces = [
            (touch, feedback_force, (3, 3)),
            (drum_touch[:, 0], drum_force[:, 0], (5, 5)),
            (drum_touch[:, 1], drum_force[:, 1], (5, 5)),
            (kick_touch, kick_force, (5, 5)),
        ]
        player_surfaces += [(picks.depth[:, i], picks.force[:, i], (6, 12)) for i in range(4)]
        player_surfaces += [(soles.depth[:, i], soles.force[:, i], (5, 5)) for i in range(3)]
        instrument_surfaces = [
            (witnesses["key"], [v.name for v in voices[:SNARE]]),
            (witnesses["kit"], [v.name for v in voices[SNARE : SNARE + 3]]),
            (witnesses["kick_head"], [voices[KICK].name]),
            (witnesses["string"], [v.name for v in voices[KICK + 1 :]]),
            (witnesses["tread"], ["Sostenuto tread", "Sustain tread", "Kick tread"]),
            *((witnesses[v.name], [v.name]) for v in voices[SNARE + 3 : KICK]),
        ]
        string_start = KICK + 1
        held_bodies = [
            builder.joint_parent[builder.joint_child.index(builder.shape_body[v.receiver])]
            for v in voices[string_start::4]
        ]
        body_state = backend.state_0.body_q.numpy()
        fixture_frames = registration(builder.body_label, body_state)
        finger_names, finger_coords = wuji_axes(builder, fixture_frames if wuji_dir is not None else ["drums"])
        held_position_targets = target[finger_coords].copy()
        finger_positions = []
        held = body_state[held_bodies]
        case_rotation = Rotation.from_quat(held[:, 3:])
        local_source = case_rotation.inv().apply(np.asarray([v.source for v in voices[string_start::4]]) - held[:, :3])
        source_track = []
        camera_poses = []
        piano_bodies = [
            j
            for j, name in enumerate(builder.body_label)
            if name.startswith("piano/") and "/right_shoulder_pitch_link/" in name
        ]
        piano_poses = [body_state[piano_bodies]] if args.capture_stage else []
        wave_frames = []
        stick_poses = []
        stick_arm_trim = []
        stick_finger_commands = []
        stick_bodies = [h.tool for h in hands[1:3]] + [h.wrist_body for h in hands[1:3]]
        solver_failure = None
        for step in range(ticks):
            if not sim.is_running():
                break
            if step % (HZ // 30) == 0:
                stick_poses.append(body_state[stick_bodies].copy())
                source_track.append(held[:, :3] + case_rotation.apply(local_source))
                if args.capture_stage:
                    camera_poses.append(body_state)
            if step % (HZ // CONTROL_HZ) == 0:
                if finger_coords:
                    finger_positions.append(state[finger_coords])
                if actors:
                    tick = step // (HZ // CONTROL_HZ)
                    correction = command_policies(
                        actors,
                        hands,
                        len(parts),
                        tick,
                        last_force,
                        target,
                        drum_axes,
                        body_state,
                        forces[max(0, step - HZ // CONTROL_HZ) : step],
                    )
                    stick_arm_trim.append(correction)
                else:
                    stick_arm_trim.append(
                        command_players(hands, step / HZ, last_force, body_state, target, args.release_sticks_at)
                    )
                    target[drum_axes] = drum_finger_command(
                        step / HZ, args.release_sticks_at, grip_targets, open_targets
                    )
                stick_finger_commands.append(target[drum_axes].copy())
                interval_peak.fill(0)
                backend.control.joint_target_q.assign(target)
            modal.before_step(port_q, port_v, state, joint_qd)
            dampers[step] = modal.closed
            key_open[step] = modal.key_open
            pedal_active[step] = modal.pedal_down
            sostenuto_latch[step] = modal.latched
            sim.step(render=False)
            body_state = backend.state_0.body_q.numpy()
            if not np.isfinite(body_state).all() or np.min(np.linalg.norm(body_state[:, 3:], axis=1)) < 0.5:
                solver_failure = f"Newton returned an invalid body pose at {(step + 1) / HZ:.4f} s."
                break
            skin.update(backend.state_0)
            touch[step] = skin.deformation.numpy()[0]
            status[step] = skin.status.numpy()[0]
            valid = (status[step] & int(SensorTactile.Status.HIT | SensorTactile.Status.DEPTH_LIMIT)) != 0
            index_force = PAD_KH * TAXEL_WIDTH**2 * touch[step, valid].sum()
            feedback_force[step] = index_force
            grip_sensor.update(backend.state_0, backend.contacts, observables=mgr.get_solver_observables())
            shaft_loads[step] = np.linalg.norm(
                grip_sensor.force_matrix.numpy()[grip_rows[:, None], grip_cols], axis=-1
            ).sum(axis=1)
            drum_skin.update(backend.state_0)
            drum_touch[step] = drum_skin.deformation.numpy()
            drum_status[step] = drum_skin.status.numpy()
            mask = (drum_status[step] & int(SensorTactile.Status.HIT | SensorTactile.Status.DEPTH_LIMIT)) != 0
            drum_pressure[step] = MALLET_KH * 0.0034**2 * (drum_touch[step] * mask).sum(axis=1)
            beater_skin.update(backend.state_0)
            kick_touch[step] = beater_skin.deformation.numpy()[0]
            kick_status[step] = beater_skin.status.numpy()[0]
            mask = kick_status[step] & int(SensorTactile.Status.HIT | SensorTactile.Status.DEPTH_LIMIT) != 0
            kick_force[step] = KICK_KH * pitch**2 * kick_touch[step, mask].sum()
            pick_force = picks.read(backend.state_0, step)
            toe_force = soles.read(backend.state_0, step)
            impacts.update(backend.state_0, backend.contacts, observables=mgr.get_solver_observables())
            if not args.learning_rollout:
                for bank in witnesses.values():
                    bank.read(backend.state_0, step)
                digit.update(backend.state_0, backend.contacts, observables=mgr.get_solver_observables())
                normal_force[step] = digit.force_matrix.numpy()[0, :, 2].sum()
                heel_sensor.update(backend.state_0, backend.contacts, observables=mgr.get_solver_observables())
                heel_load[step] = np.abs(heel_sensor.force_matrix.numpy()[heel_rows, 0, 2])
                support.update(backend.state_0, backend.contacts, observables=mgr.get_solver_observables())
                support_load[step] = np.abs(support.force_matrix.numpy()[support_rows, 0, 2].sum(axis=1))
            matrix = impacts.force_matrix.numpy()
            head_load[step] = np.linalg.norm(matrix[drum_rows[:, None, None], drum_cols].sum(axis=0), axis=-1)
            drum_force[step] = mallet_feedback(drum_pressure[step], head_load[step], args.drum_part)
            interval_peak = np.maximum(
                interval_peak, [index_force, *drum_force[step], kick_force[step], *pick_force, *toe_force[:2]]
            )
            last_force = interval_peak.copy()
            xyz = impacts.position_matrix.numpy()
            held = body_state[held_bodies]
            case_rotation = Rotation.from_quat(held[:, 3:])
            normals[string_start:] = np.repeat(case_rotation.apply([0, 0, 1]), 4, axis=0)
            modal.gravity[string_start:] = 9.81 * normals[string_start:, 2]
            vertical = np.einsum("ij,ij->i", matrix[rows, cols], normals)
            positions[step] = xyz[rows, cols]
            # Each tool carries a sensing skin over a rigid core. Both transmit load to the playing surface.
            outer = np.abs(vertical[core_voices])
            core = np.einsum("ij,ij->i", matrix[core_rows, core_cols], normals[core_voices])
            weight = np.abs(core) / np.maximum(outer + np.abs(core), 1e-12)
            positions[step, core_voices] += weight[:, None] * (xyz[core_rows, core_cols] - positions[step, core_voices])
            vertical[core_voices] += core
            forces[step] = vertical
            commands.append(target[joint_ids].copy())
            state = backend.state_0.joint_q.numpy()
            port_q = state[modal.coords]
            joint_qd = backend.state_0.joint_qd.numpy()
            port_v = joint_qd[modal.dofs]
            surface_velocity[step] = port_v
            transmitted[step] = modal.after_step(vertical, positions[step], port_q)
            if args.capture_stage:
                wave_frames.append(modal.waves.surface.numpy())
                piano_poses.append(body_state[piano_bodies])
            modal_q = modal.displacement()
            max_modal_error = np.maximum(max_modal_error, np.abs(port_q - modal_q))
            action_state.append(state[action_coords])
            if displays and (step + 1) % (HZ // 30) == 0:
                live_surfaces.draw(displays, body_state, modal.q)
                sim.render()
            if film and (step + 1) % (HZ // 30) == 0:
                window = slice(max(0, step - HZ // 4 + 1), step + 1)
                panels = []
                for depth, load, shape in player_surfaces:
                    peak = window.start + np.argmax(load[window])
                    panels.append((depth[peak].reshape(shape), float(load[peak])))
                witnesses_in_shot = []
                for bank, group in instrument_surfaces:
                    time_index, channel = np.unravel_index(np.argmax(bank.force[window]), bank.force[window].shape)
                    row = window.start + time_index
                    witnesses_in_shot.append((group[channel], bank.depth[row, channel], bank.force[row, channel]))
                film.frame(
                    sim,
                    step / HZ,
                    60 / args.bpm,
                    drum_y,
                    panels,
                    modal.pedal_down,
                    modal.latched,
                    modal.closed,
                    state[modal.pedal_coords],
                    witnesses_in_shot,
                )
            measured.append(state[joint_ids])
        n = len(commands)
        pose_count = math.ceil(n / (HZ // 30))
        control_count = math.ceil(n / (HZ // CONTROL_HZ))
        validate_recording(
            n,
            (
                forces[:n],
                positions[:n],
                touch[:n],
                normal_force[:n],
                support_load[:n],
                action_state,
                measured,
                shaft_loads[:n],
                stick_poses[:pose_count],
                stick_finger_commands[:control_count],
                *(bank.force[:n] for bank in [*witnesses.values(), picks, soles]),
            ),
        )
        from acoustics import describe_pedals, describe_touch, pedal_comparison, render

        microphone_sources = {
            v.name: np.asarray(source_track[:pose_count])[:, i // 4] for i, v in enumerate(voices[string_start:])
        }
        if args.learning_rollout:
            # All dynamics, controller feedback, tool contacts and acoustic propagation still run at stage rates.
            # Only the display and diagnostic sensor recordings are omitted from the training return.
            report = render(
                args.output,
                voices,
                forces[:n],
                positions[:n],
                HZ,
                args.listener,
                parts,
                dampers[:n],
                surface_velocity[:n],
                moving_sources=microphone_sources,
            )
            report.update(
                solver_failure=solver_failure,
                completed_score=n >= math.ceil(duration * HZ),
                duration_s=n / HZ,
                listener_xyz_m=list(args.listener),
                tempo_bpm=args.bpm,
                tempo_map=score_tempi,
                score_file=args.midi.name,
                control_source="policy",
                policy_family=getattr(actors, "family", "legacy"),
                passive_witnesses_recorded=False,
            )
            (args.output / "performance.json").write_text(json.dumps(report, indent=2) + "\n")
            plan = dict(
                control_source="policy",
                fixture_frames=fixture_frames,
                hands=describe_players(hands, parts, phrases, actors),
            )
            (args.output / "controller.json").write_text(json.dumps(plan, indent=2) + "\n")
            np.savez_compressed(
                args.output / "telemetry.npz",
                dt=1 / HZ,
                pedal_down=pedal_active[:n],
                voices=[v.name for v in voices],
                stick_hand_contact_N=shaft_loads[:n],
                stick_and_wrist_xyzw=stick_poses[:pose_count],
                stick_grip_local_m=[h.grip for h in hands[1:3]],
            )
            return

        if camera_poses:
            from waves import SURFACE_HZ

            np.savez_compressed(
                args.output / "surface-motion.npz",
                fps=SURFACE_HZ,
                modes_m=np.concatenate(wave_frames),
                voices=[voices[i].name for i in modal.waves.visible_rows],
                orders=modal.waves.visible_columns,
            )
            np.savez_compressed(
                args.output / "body-poses.npz",
                world_xyzw=camera_poses[:pose_count],
                fps=30,
                piano_bodies=piano_bodies,
                piano_world_xyzw=piano_poses,
                piano_fps=HZ,
            )
        forces, positions, touch, status = forces[:n], positions[:n], touch[:n], status[:n]
        np.savez_compressed(
            args.output / "telemetry.npz",
            dt=1 / HZ,
            wuji_joints=finger_names,
            wuji_target_rad=held_position_targets,
            wuji_measured_rad=finger_positions[:control_count],
            wuji_rate_hz=CONTROL_HZ,
            **{k: v for name, bank in witnesses.items() for k, v in bank.telemetry(name, n).items()},
            **picks.telemetry("pick", n),
            **soles.telemetry("sole", n),
            pedal_down=pedal_active[:n],
            grand_caster_normal_N=support_load[:n],
            grand_caster_names=["treble", "bass", "tail"],
            heel_rail_normal_N=heel_load[:n],
            key_damper_lift=key_open[:n],
            sostenuto_latched=sostenuto_latch[:n],
            quartet_source_xyz_m=source_track[:pose_count],
            quartet_source_hz=30,
            force_N=forces,
            modal_excitation_N=transmitted[:n],
            surface_m_s=surface_velocity[:n],
            dampers_closed=dampers[:n],
            index_vertical_force_N=normal_force[:n],
            index_feedback_force_N=feedback_force[:n],
            instrument_q=action_state,
            instrument_joints=[backend.model.joint_label[j] for j in instrument_joints],
            contact_xyz_m=positions,
            deformation_m=touch,
            stick_arm_trim_rad=stick_arm_trim[:control_count],
            stick_finger_command_rad=stick_finger_commands[:control_count],
            stick_hand_contact_N=shaft_loads[:n],
            stick_and_wrist_xyzw=stick_poses[:pose_count],
            stick_grip_local_m=[h.grip for h in hands[1:3]],
            stick_pose_hz=30,
            stick_release_s=np.nan if args.release_sticks_at is None else args.release_sticks_at,
            mallet_deformation_m=drum_touch[:n],
            mallet_taxel_status=drum_status[:n],
            mallet_feedback_N=drum_force[:n],
            mallet_pressure_integral_N=drum_pressure[:n],
            mallet_felt_and_core_contact_N=head_load[:n],
            beater_feedback_N=kick_force[:n],
            beater_deformation_m=kick_touch[:n],
            beater_taxel_status=kick_status[:n],
            taxel_status=status,
            commanded_rad=commands,
            measured_rad=measured,
            joint_names=[f"{role}/{name}" for hand in hands for role in [hand.role] for name in hand.names],
            voices=[v.name for v in voices],
        )
        plan = dict(
            control_source="policy" if actors else "score controller",
            hand_model=args.hand,
            drum_part=args.drum_part,
            drummer_hand_model="wuji",
            drummer_hand_asset_revision=WUJI_REVISION,
            wuji_position_targets_rad=finger_targets,
            hand_asset_revision=WUJI_REVISION if wuji_dir is not None else REVISION,
            version=6,
            stick_release_s=args.release_sticks_at,
            stick_open_rad=dict(zip(("left", "right"), open_targets.reshape(2, 5, 4).tolist(), strict=True)),
            stick_tracking={
                h.side: dict(
                    grip_local_m=h.grip.tolist(),
                    tip_local_m=h.offset.tolist(),
                    shaft_direction=h.stick_axis.tolist(),
                    wrist_body=builder.body_label[h.wrist_body],
                )
                for h in hands[1:3]
            },
            holding_effort_Nm=holding_efforts,
            fixture_frames=fixture_frames,
            control_hz=CONTROL_HZ,
            duration_s=duration,
            asset_revision=REVISION,
            hands=describe_players(hands, parts, phrases, actors),
            setup_rad={
                builder.joint_label[j]: float(builder.joint_q[builder.joint_q_start[j]])
                for j, dims in enumerate(builder.joint_dof_dim)
                if sum(dims) and j < first_instrument_joint and not builder.joint_label[j].endswith("_motion")
            },
            strike_positions_m={v.name: v.target for v in voices},
            drum_fixture_y_m=drum_y,
        )
        (args.output / "controller.json").write_text(json.dumps(plan, indent=2) + "\n")
        report = render(
            args.output,
            voices,
            forces,
            positions,
            HZ,
            args.listener,
            parts,
            dampers[:n],
            surface_velocity[:n],
            moving_sources=microphone_sources,
        )
        resolved = int(SensorTactile.Status.HIT)
        describe_touch(
            report,
            np.column_stack((feedback_force[:n], drum_force[:n], kick_force[:n], picks.force[:n])),
            np.column_stack(
                (
                    (status == resolved).any(axis=1),
                    (drum_status[:n] == resolved).any(axis=2),
                    (kick_status[:n] == resolved).any(axis=1),
                    (picks.status[:n] == resolved).any(axis=2),
                )
            ),
            HZ,
        )
        report["piano_pedals"] = describe_pedals(
            pedal_active[:n], sostenuto_latch[:n], key_open[:n], soles.force[:n], HZ
        )
        report["pedal_listening_pairs"] = pedal_comparison(
            args.output,
            voices,
            forces,
            dampers[:n],
            key_open[:n],
            report["piano_pedals"],
            args.listener,
            HZ,
        )
        report["newton_taxels"] = {
            name: dict(
                count=int(bank.depth.shape[2]),
                peak_estimated_N=float(bank.force[:n, i].max()),
                resolved_steps=int((bank.status[:n, i] == resolved).any(axis=1).sum()),
                depth_limited=int(np.count_nonzero(bank.status[:n, i] & int(SensorTactile.Status.DEPTH_LIMIT))),
            )
            for bank, names in ((picks, QUARTET), (soles, ("sostenuto_toe", "sustain_toe", "drum_toe")))
            for i, name in enumerate(names)
        }
        for bank, names in instrument_surfaces:
            for i, name in enumerate(names):
                for event in report["attacks"]:
                    if event["voice"] == name:
                        at = round(event["time_s"] * HZ)
                        win = slice(max(0, at - round(0.08 * HZ)), min(n, at + round(0.07 * HZ)))
                        status_window = bank.status[win, i]
                        event["instrument_resolved_touch"] = bool(np.any(status_window == resolved))
                        event["instrument_depth_um"] = float(1e6 * bank.depth[win, i].max())
        report["instrument_skins"] = {
            name: dict(
                arrays=bank.force.shape[1],
                taxels_per_array=bank.depth.shape[-1],
                resolved_steps_per_surface=(bank.status[:n] == resolved).any(axis=2).sum(axis=0).tolist(),
                max_deformation_um=(1e6 * bank.depth[:n].max(axis=(0, 2))).tolist(),
            )
            for name, bank in witnesses.items()
        }
        if film:
            film.close()
            film.finish(report["audio_peak"])
        report.update(
            beater_depth_limited_samples=int(np.count_nonzero(kick_status[:n] & int(SensorTactile.Status.DEPTH_LIMIT))),
            peak_beater_tactile_N=float(kick_force[:n].max()),
            peak_mallet_tactile_N=drum_pressure[:n].max(axis=0).tolist(),
            peak_mallet_feedback_N=drum_force[:n].max(axis=0).tolist(),
            mallet_depth_limited_samples=(drum_status[:n] & int(SensorTactile.Status.DEPTH_LIMIT) != 0)
            .sum(axis=(0, 2))
            .tolist(),
            solver_failure=solver_failure,
            completed_score=n >= math.ceil(duration * HZ),
            duration_s=n / HZ,
            peak_surface_to_modes_mm=(max_modal_error * 1000).tolist(),
            listener_xyz_m=list(args.listener),
            policy_family=getattr(actors, "family", "legacy") if actors else None,
            station_spacing_m=args.spacing,
            tempo_bpm=args.bpm,
            tempo_map=score_tempi,
            score_file=args.midi.name if args.midi else "Jingle Bells",
            control_source="policy" if actors else "score controller",
            drum_part=args.drum_part,
            max_taxel_depth_mm=1000 * touch.max(),
            peak_index_vertical_force_N=float(normal_force[:n].max()),
            depth_limited_taxel_samples=int(np.count_nonzero(status & int(SensorTactile.Status.DEPTH_LIMIT))),
            peak_resolved_touch_N=float(
                (touch * (status == int(SensorTactile.Status.HIT))).sum(axis=1).max() * PAD_KH * TAXEL_WIDTH**2
            ),
        )
        (args.output / "performance.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "attacks"}, indent=2), flush=True)
        if solver_failure:
            raise RuntimeError(f"{solver_failure} Saved the preceding {n / HZ:.4f} s in {args.output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bowed-desks",
        action="store_true",
        help="Leave both violin stations silent for separately recorded bowed parts.",
    )
    parser.add_argument(
        "--learning-rollout",
        action="store_true",
        help="Write a compact policy-training return from the physical performance.",
    )
    parser.add_argument("--policies", type=Path, help="Directory of six trained score-conditioned actors.")
    parser.add_argument("--midi", type=Path, help="Play a multitrack MIDI ensemble score.")
    parser.add_argument("--robot-dir", type=Path, help="Local MuJoCo Menagerie unitree_g1 directory.")
    parser.add_argument("--output", type=Path, default=Path("logs/holiday-band"))
    parser.add_argument(
        "--capture-stage", action="store_true", help="Record Newton meshes and rigid poses for the studio render."
    )
    parser.add_argument("--movie", action="store_true", help="Record a synchronized MP4 with the video extra.")
    parser.add_argument(
        "--pedals",
        choices=("score", "up"),
        default="score",
        help="Play the scored piano pedals or keep both feet raised.",
    )
    parser.add_argument(
        "--drum-part",
        choices=("backbeat", "fills"),
        default="fills",
        help="Play hi-hat, snare and kick, or move across the kit for tom and ride fills.",
    )
    parser.add_argument("--release-sticks-at", type=float, help="Open both drum hands at this simulation time (s).")
    parser.add_argument("--bpm", type=float, default=112.0)
    parser.add_argument("--spacing", type=float, default=1.65, help="Distance between the pelvis fixtures in meters.")
    parser.add_argument("--listener", type=float, nargs=3, default=(2.3, 0, 1.3), metavar=("X", "Y", "Z"))
    parser.add_argument("--seconds", type=float, help="Record a shorter rehearsal.")
    parser.add_argument(
        "--hand",
        choices=("wuji", "stock"),
        default="wuji",
        help="Piano and quartet hand model. Both drumsticks use Wuji hands.",
    )
    parser.add_argument("--wuji-dir", type=Path, help="First-generation Wuji description's hand directory.")
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.learning_rollout and (not args.policies or args.movie or args.capture_stage):
        parser.error("A learning rollout requires score policies and headless recording")
    if args.bowed_desks and not args.policies:
        parser.error("--bowed-desks requires policy playback")
    if args.policies and (not args.midi or args.release_sticks_at is not None):
        parser.error("Policy playback requires --midi and exclusive control of the tool fingers.")
    if not 60 <= args.bpm <= 120 or not 1.5 <= args.spacing <= 3.0:
        parser.error("Use a tempo in [60, 120] BPM and a station spacing in [1.5, 3.0] m.")
    if args.release_sticks_at is not None and (not math.isfinite(args.release_sticks_at) or args.release_sticks_at < 0):
        parser.error("--release-sticks-at must be finite and nonnegative.")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be positive.")
    if not np.all(np.isfinite(args.listener)):
        parser.error("--listener coordinates must be finite.")
    if not args.device.startswith("cuda"):
        parser.error("Newton hydroelastic tactile sensing requires a CUDA device.")
    perform(args)
