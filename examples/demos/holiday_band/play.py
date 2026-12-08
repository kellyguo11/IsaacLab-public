# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Perform Jingle Bells with two instrumented G1 humanoids in Isaac Lab's Newton backend."""

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from film import ConcertFilm
from instruments import PAD_HALF, PIANO_Y, add_drum, add_piano, dress_stage
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.physics.newton_collision_cfg import NewtonCollisionPipelineCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg
from newton.examples import download_external_git_folder
from newton.sensors import SensorContact, SensorTactile
from players import PAD_KH, REVISION, TAXEL_WIDTH, add_robot
from resonance import PHYSICS_HZ as HZ
from resonance import ModalContacts
from score import arrangement

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.visualizers import VisualizerCfg, WindowCfg

CONTROL_HZ = 200


def perform(args):
    directory = args.robot_dir or download_external_git_folder(
        "https://github.com/google-deepmind/mujoco_menagerie.git", "unitree_g1", ref=REVISION
    )
    parts, duration = arrangement(args.bpm)
    cfg = SimulationCfg(
        device=args.device,
        dt=1 / HZ,
        render_interval=HZ // 30,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                use_mujoco_contacts=False, iterations=20, ls_iterations=50, njmax=2048, nconmax=1024
            ),
            collision_cfg=NewtonCollisionPipelineCfg(broad_phase="sap", rigid_contact_max=1024),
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
        hands = add_robot(builder, directory, True, PIANO_Y) + add_robot(builder, directory, False, drum_y)
        first_instrument_joint = builder.joint_count
        voices, keys = add_piano(builder)
        for side, hand, radius in zip([1, -1], hands[1:], [0.142, 0.104], strict=True):
            voices.append(add_drum(builder, drum_y, side, radius, hand.tip))
        dress_stage(builder, drum_y)
        for hand, part in zip(hands, parts, strict=True):
            up = hand.prepare(part, voices)
            for idx, q in zip(hand.joints, up, strict=True):
                builder.joint_q[idx] = builder.joint_target_q[idx] = float(q)
        mgr.request_solver_observables(*SensorContact.solver_observable_kinds, owner=perform)
        sim.set_camera_view(eye=(2.8, -1.7, 1.8), target=(0.10, 0.03, 0.78))
        sim.reset()
        backend = mgr.backend
        # Points and outward normals are expressed in the pad's local frame.
        grid = np.arange(-1, 2) * TAXEL_WIDTH
        points = np.array([(x, y, -PAD_HALF[2]) for x in grid for y in grid])
        skin = SensorTactile(
            backend.model,
            backend.collision_pipeline,
            [hands[0].tip],
            points,
            np.tile([0, 0, -1], (len(points), 1)),
            counterpart_shapes=keys,
            max_depth=2 * PAD_HALF[2],
        )
        impacts = SensorContact(
            backend.model,
            sensing_shapes=[v.receiver for v in voices],
            counterpart_shapes=[v.exciter for v in voices],
            measure_total=False,
        )
        rows = np.array([impacts.sensing_indices.index(v.receiver) for v in voices])
        cols = np.array(
            [impacts.counterpart_indices[row].index(v.exciter) for row, v in zip(rows, voices, strict=True)]
        )
        target = backend.control.joint_target_q.numpy()
        ticks = math.ceil(min(duration, args.seconds or duration) * HZ)
        forces = np.zeros((ticks, len(voices)))
        positions = np.zeros((ticks, len(voices), 3))
        touch = np.zeros((ticks, len(points)))
        status = np.zeros(touch.shape, dtype=np.int32)
        commands, measured, action_state = [], [], []
        instrument_joints = range(first_instrument_joint, builder.joint_count)
        action_coords = np.asarray(builder.joint_q_start)[instrument_joints]
        digit = SensorContact(
            backend.model, sensing_shapes=[hands[0].tip], counterpart_shapes=keys, measure_total=False
        )
        normal_force = np.zeros(ticks)
        feedback_force = np.zeros(ticks)
        joint_ids = np.concatenate([h.joints for h in hands])
        index_force = 0
        args.output.mkdir(exist_ok=True, parents=True)
        film = None
        if args.movie:
            if not sim.visualizers:
                raise ValueError("Recording a movie requires the Newton visualizer.")
            film = ConcertFilm(args.output, stack.enter_context(TemporaryDirectory(dir=args.output)))
            stack.callback(film.close)
        modal = ModalContacts(backend, voices, builder)
        port_q = backend.state_0.joint_q.numpy()[modal.coords]
        port_v = backend.state_0.joint_qd.numpy()[modal.dofs]
        max_modal_error = np.zeros(len(voices))
        for step in range(ticks):
            if not sim.is_running():
                break
            if step % (HZ // CONTROL_HZ) == 0:
                for i, hand in enumerate(hands):
                    target[hand.joints] = hand.controller.command(
                        step / HZ, index_force if i == 0 else 0, 1 / CONTROL_HZ
                    )
                backend.control.joint_target_q.assign(target)
            modal.before_step(port_q, port_v)
            sim.step(render=(step + 1) % (HZ // 30) == 0)
            skin.update(backend.state_0)
            touch[step] = skin.deformation.numpy()[0]
            status[step] = skin.status.numpy()[0]
            valid = (status[step] & int(SensorTactile.Status.HIT | SensorTactile.Status.DEPTH_LIMIT)) != 0
            index_force = PAD_KH * TAXEL_WIDTH**2 * touch[step, valid].sum()
            feedback_force[step] = index_force
            digit.update(backend.state_0, backend.contacts, observables=mgr.get_solver_observables())
            normal_force[step] = digit.force_matrix.numpy()[0, :, 2].sum()
            impacts.update(backend.state_0, backend.contacts, observables=mgr.get_solver_observables())
            vertical = impacts.force_matrix.numpy()[rows, cols, 2]
            forces[step] = vertical
            positions[step] = impacts.position_matrix.numpy()[rows, cols]
            modal.after_step(vertical, positions[step], voices)
            if film and step % (HZ // 30) == 0:
                film.frame(sim, step / HZ, 60 / args.bpm, drum_y)
            commands.append(target[joint_ids].copy())
            state = backend.state_0.joint_q.numpy()
            port_q = state[modal.coords]
            port_v = backend.state_0.joint_qd.numpy()[modal.dofs]
            modal_q = np.array([m.drive @ m.q for m in modal.modes])
            max_modal_error = np.maximum(max_modal_error, np.abs(port_q - modal_q))
            action_state.append(state[action_coords])
            measured.append(state[joint_ids])
        n = len(commands)
        if n == 0:
            raise RuntimeError("The simulation stopped before the first physics step.")
        forces, positions, touch, status = forces[:n], positions[:n], touch[:n], status[:n]
        if not all(np.isfinite(a).all() for a in (forces, positions, touch, normal_force, action_state, measured)):
            raise RuntimeError("Non-finite simulated state or sensor output.")
        np.savez_compressed(
            args.output / "telemetry.npz",
            dt=1 / HZ,
            force_N=forces,
            index_vertical_force_N=normal_force[:n],
            index_feedback_force_N=feedback_force[:n],
            instrument_q=action_state,
            instrument_joints=[backend.model.joint_label[j] for j in instrument_joints],
            contact_xyz_m=positions,
            deformation_m=touch,
            taxel_status=status,
            commanded_rad=commands,
            measured_rad=measured,
            joint_names=[
                f"{role}/{name}"
                for role, hand in zip(("piano", "drums", "drums"), hands, strict=True)
                for name in hand.names
            ],
            voices=[v.name for v in voices],
        )
        plan = dict(
            control_hz=CONTROL_HZ,
            duration_s=duration,
            asset_revision=REVISION,
            hands={
                role: hand.controller.to_dict()
                for role, hand in zip(("piano_right", "drums_left", "drums_right"), hands, strict=True)
            },
            setup_rad={
                builder.joint_label[j]: float(builder.joint_q[builder.joint_q_start[j]])
                for j, dims in enumerate(builder.joint_dof_dim)
                if sum(dims) and j < instrument_joints[0]
            },
            strike_positions_m={v.name: v.target for v in voices},
            drum_fixture_y_m=drum_y,
        )
        (args.output / "controller.json").write_text(json.dumps(plan, indent=2) + "\n")
        from acoustics import render

        report = render(args.output, voices, forces, positions, HZ, args.listener, parts)
        if film:
            film.close()
            film.finish()
        report.update(
            completed_score=n >= math.ceil(duration * HZ),
            duration_s=n / HZ,
            peak_modal_position_error_mm=(max_modal_error * 1000).tolist(),
            listener_xyz_m=list(args.listener),
            station_spacing_m=args.spacing,
            tempo_bpm=args.bpm,
            max_taxel_depth_mm=1000 * touch.max(),
            peak_index_vertical_force_N=float(normal_force[:n].max()),
            depth_limited_taxel_samples=int(np.count_nonzero(status & int(SensorTactile.Status.DEPTH_LIMIT))),
            peak_resolved_touch_N=float(
                (touch * (status == int(SensorTactile.Status.HIT))).sum(axis=1).max() * PAD_KH * TAXEL_WIDTH**2
            ),
        )
        (args.output / "performance.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "attacks"}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-dir", type=Path, help="Local MuJoCo Menagerie unitree_g1 directory.")
    parser.add_argument("--output", type=Path, default=Path("logs/holiday-band"))
    parser.add_argument("--movie", action="store_true", help="Record a synchronized MP4 with the video extra.")
    parser.add_argument("--bpm", type=float, default=112.0)
    parser.add_argument("--spacing", type=float, default=1.1, help="Distance between the pelvis fixtures in meters.")
    parser.add_argument("--listener", type=float, nargs=3, default=(2.3, 0, 1.3), metavar=("X", "Y", "Z"))
    parser.add_argument("--seconds", type=float, help="Record a shorter rehearsal.")
    add_launcher_args(parser)
    args = parser.parse_args()
    if not 60 <= args.bpm <= 120 or not 0.8 <= args.spacing <= 3.0:
        parser.error("Use a tempo in [60, 120] BPM and a station spacing in [0.8, 3.0] m.")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be positive.")
    if not np.all(np.isfinite(args.listener)):
        parser.error("--listener coordinates must be finite.")
    if not args.device.startswith("cuda"):
        parser.error("Newton hydroelastic tactile sensing requires a CUDA device.")
    perform(args)
