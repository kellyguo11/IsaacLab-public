# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train Wuji finger targets by episodic policy search on freely falling handover tools."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import newton
import numpy as np
import warp as wp
from concert_bows import concert_instrument
from newton.examples import download_external_git_folder
from players import DRUM_HOME, REVISION, add_drumstick, add_robot, place_drumstick
from scipy.spatial.transform import Rotation
from wuji import REVISION as HAND_REVISION
from wuji import motor_names


def handover(kind, opening):
    robot = download_external_git_folder(
        "https://github.com/google-deepmind/mujoco_menagerie.git", "unitree_g1", ref=REVISION
    )
    cad = download_external_git_folder(
        "https://github.com/wuji-technology/wuji-description.git", "hand", ref=HAND_REVISION
    )
    b = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    side = "left" if kind == "stick-left" else "right"
    if kind == "bow":
        with TemporaryDirectory() as tmp:
            xml, player = concert_instrument(Path(tmp), robot, cad)
            b.add_mjcf(str(xml), parse_sites=False, enable_self_collisions=True)
        q = player.rest
        for j, label in enumerate(b.joint_label):
            if sum(b.joint_dof_dim[j]) == 1:
                k = player.model.joint(label.split("/")[-1]).qposadr[0]
                b.joint_q[b.joint_q_start[j]] = b.joint_target_q[b.joint_qd_start[j]] = float(q[k])
        tool = next(i for i, n in enumerate(b.body_label) if n.endswith("/study_bow"))
        palm = next(i for i, n in enumerate(b.body_label) if n.endswith("/right_palm_link"))
        free = b.joint_q_start[b.joint_child.index(tool)]
        b.joint_q[free : free + 7] = [
            *player.data.xpos[player.palm],
            *Rotation.from_matrix(player.basis(player.palm)).as_quat(),
        ]
        local = player.grip
    else:
        hands = add_robot(b, robot, False, 0.0, wuji_dir=cad)
        hand = next(h for h in hands[:2] if h.side == side)
        for j, angle in zip(hand.joints, DRUM_HOME[side], strict=True):
            b.joint_q[j] = b.joint_target_q[j] = angle
        add_drumstick(b, hand)
        place_drumstick(b, hand)
        tool, palm, local = hand.tool, hand.wrist_body, hand.grip
        free = b.joint_q_start[b.joint_child.index(tool)]
    joints = {n.split("/")[-1]: j for j, n in enumerate(b.joint_label)}
    axes = [joints[n] for n in motor_names(side)]
    coords = np.array([b.joint_q_start[j] for j in axes])
    fingers = np.array([b.joint_qd_start[j] for j in axes])
    closed = np.asarray(b.joint_q)[coords].copy()
    # The CAD handover aligns the independent tool with the palm. All twenty
    # digit joints start at the selected opening. The tool is free under gravity.
    for j, angle in zip(coords, closed, strict=True):
        b.joint_q[j] = float(angle * (1 - opening))
    return b, tool, palm, local, free, fingers, closed


class Handover:
    def __init__(self, kind, count, opening):
        env, self.tool, self.palm, self.local, self.free, self.axes, self.closed = handover(kind, opening)
        b = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        b.replicate(env, count)
        self.count = count
        self.model = b.finalize()
        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            use_mujoco_contacts=True,
            integrator="implicitfast",
            iterations=32,
            impratio=120,
            cone="elliptic",
            njmax=2048,
            nconmax=2048,
        )
        self.state = self.model.state()
        self.ctrl = self.model.control()
        self.start = self.model.joint_q.numpy().reshape(count, -1)
        self.drives = self.ctrl.joint_target_q.numpy().reshape(count, -1)
        self.bounds = np.asarray([env.joint_limit_lower, env.joint_limit_upper])[:, self.axes]
        # The Newton solver updates its reduced-coordinate state in place.
        self.solver.step(self.state, self.state, self.ctrl, None, 1 / 600)
        with wp.ScopedCapture() as capture:
            for _ in range(6):
                self.solver.step(self.state, self.state, self.ctrl, None, 1 / 600)
        self.graph = capture.graph

    def rollout(self, commands, offset):
        self.solver.reset(self.state)
        q = self.start.copy()
        q[:, self.free : self.free + 3] += offset
        self.state.joint_q.assign(q.ravel())
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        drives = self.drives.copy()
        drives[:, self.axes] = np.clip(commands, *self.bounds)
        self.ctrl.joint_target_q.assign(drives.ravel())
        tail = []
        for frame in range(70):
            wp.capture_launch(self.graph)
            if frame >= 39 and frame % 5 == 4:
                bodies = self.state.body_q.numpy().reshape(self.count, -1, 7)
                obj, hand = bodies[:, self.tool], bodies[:, self.palm]
                rot = Rotation.from_quat(obj[:, 3:])
                palm = Rotation.from_quat(hand[:, 3:])
                gap = np.linalg.norm(obj[:, :3] + rot.apply(self.local) - hand[:, :3] - palm.apply(self.local), axis=1)
                angle = (rot.inv() * palm).magnitude()
                tail.append((gap, angle))
        gap, angle = np.max(tail, axis=0)
        return gap, angle


def train(kind, output, count, generations, seed, opening):
    rng = np.random.default_rng(seed)
    env = Handover(kind, count, opening)
    mean = env.closed.copy()
    spread = np.full(20, 0.22)
    history = []
    candidates = []
    for _ in range(generations):
        commands = np.clip(rng.normal(mean, spread, (count, 20)), *env.bounds)
        commands[0] = mean
        gap, angle = env.rollout(commands, rng.uniform(-0.001, 0.001, (count, 3)))
        reward = -gap - 0.025 * angle
        elite = commands[np.argsort(reward)[-max(2, count // 4) :]]
        mean = elite.mean(axis=0)
        spread = np.maximum(0.035, elite.std(axis=0))
        history.append(float(np.max(reward)))
        candidates.append(commands[np.argmax(reward)].copy())
    # Rank candidates on common perturbations before using independent evaluation offsets.
    pool = np.stack(([mean] + [candidates[i] for i in np.argsort(history)[::-1]] * count)[:count])
    scores = []
    for _ in range(5):
        gap, angle = env.rollout(pool, np.broadcast_to(rng.uniform(-0.002, 0.002, 3), (count, 3)))
        scores.append(-gap - 0.025 * angle)
    mean = pool[np.argmax(np.mean(scores, axis=0))]
    offset = rng.uniform(-0.002, 0.002, (count, 3))
    gap, angle = env.rollout(np.tile(mean, (count, 1)), offset)
    open_gap, open_angle = env.rollout(np.zeros((count, 20)), offset)

    def metrics(g, a):
        return dict(
            retained=int(np.sum((g < 0.025) & (a < 0.40))),
            worlds=count,
            median_worst_gap_mm=float(np.median(g) * 1000),
            median_worst_angle_deg=float(np.rad2deg(np.median(a))),
        )

    output.mkdir(exist_ok=True, parents=True)
    result = dict(
        kind=kind,
        opening_fraction=opening,
        seed=seed,
        finger_rad=mean.tolist(),
        generations=generations,
        return_history=history,
        learned=metrics(gap, angle),
        open_control=metrics(open_gap, open_angle),
    )
    (output / (kind + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("learned", "open_control")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("bow", "stick-left", "stick-right"))
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--generations", type=int, default=6)
    parser.add_argument(
        "--opening",
        type=float,
        default=1.0,
        help="Initial fractional finger opening from the CAD handover configuration.",
    )
    parser.add_argument("--seed", type=int, default=317)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.worlds < 2 or args.generations < 1 or not 0 <= args.opening <= 1:
        parser.error("Use at least two worlds, one generation and an opening between zero and one.")
    train(args.kind, args.output, args.worlds, args.generations, args.seed, args.opening)
