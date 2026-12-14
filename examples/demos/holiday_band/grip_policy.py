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
from players import ARM_JOINTS, DRUM_HOME, REVISION, add_drumstick, add_robot, place_drumstick
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from wuji import REVISION as HAND_REVISION
from wuji import motor_names


def handover(kind, opening, stage_contacts=False):
    robot = download_external_git_folder(
        "https://github.com/google-deepmind/mujoco_menagerie.git", "unitree_g1", ref=REVISION
    )
    cad = download_external_git_folder(
        "https://github.com/wuji-technology/wuji-description.git", "hand", ref=HAND_REVISION
    )
    b = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    if stage_contacts:
        b.rigid_gap = 0.001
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


def sample_bow_grasps(count, rng):
    """Generate opposing fingertip contacts from the handle CAD and the manufacturer's joint limits."""
    robot = download_external_git_folder(
        "https://github.com/google-deepmind/mujoco_menagerie.git", "unitree_g1", ref=REVISION
    )
    cad = download_external_git_folder(
        "https://github.com/wuji-technology/wuji-description.git", "hand", ref=HAND_REVISION
    )
    with TemporaryDirectory() as tmp:
        _, player = concert_instrument(Path(tmp), robot, cad)
    q = player.rest.copy()
    q[player.grip_axes] = 0
    player.fk(q)
    frame = player.basis(player.palm) @ np.column_stack(
        (np.cross(-player.slant, player.normal), -player.slant, player.normal)
    )
    origin = player.frog().copy()
    bounds = np.array([player.model.joint(n).range for n in motor_names("right")]).reshape(5, 4, 2)
    candidates = []
    for _ in range(count):
        fingers = []
        angle = rng.uniform(-np.pi, np.pi)
        along = rng.permutation(np.linspace(-0.032, 0.044, 4))
        for digit, (body, points) in enumerate(player.bow_fingers):
            ids = player.grip_axes[4 * digit : 4 * digit + 4]
            lo, hi = bounds[digit].T
            radi = angle + (0 if digit == 0 else np.pi + rng.uniform(-0.8, 0.8))
            target = np.array(
                [
                    0.011 * np.cos(radi),
                    rng.uniform(-0.012, 0.012) if digit == 0 else along[digit - 1],
                    0.011 * np.sin(radi),
                ]
            )
            center = points.mean(axis=0)

            def error(x):
                q[ids] = x
                player.fk(q)
                point = (player.data.xpos[body] + player.basis(body) @ center - origin) @ frame
                return np.r_[point - target, 0.0003 * (x - (hi + lo) / 2)]

            x = least_squares(error, rng.uniform(lo, hi), bounds=(lo, hi), max_nfev=45).x
            fingers.extend(x)
        candidates.append(fingers)
    return np.array(candidates)


class Handover:
    def __init__(self, kind, count, opening, stage_contacts=False, moving=False):
        env, self.tool, self.palm, self.local, self.free, self.axes, self.closed = handover(
            kind, opening, stage_contacts
        )
        b = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        b.replicate(env, count)
        coord_by_dof = {
            env.joint_qd_start[j]: env.joint_q_start[j]
            for j in range(env.joint_count)
            if sum(env.joint_dof_dim[j]) == 1
        }
        self.coords = [coord_by_dof[a] for a in self.axes]
        side = "left" if kind == "stick-left" else "right"
        joints = {name.rsplit("/", 1)[-1]: j for j, name in enumerate(env.joint_label)}
        self.arm = [env.joint_qd_start[joints[f"{side}_{name}_joint"]] for name in ARM_JOINTS]
        self.arm_bounds = np.asarray([env.joint_limit_lower, env.joint_limit_upper])[:, self.arm]
        self.moving = moving
        self.count = count
        self.model = b.finalize()
        self.pipeline = None
        options = dict(
            use_mujoco_contacts=True,
            integrator="implicitfast",
            iterations=32,
            impratio=120,
            cone="elliptic",
            njmax=2048,
            nconmax=2048,
        )
        if stage_contacts:
            options = dict(
                use_mujoco_contacts=False, integrator="euler", iterations=20, ls_iterations=50, njmax=4096, nconmax=2048
            )
            self.pipeline = newton.CollisionPipeline(self.model, broad_phase="sap", rigid_contact_max=count * 2048)
        self.contacts = self.pipeline.contacts() if self.pipeline else None
        self.dt = 1 / (1200 if stage_contacts else 600)
        self.solver = newton.solvers.SolverMuJoCo(self.model, **options)
        self.state = self.model.state()
        self.ctrl = self.model.control()
        self.start = self.model.joint_q.numpy().reshape(count, -1)
        self.drives = self.ctrl.joint_target_q.numpy().reshape(count, -1)
        self.bounds = np.asarray([env.joint_limit_lower, env.joint_limit_upper])[:, self.axes]

        # The Newton solver updates its reduced-coordinate state in place.
        def step():
            if self.pipeline:
                self.pipeline.collide(self.state, self.contacts, dt=self.dt)
            self.solver.step(self.state, self.state, self.ctrl, self.contacts, self.dt)

        step()
        with wp.ScopedCapture() as capture:
            for _ in range(round(0.01 / self.dt)):
                step()
        self.graph = capture.graph

    def rollout(self, commands, offset, seated=False):
        self.solver.reset(self.state)
        q = self.start.copy()
        if seated:
            q[:, self.coords] = float(seated) * commands
        q[:, self.free : self.free + 3] += offset
        self.state.joint_q.assign(q.ravel())
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        drives = self.drives.copy()
        drives[:, self.axes] = np.clip(commands, *self.bounds)
        self.ctrl.joint_target_q.assign(drives.ravel())
        tail = []
        for frame in range(70):
            if self.moving and frame >= 15:
                # Independent joint-space disturbances challenge both translation and rotation of the free tool.
                # No trajectory is used as an action target for the learned finger policy.
                phase = (frame - 15) / 55
                amplitude = np.sin(2 * np.pi * phase) * np.sin(np.pi * phase) ** 2
                shake = np.array([0.32, -0.28, 0.26, 0.42, -0.20, 0.22, -0.20]) * amplitude
                drives[:, self.arm] = np.clip(self.drives[:, self.arm] + shake, *self.arm_bounds)
                self.ctrl.joint_target_q.assign(drives.ravel())
            wp.capture_launch(self.graph)
            if frame >= 39 and frame % 5 == 4:
                bodies = self.state.body_q.numpy().reshape(self.count, -1, 7)
                obj, hand = bodies[:, self.tool], bodies[:, self.palm]
                invalid = (
                    ~np.isfinite(obj).all(axis=1)
                    | ~np.isfinite(hand).all(axis=1)
                    | (np.linalg.norm(obj[:, 3:], axis=1) < 0.5)
                    | (np.linalg.norm(hand[:, 3:], axis=1) < 0.5)
                )
                obj = np.where(invalid[:, None], [0, 0, 0, 0, 0, 0, 1], obj)
                hand = np.where(invalid[:, None], [0, 0, 0, 0, 0, 0, 1], hand)
                rot = Rotation.from_quat(obj[:, 3:])
                palm = Rotation.from_quat(hand[:, 3:])
                gap = np.linalg.norm(obj[:, :3] + rot.apply(self.local) - hand[:, :3] - palm.apply(self.local), axis=1)
                angle = (rot.inv() * palm).magnitude()
                tail.append((np.where(invalid, 10.0, gap), np.where(invalid, np.pi, angle)))
        gap, angle = np.max(tail, axis=0)
        return gap, angle


def train(
    kind,
    output,
    count,
    generations,
    seed,
    opening,
    from_limits=False,
    seated=False,
    cad_search=False,
    proposal=None,
    stage_contacts=False,
    moving=False,
):
    rng = np.random.default_rng(seed)
    env = Handover(kind, count, opening, stage_contacts, moving)
    mean = np.clip(np.zeros(20), *env.bounds) if from_limits else env.closed.copy()
    if proposal is not None:
        prior = json.loads(proposal.read_text())
        if prior["search_initialization"] != "joint limits" or prior["kind"] != kind:
            raise ValueError("Resume only a matching demonstration-free grasp")
        mean = np.asarray(prior["finger_rad"])
    spread = np.full(20, 0.22)
    history = []
    candidates = []
    for generation in range(generations):
        commands = np.clip(rng.normal(mean, spread, (count, 20)), *env.bounds)
        if from_limits and generation == 0 and proposal is None:
            commands = sample_bow_grasps(count, rng) if cad_search else rng.uniform(*env.bounds, size=(count, 20))
        commands[0] = mean
        gap, angle = env.rollout(commands, rng.uniform(-0.001, 0.001, (count, 3)), seated)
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
        gap, angle = env.rollout(pool, np.broadcast_to(rng.uniform(-0.002, 0.002, 3), (count, 3)), seated)
        scores.append(-gap - 0.025 * angle)
    mean = pool[np.argmax(np.mean(scores, axis=0))]
    offset = rng.uniform(-0.002, 0.002, (count, 3))
    gap, angle = env.rollout(np.tile(mean, (count, 1)), offset, seated)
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
        search_initialization="joint limits" if from_limits else "registered grip",
        opening_fraction=opening,
        cad_proposals=cad_search,
        moving_wrist=moving,
        contact_pipeline="stage" if stage_contacts else "mujoco",
        parent_seed=prior["seed"] if proposal else None,
        initial_fraction=float(seated),
        initial_fingers="candidate" if seated else "open" if opening == 1 else "registered",
        seed=seed,
        finger_rad=mean.tolist(),
        generations=generations,
        return_history=history,
        learned=metrics(gap, angle),
        open_control=metrics(open_gap, open_angle),
    )
    (output / (kind + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("learned", "open_control")}))


def qualify_handover(grip, output, worlds, seed):
    """Measure how far a learned hand may open for a free handover before the tool slips."""
    result = json.loads(grip.read_text())
    if result["search_initialization"] != "joint limits":
        raise ValueError("Use an independently searched grasp")
    env = Handover(
        result["kind"], worlds, 1.0, result.get("contact_pipeline") == "stage", result.get("moving_wrist", False)
    )
    commands = np.tile(result["finger_rad"], (worlds, 1))
    rng = np.random.default_rng(seed)
    offset = rng.uniform(-0.002, 0.002, (worlds, 3))
    trials = []
    selected = 1.0
    for fraction in np.linspace(0, 1, 11):
        gap, angle = env.rollout(commands, offset, fraction)
        retained = int(np.sum((gap < 0.025) & (angle < 0.4)))
        trials.append(
            dict(initial_fraction=float(fraction), retained=retained, median_worst_gap_mm=float(1000 * np.median(gap)))
        )
        if retained >= 0.95 * worlds and np.percentile(gap, 90) < 0.012:
            selected = min(selected, float(fraction))
    # Final test uses fresh offsets after all selection.
    gap, angle = env.rollout(commands, rng.uniform(-0.002, 0.002, (worlds, 3)), selected)
    result.update(
        initial_fraction=selected,
        handover_sweep=trials,
        handover_holdout=dict(
            worlds=worlds,
            seed=seed,
            retained=int(np.sum((gap < 0.025) & (angle < 0.4))),
            median_worst_gap_mm=float(1000 * np.median(gap)),
        ),
    )
    output.mkdir(exist_ok=True, parents=True)
    (output / (result["kind"] + ".json")).write_text(json.dumps(result, indent=2) + "\n")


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
    parser.add_argument(
        "--from-limits",
        action="store_true",
        help="Start open and sample the joint limits independently of any grasp pose.",
    )
    parser.add_argument(
        "--qualify", type=Path, help="Measure opening-to-closure handovers for this independently learned grasp."
    )
    parser.add_argument(
        "--cad-search",
        action="store_true",
        help="Propose candidate bow grasps from opposing contact points on the handle.",
    )
    parser.add_argument(
        "--initial-fraction",
        type=float,
        help="Initial fraction of the sampled grasp target, used to learn its closure.",
    )
    parser.add_argument(
        "--proposal", type=Path, help="Continue from a matching grasp independently learned from joint limits."
    )
    parser.add_argument(
        "--seated", action="store_true", help="Evaluate grasp retention starting at the sampled finger targets."
    )
    parser.add_argument(
        "--stage-contacts", action="store_true", help="Use the stage Newton collision pipeline and 1200 Hz time step."
    )
    parser.add_argument(
        "--moving-wrist", action="store_true", help="Train grip retention while the arm accelerates and reverses."
    )
    parser.add_argument("--seed", type=int, default=317)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.worlds < 2 or args.generations < 1 or not 0 <= args.opening <= 1:
        parser.error("Use at least two worlds, one generation and an opening between zero and one.")
    if args.from_limits and args.opening != 1:
        parser.error("--from-limits requires a fully open hand")
    if args.cad_search and (not args.from_limits or args.kind != "bow"):
        parser.error("CAD search requires a bow and --from-limits")
    if args.initial_fraction is not None and not 0 <= args.initial_fraction <= 1:
        parser.error("Initial fraction must be between zero and one")
    if args.proposal and not args.from_limits:
        parser.error("A proposal requires --from-limits")
    if args.qualify:
        qualify_handover(args.qualify, args.output, args.worlds, args.seed)
        parser.exit()
    train(
        args.kind,
        args.output,
        args.worlds,
        args.generations,
        args.seed,
        args.opening,
        args.from_limits,
        args.seated if args.initial_fraction is None else args.initial_fraction,
        args.cad_search,
        args.proposal,
        args.stage_contacts,
        args.moving_wrist,
    )
