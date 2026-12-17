# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Search Wuji Hand 2 grasps in parallel Newton free-mallet handovers, without demonstrations."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import newton
import numpy as np
import warp as wp
from agile_practice import AXIS, GRIP, HEAD, accumulate_flags, hand_model
from agile_score_policy import PlayingArm
from players import add_drumstick
from scipy.spatial.transform import Rotation


def digit_parameters(name):
    if "thumb" in name:
        return ["r_thumb_cmc_flex", "r_thumb_cmc_abd", "r_thumb_mcp", "r_thumb_ip"].index(name)
    return 4 + ["mcp_flex", "mcp_abd", "pip", "dip"].index(
        name.split("finger_")[-1] if "finger_" in name else name.split("pinky_")[-1]
    )


class Retention:
    """Evaluate one free-stick grip per GPU world under equal external wrenches."""

    def __init__(self, xml, count):
        arm = PlayingArm(xml, "drums")
        q = arm.home.copy()
        q[:3] = 0.0
        native, b, links, qids, dofs, _ = hand_model(xml, q, "drums")
        self.palm = links["r_wrist"]
        data = mujoco.MjData(native)
        data.qpos[:] = q
        mujoco.mj_kinematics(native, data)
        wrist = native.body("r_wrist").id
        self.angle = Rotation.from_matrix(data.xmat[wrist].reshape(3, 3))
        self.pos = data.xpos[wrist].copy()
        hand = SimpleNamespace(side="right", grip=GRIP, offset=HEAD, stick_axis=AXIS)
        add_drumstick(b, hand)
        self.tool = hand.tool
        b.body_q[hand.tool] = wp.transform(self.pos, self.angle.as_quat())
        b.add_articulation([b.add_joint_free(hand.tool, label="stick_free")])
        self.names = []
        self.ids = []
        self.ix = []
        for c, d in zip(qids, dofs, strict=True):
            name = native.joint(int(native.dof_jntid[c - 1])).name
            b.joint_target_ke[d] = 12 if name.startswith("r_") else 1700.0
            b.joint_target_kd[d] = 0.09 if name.startswith("r_") else 28.0
            b.joint_target_mode[d] = int(newton.JointTargetMode.POSITION)
            if name.startswith("r_"):
                self.names.append(name)
                self.ids.append(d)
                self.ix.append(digit_parameters(name))
        self.limits = np.array([native.joint(n).range for n in self.names]).T
        combo = newton.ModelBuilder()
        combo.replicate(b, count)
        self.model = combo.finalize(device="cuda:0")
        self.count = count
        self.solver = newton.solvers.SolverMuJoCo(
            self.model, integrator="implicitfast", iterations=30, nconmax=192, njmax=640
        )
        self.ctrl = self.model.control()
        self.state = self.model.state()
        self.q = self.state.joint_q.numpy().reshape(count, -1)
        self.target = self.ctrl.joint_target_q.numpy().reshape(count, -1)
        self.obs = self.solver.observables({self.solver.ObservableKind.OVERFLOW})
        self.errors = wp.zeros_like(self.obs.overflow)
        with wp.ScopedCapture() as capture:
            for _ in range(16):
                self.solver.step(self.state, self.state, self.ctrl, None, 1 / 1200, observables=self.obs)
                wp.launch(accumulate_flags, len(self.errors), [self.obs.overflow, self.errors])
        self.graph = capture.graph

    def score(self, params, perturb):
        """Return maximum measured relative displacement and shaft-angle error per candidate."""
        count = self.count
        self.solver.reset(self.state)
        self.errors.zero_()
        q = self.q.copy()
        target = self.target.copy()
        center = np.column_stack([np.zeros(count), params[:, -2], params[:, -1]])
        q[:, -7:-4] += self.angle.apply(center - GRIP + perturb)
        closed = np.clip(params[:, self.ix], *self.limits)
        q[:, self.ids] = 0.82 * closed
        target[:, self.ids] = closed
        self.state.joint_q.assign(q.ravel())
        self.state.joint_qd.zero_()
        self.ctrl.joint_target_q.assign(target.ravel())
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        worst = np.zeros(count)
        angle = np.zeros(count)
        # Mimic a short head strike and an alternating lateral load on the free shaft.
        # Apply its wrench to the tool body only. The fingers must resist the disturbance.
        external = self.state.body_f.numpy().reshape(count, -1, 6)
        lever = self.angle.apply(0.18 * AXIS + GRIP) - self.angle.apply(self.model.body_com.numpy()[self.tool])
        for step in range(45):
            push = np.zeros(3)
            if step in (12, 24, 36):
                push[2] = 5.0
            if step in (18, 30):
                push[1] = 1.5 if step == 18 else -1.5
            external[:, self.tool, :3] = push
            external[:, self.tool, 3:] = np.cross(lever, push)
            self.state.body_f.assign(external.reshape(-1, 6))
            wp.capture_launch(self.graph)
            if step % 5 != 4:
                continue
            bad = self.errors.numpy()[:count] != 0
            worst[bad] = np.inf
            poses = self.state.body_q.numpy().reshape(count, -1, 7)
            poses[bad] = [0, 0, 0, 0, 0, 0, 1]
            a, b = poses[:, self.palm], poses[:, self.tool]
            p, r = Rotation.from_quat(a[:, 3:]), Rotation.from_quat(b[:, 3:])
            gap = np.linalg.norm(a[:, :3] + p.apply(center) - b[:, :3] - r.apply(GRIP), axis=1)
            worst = np.maximum(worst, gap)
            axis = np.clip(np.einsum("ij,ij->i", p.apply(AXIS), r.apply(AXIS)), -1, 1)
            angle = np.maximum(angle, np.arccos(axis))
        return worst, angle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--seed", type=int, default=771)
    args = parser.parse_args()
    if args.worlds < 3 or args.generations < 1:
        parser.error("Use at least three worlds and one generation")
    env = Retention(args.xml, args.worlds)
    rng = np.random.default_rng(args.seed)
    lo = np.array([-0.8, -0.8, -0.6, -0.6, 0.5, -0.2, 0.35, 0.3, 0.018, -0.11])
    hi = np.array([1.2, 0.65, 1.5, 1.45, 1.5, 0.15, 1.5, 1.45, 0.062, -0.050])
    mean = (lo + hi) / 2
    sd = (hi - lo) * 0.28
    archive = []
    best = mean.copy()
    for g in range(args.generations):
        pop = np.clip(rng.normal(mean, sd, (args.worlds, len(lo))), lo, hi)
        pop[0] = best
        gap, angle = env.score(pop, np.zeros((args.worlds, 3)))
        for _ in range(2):
            perturbed_gap, perturbed_angle = env.score(pop, rng.uniform(-0.001, 0.001, (args.worlds, 3)))
            gap = np.maximum(gap, perturbed_gap)
            angle = np.maximum(angle, perturbed_angle)
        loss = gap + 0.045 * angle
        valid = np.flatnonzero(np.isfinite(loss))
        if len(valid) < 3:
            raise RuntimeError("Fewer than three stable hand candidates")
        elite = valid[np.argsort(loss[valid])[: max(3, args.worlds // 5)]]
        best = pop[elite[0]].copy()
        mean = pop[elite].mean(0)
        sd = np.maximum(0.055 * (hi - lo), pop[elite].std(0))
        archive.append(
            dict(trial=g, gap_m=float(gap[elite[0]]), rotation_rad=float(angle[elite[0]]), winner=best.tolist())
        )
    # Rank finalists under identical randomized handovers before the independent validation.
    perturb = rng.uniform(-0.001, 0.001, (args.worlds, 3))
    finalists = np.unique([entry["winner"] for entry in archive], axis=0)
    losses = []
    for candidate in finalists:
        gap, angle = env.score(np.tile(candidate, (args.worlds, 1)), perturb)
        losses.append(np.max(gap + 0.045 * angle))
    best = finalists[np.argmin(losses)]
    gap, angle = env.score(np.tile(best, (args.worlds, 1)), rng.uniform(-0.001, 0.001, (args.worlds, 3)))
    if not np.isfinite(gap).all():
        raise RuntimeError("Unstable grip on the validation handover")
    result = dict(
        seed=args.seed,
        worlds=args.worlds,
        generations=args.generations,
        finalists=len(finalists),
        winner=best.tolist(),
        history=archive,
        names=env.names,
        finger_targets_rad=np.clip(best[env.ix], *env.limits).tolist(),
        grip_in_palm_m=[0, *best[-2:]],
        validation_retained=int(np.sum(gap <= 0.05)),
        validation_median_slip_m=float(np.median(gap)),
        validation_max_slip_m=float(gap.max()),
        validation_max_axis_error_rad=float(angle.max()),
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["validation_max_slip_m"], result["validation_max_axis_error_rad"])


if __name__ == "__main__":
    main()
