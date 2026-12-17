# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Learn the Agile arm's proprioceptive and score-to-torque weights from physical exploration."""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp
from agile_score_policy import VELOCITIES, detect
from motor_practice import HZ, ROLES, STRIDE, Practice

# Each upcoming cue occupies seven overlapping time bins in the observation.
CENTERS = np.arange(-4, 3) * 0.025
ONSET = 0.22
DURATION = 0.40
TOLERANCE = 0.035
SCALE = {"violin": 0.035, "viola": 0.045, "cello": 0.075, "drums": 0.08, "piano": 0.008}
LANE = {"violin": "violin_1", "piano": "piano_right", "drums": "drums_right"}


def time_features(seconds):
    distance = np.abs(seconds[:, None] - CENTERS) / 0.025
    return np.maximum(0.0, 2.0 - distance) ** 3 / 6.0 - 2.0 * np.maximum(0.0, 1.0 - distance) ** 3 / 3.0


def learn_rest(env, rng):
    """Learn a low-motion policy by fitting transitions to brief random motor experiments."""
    # Regress local acceleration from proprioception and independently sampled torques.
    # The only goal during pauses is to stay quiet at the reset posture with low effort.
    n = env.worlds
    samples = []
    for _ in range(max(2, 384 // n)):
        q = env.initial.copy()
        q[:, :7] += rng.normal(0, 0.001, (n, 7))
        v = np.zeros(env.v.shape, np.float32)
        v[:, :7] = rng.normal(0, 0.15, (n, 7))
        u = rng.normal(0, 0.025 * env.limits, (n, 7))
        env.reset(q, v)
        env.drive.assign(np.broadcast_to(u, env.drive.shape).astype(np.float32))
        wp.capture_launch(env.graph)
        delta = (env.v.numpy()[:, :7] - v[:, :7]) * (HZ / STRIDE)
        samples.append(np.c_[q[:, :7] - env.initial[:, :7], v[:, :7], u, np.ones(n), delta])
    trials = np.vstack(samples)
    fit = np.linalg.lstsq(trials[:, :22], trials[:, 22:], rcond=None)[0].T
    # Bellman backups over the measured transition model, using a quadratic idle cost.
    control = fit[:, 14:21]
    bias = np.linalg.solve(control, -fit[:, -1])
    a = np.eye(14)
    a[:7, 7:] = np.eye(7) / HZ
    a[7:] += fit[:, :14] / HZ
    b = np.vstack((np.zeros((7, 7)), control / HZ))
    cost = np.diag(np.repeat([1.0, 0.0001], 7))
    effort = np.eye(7) * 1.0e-7
    value = cost.copy()
    for _ in range(400):
        feedback = -np.linalg.solve(effort + b.T @ value @ b, b.T @ value @ a)
        value = cost + a.T @ value @ (a + b @ feedback)
    return np.column_stack((feedback, bias))


def events(force, pitches, plucked):
    return detect(dict(zip(pitches, force[:, : len(pitches)].T, strict=True)), 1 / HZ, 0.035, plucked)


def reward(lag, impulse, target):
    """Return the game point and continuous reward for one physical sound."""
    point = 1 if abs(lag) <= TOLERANCE else -1
    return point, point - abs(lag) / TOLERANCE - 0.5 * abs(np.log(impulse / target))


def learn_grip(env, rng, weights):
    """Select a torque policy on digit proprioception by resisting randomized arm accelerations."""
    n = env.worlds
    # Finger positions at the instant the free tool is handed to the robot.
    start = env.initial[0, 7:27]
    mean = np.zeros(10)
    std = np.r_[np.full(8, 1.35), 1.0, 1.0]
    best = mean.copy()
    idx = [0, 1, 2, 3] + [4, 5, 6, 7] * 4
    archive = []
    for gen in range(16):
        x = rng.normal(mean, std, (n, 10))
        x[0] = best
        strength = np.clip(9.0 + 5.0 * x[:, 8:9], 0.1, 22.0)
        damping = np.clip(0.08 + 0.04 * x[:, 9:10], 0.005, 0.25)
        fingers = np.stack(np.broadcast_arrays(start * strength + x[:, idx], -strength, -damping), axis=-1)
        env.grasp.assign(fingers.astype(np.float32))
        drive = np.zeros((HZ, n, 7))
        for onset in (0.21, 0.52, 0.81):
            features = time_features(np.arange(HZ) / HZ - onset)
            perturb = rng.normal(0, 0.034, (len(CENTERS), 7)) @ weights[:, :7].T
            drive += (features @ perturb)[:, None, :]
        env.run(drive, weights)
        loss = env.slip.max(axis=0) + 0.045 * np.max(np.linalg.norm(env.shaft - [1, 0, 0], axis=2), axis=0)
        elite = np.argsort(loss)[: max(3, n // 6)]
        archive.extend(fingers[elite[: max(1, n // 16)]])
        best = x[elite[0]]
        mean = x[elite].mean(0)
        std = np.maximum(0.05, x[elite].std(0))
        print("grip", gen, np.round(loss[elite[[0, -1]]], 5))
    finalists = np.asarray(archive)[np.arange(n) % len(archive)]
    env.grasp.assign(finalists.astype(np.float32))
    # Reject configurations that drop or tap the tool before a cue and test repeated disturbance.
    trial = np.zeros((3 * HZ, n, 7))
    clock = np.arange(len(trial)) / HZ
    for t in np.arange(0.8, 2.95, 0.35):
        perturb = rng.normal(0, 0.027, (len(CENTERS), 7)) @ weights[:, :7].T
        trial += (time_features(clock - t) @ perturb)[:, None]
    loads, _, _ = env.run(trial, weights)
    loss = env.slip.max(axis=0) + 0.125 * np.linalg.norm(env.shaft - [1, 0, 0], axis=2).max(axis=0)
    loss[loads[: HZ // 2].max(axis=(0, 2)) > 0.035] = np.inf
    winner = np.argmin(loss)
    if not np.isfinite(loss[winner]) or env.slip[:, winner].max() > 0.025:
        raise RuntimeError("No stable handover in this batch")
    env.grasp.assign(np.broadcast_to(finalists[winner], (n, 20, 3)).astype(np.float32))


def train(env, output, seed, generations):
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=True)
    weights = learn_rest(env, rng)
    if env.role == "drums":
        learn_grip(env, rng, weights)
    pitches = env.pitches
    anchors = VELOCITIES
    actions = np.zeros((len(pitches), len(anchors), len(CENTERS), 7))
    best = np.full(actions.shape[:2], -np.inf)
    steps = round(HZ * DURATION)
    features = time_features(np.arange(steps) / HZ - ONSET)
    target = SCALE[env.role] * anchors
    history = []

    def save(generation, attempts=None):
        suffix = f"{generation:03}" if attempts is None else f"trial-{attempts:03}"
        np.savez(
            output / f"{env.role}-{suffix}.npz",
            role=env.role,
            pitches=pitches,
            trials=generation * env.worlds if attempts is None else attempts,
            feedback=weights,
            grasp=env.grasp.numpy()[0],
            actions=actions,
            anchors=anchors,
            generation=generation,
            seed=seed,
        )

    save(0)
    # Whiten exploration using the learned local response, so proximal and distal motors both move.
    scale = -weights[:, :7].T
    idle, q, _ = env.run(np.zeros((steps, env.worlds, 7)), weights, trace=True)
    print("Idle", np.max(abs(q[:, :, :7] - env.initial[0, :7])), "load", idle.max(), "bias", weights[:, -1])
    for generation in range(1, generations + 1):
        known = np.argwhere(np.isfinite(best))
        n = env.worlds
        noise = rng.normal(size=(n, len(CENTERS), 7))
        noise = (noise + np.roll(noise, 1, axis=1) + np.roll(noise, -1, axis=1)) / np.sqrt(3)
        sigma = 0.045 if env.role == "drums" else 0.05 if env.role == "piano" else 0.025
        proposals = (noise @ scale) * rng.uniform(0.3, 1.6, (n, 1, 1)) * sigma
        if len(known):
            count = int(n * 0.83)
            i, j = known[np.arange(count) % len(known)].T
            proposals[:count] *= np.exp(rng.uniform(-4.8, -0.4, (count, 1, 1)))
            proposals[:count] += actions[i, j]
        drive = np.einsum("tk,nka->tna", features, proposals)
        loads, states, _ = env.run(drive, weights, trace=True)
        speed = np.diff(states[:, :, :7], axis=0) * (HZ / STRIDE)
        roughness = np.mean(np.sum(np.diff(speed, axis=0) ** 2, axis=2), axis=0)
        costs = 0.15 * roughness + 0.015 * np.max(abs(speed), axis=(0, 2))
        if env.role == "drums":
            # Prefer a head that settles back in the hand after impact over one that rotates away.
            drift = np.linalg.norm(env.shaft[-1] - env.shaft[20], axis=1)
            costs += 12.0 * drift + 180.0 * env.slip.max(axis=0) + 0.12 * np.max(abs(speed), axis=(0, 2))
        found = 0
        for world in range(n):
            if generation == 1 and world in (8, 32):
                save(0, world)
            if env.role == "drums" and env.slip[:, world].max() > 0.025:
                continue
            hits = events(loads[:, world], pitches, env.plucked)
            if not hits:
                continue
            found += 1
            for pitch, t, impulse in hits:
                i = pitches.index(pitch)
                _, scores = reward(t - ONSET, impulse, target)
                scores -= 2 * (len(hits) - 1) + costs[world]
                improve = scores > best[i]
                best[i, improve] = scores[improve]
                actions[i, improve] = proposals[world]
        history.append(
            dict(generation=generation, sounding=found, returns=np.where(np.isfinite(best), best, None).tolist())
        )
        print(generation, found, np.round(best[:, 1], 2))
        if generation in (1, 2, 4, 8, 16, 32, 64, generations):
            save(generation)
            (output / "training.json").write_text(
                json.dumps(dict(role=env.role, worlds=n, seed=seed, history=history), indent=2) + "\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("xml", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worlds", type=int, default=192)
    parser.add_argument("--generations", type=int, default=32)
    parser.add_argument("--seed", type=int, default=37)
    args = parser.parse_args()
    train(Practice(args.xml, args.role, args.worlds), args.output, args.seed, args.generations)
