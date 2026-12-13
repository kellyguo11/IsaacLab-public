# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Learn finger placement, bow travel and contact force in instrument coordinates."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from concert_bows import BowPart
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from scipy.io import wavfile
from violin_scene import AXES, BOW_AXIS, BRIDGE, HAIR_GAP, NORMAL, NUT, ORIGIN, Y, world


class Cartesian:
    rest = np.zeros(3)

    def solve(self, side, xyz, seed):
        return (xyz - ORIGIN) @ AXES


def features(notes, times):
    starts, ends, pitch, acc = np.asarray(notes).T
    idx = np.clip(np.searchsorted(starts - 0.24, times, side="right") - 1, 0, len(starts) - 1)
    prev = np.maximum(idx - 1, 0)
    nxt = np.minimum(idx + 1, len(starts) - 1)
    a = times - starts[idx]
    length = ends[idx] - starts[idx]
    raw = np.column_stack(
        (
            a,
            times - ends[idx],
            a / length,
            length,
            acc[idx],
            starts[idx] - ends[prev],
            starts[nxt] - ends[idx],
            times - starts[0],
            times - ends[-1],
            1.0 - 2 * (idx % 2),
            pitch[idx] == pitch[prev],
            pitch[idx] == pitch[nxt],
            idx == 0,
            idx == len(starts) - 1,
        )
    )
    notes = [(p[:, None] == [62, 64, 65, 67]).astype(float) for p in (pitch[prev], pitch[idx], pitch[nxt])]
    return np.column_stack((np.clip(raw, -2, 2), *notes)).astype(np.float32)


def examples(notes, duration):
    part = BowPart("violin_1", 112, nominal_timing=True, score=(notes, duration))
    t = np.arange(int(np.ceil(duration * 200))) / 200
    paths = []
    for horizon in part.paths(Cartesian()):
        ts, qs = zip(*horizon, strict=True)
        paths.append(PchipInterpolator(ts, np.asarray(qs), axis=0)(t))
    left, right = paths
    rel = right - [BRIDGE - 0.044, Y, 0.0]
    y = rel @ BOW_AXIS
    pressure = np.asarray([part.loads(ti) for ti in t])
    target = np.column_stack((left[:, 0] - NUT, left[:, 2], y, np.gradient(y, t), rel @ NORMAL - HAIR_GAP, pressure))
    return features(notes, t), target, t


def train(paths, output, seed, grasp=None, blend=1.0, opening=None):
    import torch
    from bowed_film import measure
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=True)
    for desk in ("violin_1", "violin_2"):
        batches = []
        for path in paths:
            n = json.loads((path / (desk + "-score.json")).read_text())["notes"]
            rate, dry = wavfile.read(path / (desk + ".wav"))
            x, y, t = examples(n, len(dry) / rate)
            with TemporaryDirectory() as tmp:
                mic = Path(tmp) / "record.wav"
                wavfile.write(mic, rate, np.column_stack((dry, dry)))
                audit = measure(path, desk, mic)
            quality = []
            for note in audit["notes"]:
                cents = note["pitch_error_cents"]
                error = note["half_level_error_ms"]
                quality.append(0.0 if cents is None or error is None else np.exp(-abs(error) / 75 - abs(cents) / 50))
            assigned = np.argmin(abs(t[:, None] - np.asarray(n)[:, 0]), axis=1)
            batches.append((x, y, 1 + 4 * np.asarray(quality)[assigned]))
        for _ in range(48):
            n = []
            t = 0.8
            for _ in range(16):
                spacing = rng.uniform(0.74, 1.32)
                n.append(
                    (
                        t,
                        t + rng.uniform(0.24, spacing - 0.45),
                        int(rng.choice([62, 64, 65, 67])),
                        rng.uniform(0.32, 0.91),
                    )
                )
                t += spacing
            x, y, _ = examples(n, t + 0.6)
            batches.append((x, y, np.ones(len(x))))
        x, y, w = [np.concatenate(v) for v in zip(*batches, strict=True)]
        mean, std = y.mean(axis=0), y.std(axis=0).clip(1e-6)
        xt, yt, wt = [torch.as_tensor(v, dtype=torch.float32, device="cuda") for v in (x, (y - mean) / std, w)]
        net = nn.Sequential(nn.Linear(x.shape[1], 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 7)).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        for step in range(3600):
            if step == 2500:
                opt.param_groups[0]["lr"] = 0.0006
            ix = torch.randint(len(xt), (768,), device="cuda")
            loss = ((net(xt[ix]) - yt[ix]).square().mean(dim=1) * wt[ix]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        params = {f"p{i}": v.detach().cpu().numpy() for i, v in enumerate(net.parameters())}
        with np.load(paths[0] / (desk + "-actions.npz")) as z:
            home = z["home"]
            grip = z["actions"][0, :-1]
            names = z["joints"]
        if grasp:
            hand = json.loads(grasp.read_text())
            from wuji import motor_names

            idx = [next(i for i, n in enumerate(names) if n.split("/")[-1] == name) for name in motor_names("right")]
            grip[idx] += blend * (np.asarray(hand["finger_rad"]) - grip[idx])
            home[idx] *= 1 - (hand["opening_fraction"] if opening is None else opening)
        np.savez_compressed(
            output / (desk + "-bow.npz"),
            **params,
            mean=mean,
            std=std,
            rest=home,
            grip=grip,
            names=names,
            low=y.min(axis=0),
            high=y.max(axis=0),
        )


class BowServo:
    """A learned Cartesian policy with static inverse kinematics and force feedback."""

    def __init__(self, path, score):
        self.notes, self.duration = score
        with np.load(path, allow_pickle=False) as z:
            self.params = dict(z)
        if not self.notes:
            self.obs = None
            return
        times = np.arange(int(np.ceil(self.duration * 200)) + 1) / 200
        motor_notes = np.array(self.notes, dtype=float)
        lag = self.params.get("attack_offset_s")
        if lag is not None:
            offsets = lag[np.searchsorted([62, 64, 65, 67], motor_notes[:, 2])].copy()
            offsets[0] = lag[4]
            # Bound each motor adjustment by the neighboring IOIs to retain note order.
            gaps = np.diff(motor_notes[:, 0])
            limit = 0.4 * np.minimum(np.r_[np.inf, gaps], np.r_[gaps, np.inf])
            motor_notes[:, :2] += np.clip(offsets, -limit, limit)[:, None]
        self.motor_notes = motor_notes
        if "force_tree" in self.params:
            from bow_phrase_policy import bow_pressure

            self.pressures = bow_pressure(motor_notes, times, self.params["force_tree"])
        self.obs = features(motor_notes, times)
        starts, _, pitch, _ = motor_notes.T
        self.pitch_slot = np.searchsorted(
            [62, 64, 65, 67], pitch[np.clip(np.searchsorted(starts - 0.20, times) - 1, 0, len(starts) - 1)]
        )
        self.calibration = self.params.get("calibration", np.zeros((4, 3)))
        self.position = 0.046
        self.stop_trim = 0.0
        self.previous_pitch = -1

    def home(self, names):
        if names != list(self.params["names"]):
            raise ValueError("Joint order differs from trained bow policy")
        return self.params["rest"]

    def bind(self, player, source):
        self.source = source
        if self.obs is None:
            return
        self.map = []
        for side, grid, h in (
            ("left", np.linspace(-0.004, 0.10, 22), np.linspace(-0.010, 0.012, 6)),
            ("right", np.linspace(0.039, 0.16, 23), np.linspace(-0.002, 0.018, 6)),
        ):
            values = []
            for rise in h:
                row = []
                seed = player.rest.copy()
                for position in grid:
                    xyz = (
                        [NUT + position, Y, rise]
                        if side == "left"
                        else np.array([BRIDGE - 0.044, Y, 0]) + position * BOW_AXIS + (rise + HAIR_GAP) * NORMAL
                    )
                    seed = player.solve(side, world(xyz), player.rest if side == "left" else seed)
                    row.append(seed.copy())
                values.append(row)
            self.map.append(RegularGridInterpolator((h, grid), np.array(values), bounds_error=True))
        self.rest = player.rest
        self.digits = np.array(["right_finger" in n for n in self.params["names"]])
        if "phrase_range" in self.params:
            from bow_phrase_policy import plan

            self.right_arm = plan(player, self.motor_notes, self.duration, self.params)
        if "grip_servo" in self.params:
            names = [str(n).rsplit("/", 1)[-1] for n in self.params["names"]]
            self.arm = np.array([n.startswith(("right_shoulder", "right_elbow", "right_wrist")) for n in names])
            self.arm_target = self.params["rest"][self.arm].copy()
            self.arm_velocity = np.zeros_like(self.arm_target)
            self.digit_limits = np.asarray(
                [player.model.joint(n).range for n, used in zip(names, self.digits, strict=True) if used]
            ).T
            self.grip_load = 0.0
            self.preload = 0.0

    def command(self, tick, state):
        if self.obs is None:
            return np.r_[self.params["grip"], 0.0, 0.0]
        x = self.obs[tick]
        p = self.params
        for i in (0, 2):
            x = x @ p[f"p{i}"].T + p[f"p{i + 1}"]
            x = x / (1 + np.exp(-np.clip(x, -35, 35)))
        target = np.clip((x @ p["p4"].T + p["p5"]) * p["std"] + p["mean"], p["low"], p["high"])
        stop, height, travel, speed, bow_height, lf, rf = target
        lateral, depth, load = self.calibration[self.pitch_slot[tick]]
        pressed = np.clip(lf, 0, 1)
        if "finger_targets" in p:
            slot = self.pitch_slot[tick]
            if self.previous_pitch != slot or pressed < 0.1:
                self.stop_trim = 0.0
            if slot > 0 and state[-2] > 0.002 and state[0] > 0.72:
                error = p["finger_targets"][slot] - state[-2]
                self.stop_trim = np.clip(
                    self.stop_trim + np.clip(p["finger_gain"] * error, -0.00045, 0.00045), -0.020, 0.020
                )
            self.previous_pitch = slot
            lateral += self.stop_trim
        stop += pressed * lateral
        height += pressed * depth
        rf = self.pressures[tick] if "force_tree" in p else max(0.0, rf * (1 + load))
        self.position = np.clip(
            self.position + np.clip(speed / 200 + 0.015 * (travel - self.position), -0.0012, 0.0012), 0.039, 0.16
        )
        left = self.map[0]([[np.clip(height, -0.010, 0.012), np.clip(stop, -0.004, 0.10)]])[0]
        if "phrase_range" in p:
            right = self.right_arm(tick / 200)
        else:
            right = self.map[1]([[np.clip(bow_height, -0.002, 0.018), self.position]])[0]
        q = (left + right - self.rest)[self.source]
        q[self.digits] = p["grip"][self.digits]
        if "grip_servo" in p:
            speed_limit, accel_limit, base, gain, force = p["grip_servo"]
            self.grip_load += 0.08 * (np.clip(state[-1], 0.0, 80.0) - self.grip_load)
            desired = base + gain * np.clip(1 - self.grip_load / force, 0.0, 1.0)
            self.preload += np.clip(desired - self.preload, -0.015, 0.015)
            closure = p["grip"][self.digits] - p["rest"][self.digits]
            q[self.digits] = np.clip(q[self.digits] + self.preload * closure, *self.digit_limits)
            velocity = np.clip(0.35 * (q[self.arm] - self.arm_target), -speed_limit, speed_limit)
            self.arm_velocity += np.clip(velocity - self.arm_velocity, -accel_limit, accel_limit)
            self.arm_target += self.arm_velocity
            q[self.arm] = self.arm_target
        return np.r_[q, lf, rf]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("takes", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grasp", type=Path)
    parser.add_argument("--opening", type=float)
    parser.add_argument("--grasp-blend", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=771)
    args = parser.parse_args()
    train(args.takes, args.output, args.seed, args.grasp, args.grasp_blend, args.opening)
