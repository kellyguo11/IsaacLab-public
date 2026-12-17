# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Agile ONE SN score-conditioned motor primitives and physical-reward policy search."""

import argparse
import hashlib
import json
from itertools import combinations_with_replacement
from pathlib import Path

import mujoco
import newton
import numpy as np
from agile_dynamics import simulate_player
from instruments import add_piano
from performance_score import Note, read_score
from players import ARM_JOINTS
from posture import QUARTET, string_frame
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

RATE = 120
VELOCITIES = np.array([0.28, 0.60, 0.92])
PIANO = (60, 62, 64, 65, 67)
DESKS = ("piano", "drums", *QUARTET)


def sound_points(desk):
    if desk == "piano":
        voices, _ = add_piano(newton.ModelBuilder())
        return {p: np.array(voices[p - 21].target) for p in PIANO}
    from agile_practice import contact_points

    return contact_points(desk)


class PlayingArm:
    """Fit a local inverse-kinematics chart to the native skin at each instrument voice."""

    def __init__(self, xml, desk, grip=None):
        self.grip = grip
        self.desk = desk
        model = mujoco.MjModel.from_xml_path(str(xml))
        data = mujoco.MjData(model)
        params = {
            "right_shoulder_pitch_joint": -0.55,
            "right_elbow_joint": 0.95,
            "right_wrist_roll_joint": -1.5,
            "r_index_finger_mcp_flex": 0.5,
            "r_index_finger_pip": 0.3,
            "r_index_finger_dip": 0.3,
        }
        if desk == "drums":
            params.update(right_wrist_roll_joint=-1.75, right_wrist_pitch_joint=0.78)
            for j in range(model.njnt):
                name = model.joint(j).name
                if name.startswith("r_") and not name.endswith("_abd"):
                    params[name] = 1.1 if "thumb" not in name else 0.68
        if grip:
            params.update(zip(grip["names"], grip["finger_targets_rad"], strict=True))
        for side in ("left", "right"):
            if desk in ("piano", "drums", "cello"):
                params.update({side + "_hip_pitch_joint": -1.35, side + "_knee_joint": 1.65})
        for name, value in params.items():
            data.qpos[model.joint(name).qposadr] = value
        mujoco.mj_forward(model, data)
        body = model.body("r_index_finger_tip_sensor_frame").id
        geom = next(g for g in range(model.ngeom) if model.geom_bodyid[g] == body and model.geom_group[g] == 3)
        mesh = model.geom_dataid[geom]
        vertices = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        normal = string_frame(QUARTET.index(desk))[1][:, 2] if desk in QUARTET else np.array([0.0, 0.0, 1.0])
        dot = world @ normal
        point = world[dot < dot.min() + 0.00015].mean(axis=0)
        if desk == "drums":
            from agile_practice import AXIS, GRIP
            from instruments import MALLET_RADIUS

            body = model.body("r_wrist").id
            point = (
                data.xpos[body]
                + data.xmat[body].reshape(3, 3) @ (np.asarray(grip["grip_in_palm_m"] if grip else GRIP) + 0.18 * AXIS)
                - normal * MALLET_RADIUS
            )
        offset = (point - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
        self.points = sound_points(desk)
        middle = np.mean(list(self.points.values()), axis=0)
        data.qpos[:3] += middle - point + 0.012 * normal
        if desk == "drums":
            # Set the throne forward so the far ride lies inside the elbow's usable range.
            data.qpos[:3] += [0.065, 0, -0.025]
        self.home = data.qpos.copy()
        joints = [model.joint("right_" + n + "_joint") for n in ARM_JOINTS]
        self.ids = np.array([int(j.qposadr[0]) for j in joints])
        self.bounds = np.stack([j.range for j in joints]).T
        home = self.home[self.ids]
        rotation = data.xmat[body].reshape(3, 3).copy()

        def solve(xyz, initial=home):
            def residual(q):
                data.qpos[self.ids] = q
                mujoco.mj_kinematics(model, data)
                basis = data.xmat[body].reshape(3, 3)
                return np.r_[
                    data.xpos[body] + basis @ offset - xyz, 0.035 * (basis - rotation).ravel(), 0.00025 * (q - home)
                ]

            return least_squares(residual, initial, bounds=self.bounds, max_nfev=90).x

        self.charts = {}
        for pitch, surface in self.points.items():
            center = solve(surface)
            if desk == "drums":
                direction = (solve(surface + 0.025 * normal, center) - center) / 0.025
            else:
                direction = (solve(surface + 0.002 * normal) - solve(surface - 0.002 * normal)) / 0.004
            self.charts[pitch] = np.stack([center, direction])

    def targets(self, notes, actions, duration):
        times = np.arange(round(duration * RATE) + 1) / RATE
        if not notes:
            center, direction = next(iter(self.charts.values()))
            q = np.broadcast_to(self.home, (len(times), len(self.home))).copy()
            q[:, self.ids] = np.clip(center + 0.012 * direction, *self.bounds)
            return q
        onset = np.array([n.start for n in notes])
        pitches = [n.pitch for n in notes]
        actions = np.asarray(actions)
        shaped = actions.shape[1] == 7
        if shaped:
            width, lead = actions[:, :2].T
        else:
            depth, width, lead = actions.T
        centers = onset - lead
        if np.any(np.diff(centers) <= 0):
            raise ValueError("Timing offsets reorder this part's strokes")
        slot = np.searchsorted(centers, times)
        left = np.clip(slot - 1, 0, len(notes) - 1)
        right = np.clip(slot, 0, len(notes) - 1)
        gap = np.maximum(centers[right] - centers[left], 1e-6)
        u = np.clip(((times - centers[left]) / gap - 0.2) / 0.6, 0, 1)
        blend = (u * u * (3 - 2 * u))[:, None, None]
        charts = np.stack([self.charts[p] for p in pitches])
        base, normal = np.moveaxis(charts[left] * (1 - blend) + charts[right] * blend, 1, 0)
        near = np.where(times - centers[left] < centers[right] - times, left, right)
        hover = 0.014 if self.desk == "drums" else 0.012
        phase = (times - centers[near]) / width[near]
        if shaped:
            # Each note has five separately optimized offsets. Interpolate without overshooting them.
            height = np.full(len(times), hover)
            for i, knots in enumerate(actions[:, 2:]):
                active = (near == i) & (np.abs(phase) < 3)
                if np.any(active):
                    height[active] += PchipInterpolator(np.arange(-3, 4), np.r_[0.0, knots, 0.0])(phase[active])
        else:
            height = hover - (hover + depth[near]) * np.exp(-0.5 * phase**2)
        if self.desk == "drums":
            height += 0.022 * 4 * u * (1 - u) * (np.array(pitches)[left] != np.array(pitches)[right])
        q = np.broadcast_to(self.home, (len(times), len(self.home))).copy()
        q[:, self.ids] = np.clip(base + normal * height[:, None], *self.bounds)
        return q


def detect(signal, dt, threshold, release):
    """Measure load onset on struck instruments and load release on plucked strings."""
    events = []
    for voice, trace in signal.items():
        ids = np.flatnonzero(np.abs(trace) > threshold)
        for group in np.split(ids, np.flatnonzero(np.diff(ids) * dt > 0.055) + 1):
            if len(group):
                impulse = float(np.abs(trace[group]).sum() * dt)
                if impulse > 0.00008:
                    events.append((voice, (group[-1] + 1 if release else group[0]) * dt, impulse))
    return sorted(events, key=lambda x: x[1])


def run(xml, desk, arm, notes, actions, duration, output, device):
    output.mkdir(parents=True, exist_ok=True)
    q = arm.targets(notes, actions, duration)
    if desk == "piano":
        np.savez_compressed(output / "piano-targets.npz", qpos=q, fps=RATE)
        simulate_player(("piano", xml, None, output), piano_device=device)
        with np.load(output / "piano-contact.npz") as z:
            f = z["wire_force"]
            dt = float(z["dt"])
        return detect({i + 21: f[:, i] for i in range(88)}, dt, 0.035, False)
    from agile_practice import play_contacts

    signals, dt = play_contacts(xml, desk, q, RATE, output, device, arm.grip)
    return detect(signals, dt, 0.035, desk in QUARTET)


def grade(notes, events):
    available = set(range(len(events)))
    matches = []
    for note in notes:
        candidates = [i for i in available if events[i][0] == note.pitch and abs(events[i][1] - note.start) <= 0.12]
        best = min(candidates, key=lambda i: abs(events[i][1] - note.start), default=None)
        if best is not None:
            available.remove(best)
        matches.append(events[best] if best is not None else None)
    return matches, sorted(available)


def exercise(rng, pitches, count, candidates):
    # Randomize pitches, keep each candidate and velocity represented in every audition.
    trials = [(v, a) for _ in range(count) for v in range(len(VELOCITIES)) for a in range(len(candidates))]
    rng.shuffle(trials)
    notes = []
    actions = []
    for i, (v, a) in enumerate(trials):
        t = 0.45 + i * 0.42
        notes.append(Note(t, t + 0.15, int(rng.choice(pitches)), float(VELOCITIES[v])))
        actions.append(candidates[a, v])
    return notes, actions, trials


def search_actions(args, rng):
    """Build the actions compared by the contextual bandit for each velocity anchor."""
    # Discrete motor actions span shallow/deep and fast/slow excursions. No recorded poses or motor labels.
    candidates = np.array([(depth, width, 0.0) for depth in (0.004, 0.012, 0.024) for width in (0.023, 0.045, 0.068)])
    if args.desk == "drums":
        candidates = np.array(
            [(depth, width, 0.0) for depth in (0.0004, 0.0015, 0.003) for width in (0.042, 0.058, 0.073)]
        )
    if args.desk in QUARTET:
        candidates = np.array(
            [(depth, width, 0.0) for depth in (0.0007, 0.002, 0.004) for width in (0.016, 0.028, 0.044)]
        )
    candidates = np.repeat(candidates[:, None, :], len(VELOCITIES), axis=1)
    if args.mode == "refine":
        with np.load(args.weights, allow_pickle=False) as baseline:
            actions = baseline["actions"]
        if actions.shape != (len(VELOCITIES), 3):
            raise ValueError("Refinement requires the first-stage stroke checkpoint")
        hover = 0.014 if args.desk == "drums" else 0.012
        depth, width, lead = actions.T
        offsets = -(hover + depth[:, None]) * np.exp(-0.5 * np.arange(-2, 3) ** 2)
        candidates = np.tile(np.column_stack([width, lead, offsets]), (9, 1, 1))
        # Candidate zero preserves the initialization. The remaining proposals change each phase independently.
        scale = np.maximum(depth, 0.001)[:, None] * 0.48
        candidates[1:, :, 2:] += rng.normal(size=(8, len(VELOCITIES), 5)) * scale
    return candidates


def train(args, arm):
    """Score simulated strokes and freeze the most rewarding action for each velocity."""
    rng = np.random.default_rng(args.seed)
    candidates = search_actions(args, rng)
    notes, actions, trials = exercise(rng, list(arm.points), args.repeats, candidates)
    if args.desk == "drums":
        # Reset between short phrases so a dropped tool cannot bias all subsequent actions.
        events = []
        for start in range(0, len(notes), 9):
            phrase = notes[start : start + 9]
            offset = phrase[0].start - 0.45
            local = [Note(n.start - offset, n.end - offset, n.pitch, n.velocity) for n in phrase]
            measured = run(
                args.xml,
                args.desk,
                arm,
                local,
                actions[start : start + 9],
                local[-1].end + 0.35,
                args.output / "exploration" / str(start),
                args.device,
            )
            events.extend((pitch, t + offset, impulse) for pitch, t, impulse in measured)
    else:
        events = run(
            args.xml, args.desk, arm, notes, actions, notes[-1].end + 0.35, args.output / "exploration", args.device
        )
    matches, extra = grade(notes, events)
    scale = {"piano": 0.008, "drums": 0.08, "violin_1": 0.035, "violin_2": 0.035, "viola": 0.045, "cello": 0.075}[
        args.desk
    ]
    rewards = np.zeros((len(VELOCITIES), len(candidates)))
    offsets = [[[] for _ in candidates] for _ in VELOCITIES]
    for i, ((v, a), hit) in enumerate(zip(trials, matches, strict=True)):
        if hit is None:
            rewards[v, a] -= 3
        else:
            lag = hit[1] - notes[i].start
            offsets[v][a].append(lag)
            rewards[v, a] += 2 - abs(lag) / 0.12 - 0.45 * abs(np.log(max(hit[2], 1e-6) / (scale * VELOCITIES[v])))
    for j in extra:
        i = int(np.argmin([abs(n.start - events[j][1]) for n in notes]))
        v, a = trials[i]
        rewards[v, a] -= 1.0
    rewards /= args.repeats
    selected = rewards.argmax(axis=1)
    rows = candidates[selected, np.arange(len(VELOCITIES))].copy()
    lead_index = 1 if args.mode == "refine" else 2
    for v, a in enumerate(selected):
        if offsets[v][a]:
            rows[v, lead_index] = np.clip(rows[v, lead_index] + np.median(offsets[v][a]), -0.10, 0.10)
    args.output.mkdir(exist_ok=True, parents=True)
    np.savez(
        args.output / (args.desk + ".npz"),
        role=args.desk,
        velocity=VELOCITIES,
        actions=rows,
        pitches=list(arm.points),
        grip_json=json.dumps(arm.grip),
    )
    (args.output / "training.json").write_text(
        json.dumps(
            dict(
                stage=args.mode,
                seed=args.seed,
                trials=len(notes),
                matched=sum(h is not None for h in matches),
                extras=len(extra),
                reward=rewards.tolist(),
                candidates=candidates.tolist(),
                actions=rows.tolist(),
                demonstrations=0,
            ),
            indent=2,
        )
        + "\n"
    )


def calibrate_strings(args, arm):
    """Identify a monotonic impulse response on each physical string by rewarded exploration."""
    rng = np.random.default_rng(args.seed)
    with np.load(args.weights, allow_pickle=False) as seed:
        template = seed["actions"]
    if template.shape != (3, 7):
        raise ValueError("Calibrate the refined playing checkpoint")
    # Vary the excursion of all three learned time profiles through contact and release.
    candidates = np.repeat(template, 7, axis=0)
    candidates[:, 2:] *= np.tile([0.80, 0.92, 1.0, 1.12, 1.30, 1.57, 1.90], 3)[:, None]
    pitches = list(arm.points)
    trials = [(p, a) for _ in range(args.repeats) for p in pitches for a in range(len(candidates))]
    rng.shuffle(trials)
    notes = [Note(0.45 + 0.42 * i, 0.60 + 0.42 * i, pitch, 0.6) for i, (pitch, _) in enumerate(trials)]
    events = run(
        args.xml,
        args.desk,
        arm,
        notes,
        [candidates[a] for _, a in trials],
        notes[-1].end + 0.35,
        args.output / "exploration",
        args.device,
    )
    hits, extra = grade(notes, events)
    starts = np.array([n.start for n in notes])
    fouls = {int(np.argmin(np.abs(starts - events[j][1]))) for j in extra}
    table = []
    evidence = {}
    scale = {"violin_1": 0.035, "violin_2": 0.035, "viola": 0.045, "cello": 0.075}[args.desk]
    for pitch in pitches:
        good = []
        for a in range(len(candidates)):
            ix = [i for i, trial in enumerate(trials) if trial == (pitch, a)]
            if any(hits[i] is None or i in fouls for i in ix):
                continue
            impulse = np.median([hits[i][2] for i in ix])
            lag = np.median([hits[i][1] - notes[i].start for i in ix])
            good.append((float(impulse), float(lag), a))
        if not good:
            raise RuntimeError(f"No repeatable clean release on MIDI {pitch}")
        good.sort()

        # Compare measured soft/medium/loud triples. Penalize a flat dynamic response.
        def triple_loss(triple):
            impulse = np.array([entry[0] for entry in triple])
            lag = np.array([entry[1] for entry in triple])
            loss = np.abs(np.log(impulse / (scale * VELOCITIES))).sum() + 0.25 * np.abs(lag / 0.12).sum()
            loss += 3 * np.maximum(0.0, np.log(1.35) - np.diff(np.log(impulse))).sum()
            return loss

        selected = min(combinations_with_replacement(good, 3), key=triple_loss)
        strokes = candidates[[a for _, _, a in selected]].copy()
        strokes[:, 1] = np.clip(strokes[:, 1] + [lag for _, lag, _ in selected], -0.10, 0.10)
        table.append(strokes)
        evidence[pitch] = {"clean_candidates": good, "selected": selected}
    np.savez(
        args.output / (args.desk + ".npz"),
        role=args.desk,
        pitches=pitches,
        velocity=VELOCITIES,
        actions=table,
        grip_json=json.dumps(None),
    )
    record = dict(
        stage="calibrate",
        seed=args.seed,
        repetitions=args.repeats,
        trials=len(notes),
        matched=sum(h is not None for h in hits),
        extras=len(extra),
        candidates=candidates.tolist(),
        strings=evidence,
        demonstrations=0,
    )
    (args.output / "training.json").write_text(json.dumps(record, indent=2) + "\n")


def choose_strokes(checkpoint, notes):
    """Interpolate velocity within the voice-specific action table if the policy has one."""
    table = checkpoint["actions"]
    pitches = checkpoint["pitches"].tolist()
    unsupported = sorted({n.pitch for n in notes} - set(pitches))
    if unsupported:
        raise ValueError(f"Unplayable MIDI pitches {unsupported}. This checkpoint supports {pitches}.")
    velocity = checkpoint["velocity"]
    result = []
    for note in notes:
        rows = table[pitches.index(note.pitch)] if table.ndim == 3 else table
        result.append([np.interp(note.velocity, velocity, col) for col in rows.T])
    return np.asarray(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "refine", "calibrate", "play"))
    parser.add_argument("desk", choices=(*DESKS, "violin"))
    parser.add_argument("xml", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--score", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--channel",
        type=int,
        choices=range(1, 17),
        metavar="1-16",
        help="Play this MIDI channel at the chosen workstation, ignoring other channels",
    )
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--grip", type=Path, help="Native handover reward-search checkpoint for drum training")
    args = parser.parse_args()
    if args.desk == "violin" or (args.mode == "train" and args.desk in ("violin_1", "violin_2")):
        if (
            args.mode != "train"
            or args.device != "cuda:0"
            or any(v is not None for v in (args.channel, args.grip, args.weights, args.score, args.repeats))
        ):
            parser.error("Use train violin for pooled CUDA training, or play violin_1/violin_2 for playback")
        from shared_violin import train as train_shared

        train_shared(args.xml, args.output, 1429 if args.seed is None else args.seed)
        return
    if args.seed is None:
        args.seed = 713
    if args.repeats is None:
        args.repeats = 3
    if args.grip and (args.mode != "train" or args.desk != "drums"):
        parser.error("--grip is a training input for drums")
    if args.mode == "train" and args.desk == "drums" and not args.grip:
        parser.error("Drum training requires a learned --grip")
    grip = None
    if args.grip:
        searched = json.loads(args.grip.read_text())
        grip = {key: searched[key] for key in ("names", "finger_targets_rad", "grip_in_palm_m")}
    if args.channel is not None and args.mode != "play":
        parser.error("--channel is a playback option")
    if args.mode == "play" and args.weights is None:
        directory = Path(__file__).parent / "policies"
        if args.desk in ("violin_1", "violin_2"):
            args.weights = directory / "shared-violin" / "violin-288.npz"
        else:
            args.weights = directory / "agile-score" / (args.desk + ".npz")
    if args.mode in ("refine", "calibrate", "play") and not args.weights:
        parser.error("Supply the instrument checkpoint using --weights")
    if args.mode in ("refine", "calibrate", "play"):
        with np.load(args.weights, allow_pickle=False) as ck:
            shared = args.mode == "play" and str(ck["role"]) == "violin" and args.desk in ("violin_1", "violin_2")
            if str(ck["role"]) != args.desk and not shared:
                parser.error("Checkpoint belongs to another musician")
            if "grip_json" in ck:
                grip = json.loads(str(ck["grip_json"]))
    arm = PlayingArm(args.xml, args.desk, grip)
    if args.mode == "calibrate":
        if args.desk not in QUARTET or args.repeats < 1:
            parser.error("Calibration requires a quartet instrument and at least one repetition")
        calibrate_strings(args, arm)
        return
    if args.mode in ("train", "refine"):
        if args.repeats < 1:
            parser.error("--repeats must be positive")
        train(args, arm)
        return
    if not args.score:
        parser.error("play requires --score")
    lane = {"piano": "piano_right", "drums": "drums_right"}.get(args.desk, args.desk)
    parts, pedals, duration = read_score(args.score, selected_part=(args.channel - 1, lane) if args.channel else None)
    notes = parts[lane]
    with np.load(args.weights, allow_pickle=False) as p:
        actions = choose_strokes(p, notes)
    events = run(args.xml, args.desk, arm, notes, actions, duration, args.output, args.device)
    matches, extra = grade(notes, events)
    timing = [1000 * abs(n.start - e[1]) for n, e in zip(notes, matches, strict=True) if e is not None]
    excluded = {}
    if args.desk == "drums":
        excluded = {lane: len(parts[lane]) for lane in ("drums_left", "drums_foot")}
    if args.desk == "piano":
        excluded = {"sostenuto_intervals": len(pedals[0]), "sustain_intervals": len(pedals[1])}
    if args.desk == "drums":
        with np.load(args.output / "contacts.npz") as telemetry:
            slip = telemetry["tool_slip_m"]
            retention = {"peak_slip_mm": 1000 * float(slip.max()), "stick_dropped": bool(slip.max() > 0.05)}
    else:
        retention = {}
    result = dict(
        checkpoint_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        selected_channel=args.channel,
        excluded=excluded,
        **retention,
        desk=args.desk,
        score=args.score.name,
        written=len(notes),
        matched=len(timing),
        extras=len(extra),
        median_abs_onset_ms=float(np.median(timing)) if timing else None,
        max_abs_onset_ms=max(timing, default=None),
        per_voice={
            pitch: {
                "written": sum(n.pitch == pitch for n in notes),
                "matched": sum(hit is not None and hit[0] == pitch for hit in matches),
            }
            for pitch in sorted({n.pitch for n in notes})
        },
        events=events,
    )
    (args.output / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k not in ("events", "per_voice")})


if __name__ == "__main__":
    main()
