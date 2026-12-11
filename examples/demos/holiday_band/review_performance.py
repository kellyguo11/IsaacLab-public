# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Measure ensemble onsets and native surface motion in a completed recording."""

import argparse
import json
from pathlib import Path

import numpy as np
from acoustics import ensemble_timing
from scipy.io import wavfile


def waveform_timing(take, events):
    """Time the 10%-of-peak pressure envelope crossing on isolated attacks in the stereo stems."""
    measured = []
    for path in (take / "stems").glob("*.wav"):
        rate, stereo = wavfile.read(path, mmap=True)
        block = round(0.001 * rate)
        ticks = rate / block
        n = len(stereo) // block
        rms = np.sqrt(np.mean(stereo[: n * block].reshape(n, block, 2) ** 2, axis=(1, 2)))
        for e in events:
            role = e["role"]
            stem = "grand" if role == "piano" else e["voice"] if role.startswith("drums") else role
            if stem != path.stem:
                continue
            t = round(e["mic_arrival_s"] * ticks)
            if t < 36 or t + 60 > n:
                continue
            peak = rms[t : t + 60].max()
            background = rms[t - 36 : t - 7].max()
            if peak <= 0 or background > 0.10 * peak:
                continue
            crossings = np.flatnonzero(rms[t - 6 : t + 50] > max(2 * background, 0.10 * peak))
            if len(crossings):
                measured.append(dict(e, mic_arrival_s=(t - 6 + crossings[0] + 0.5) / ticks))
    return dict(measured=len(measured), **ensemble_timing(measured))


def timing(take):
    report = json.loads((take / "performance.json").read_text())
    events = [e for e in report["attacks"] if "role" in e]
    if events and "beat_time_s" not in events[0]:
        # The first concert scored the contact rather than the audible release.
        hands = json.loads((take / "controller.json").read_text())["hands"]
        with np.load(take / "telemetry.npz") as data:
            names = data["voices"].tolist()
        for role in set(e["role"] for e in events):
            part = hands[{"piano": "piano_right", "kick": "drums_foot"}.get(role, role)]["strokes"]
            available = set(range(len(part)))
            for e in (ev for ev in events if ev["role"] == role):
                candidates = [j for j in available if names[part[j]["voice"]] == e["voice"]]
                j = min(candidates, key=lambda j: abs(e["time_s"] - part[j]["time"]))
                available.remove(j)
                e["beat_time_s"] = part[j]["time"]
    return dict(
        scored=sum(v["expected"] for v in report["score"].values()),
        matched=len(events),
        extras=report["extra_attacks"],
        isolated_stem_onsets=waveform_timing(take, events),
        **ensemble_timing(events),
    )


def key_dip_mm(angle, rest):
    """Vertical drop of the front top edge, 124 mm ahead of and 8 mm above the balance pin."""
    return 124 * (np.sin(angle) - np.sin(rest)) + 8 * (np.cos(rest) - np.cos(angle))


def keyboard_measurements(take):
    report = json.loads((take / "performance.json").read_text())
    stage = json.loads((take / "stage.json").read_text())
    felt = {
        stage["bodies"][s["body"]]: (s["pose"][0], s["pose"][2] + s["scale"][0] + s["scale"][1])
        for s in stage["shapes"]
        if s["body"] >= 0 and s["kind"] == "CAPSULE" and stage["bodies"][s["body"]].startswith("hammer_")
    }
    with np.load(take / "telemetry.npz") as data:
        hz = 1 / float(data["dt"])
        names = list(data["instrument_joints"])
        angles = data["instrument_q"]
        voices = data["voices"].tolist()
        loads = data["force_N"]
        rail = data.get("heel_rail_normal_N")
        pedals = data["pedal_down"]
    strokes = []
    for event in report["attacks"]:
        if event.get("role") != "piano":
            continue
        lane = voices.index(event["voice"])
        if (lane + 21) % 12 in (1, 3, 6, 8, 10):
            continue
        q = angles[:, names.index(f"key_hinge_{lane}")]
        t = event["time_s"]
        lo, hi = max(0, round((t - 0.045) * hz)), min(len(q), round((t + 0.18) * hz))
        baseline = q[max(0, round((t - 0.12) * hz)) : max(1, round((t - 0.065) * hz))]
        if hi <= lo or not len(baseline):
            continue
        travel = key_dip_mm(q[lo:hi], np.median(baseline))
        bottom = int(np.argmax(travel))
        lifted = np.flatnonzero(np.abs(travel[bottom:]) <= 0.25)
        stroke = dict(
            note=event["voice"],
            strike_s=t,
            bottom_s=(lo + bottom + 1) / hz,
            travel_mm=float(travel[bottom]),
            released=bool(len(lifted)),
        )
        # Include any second blow of the same hammer while the finger holds the key.
        contact = np.flatnonzero(np.abs(loads[lo:hi, lane]) > 0.035)
        stroke["wire_contact_ms"] = 1000 * len(contact) / hz
        stroke["hammer_impacts"] = int(contact.size > 0) + int(np.count_nonzero(np.diff(contact) > 0.012 * hz))
        midi = lane + 21
        if f"hammer_{midi}" in felt:
            arm, offset = felt[f"hammer_{midi}"]
            hammer = angles[lo:hi, names.index(f"hammer_flange_{midi}")]
            height = arm * np.sin(hammer) + offset * (np.cos(hammer) - 1)
            impact = round(t * hz) - lo
            speed = np.diff(height[max(0, impact - 5) : impact]) * hz
            stroke["hammer_rise_mm"] = float(1000 * np.max(height))
            stroke["hammer_approach_m_s"] = float(np.max(speed)) if len(speed) else None
        strokes.append(stroke)
    results = {"strokes": strokes}
    if rail is not None:
        results["median_heel_load_with_pedal_up_N"] = [
            float(np.median(rail[~pedals[:, i], i])) if np.any(~pedals[:, i]) else None for i in range(2)
        ]
    return results


def surface_measurements(take):
    with np.load(take / "surface-motion.npz") as waves:
        modes = waves["modes_m"]
        names = waves["voices"]
        orders = waves["orders"]
        rate = float(waves["fps"])
    with np.load(take / "telemetry.npz") as data:
        forces = data["force_N"]
        hz = 1 / float(data["dt"])
        joints = list(data["instrument_joints"])
        coordinates = data["instrument_q"]
        voices = list(data["voices"])
    result = {}
    events = json.loads((take / "performance.json").read_text())["attacks"]
    with np.load(take / "geometry.npz") as geometry:
        for voice in sorted(set(names)):
            hits = [e for e in events if e["voice"] == voice and "role" in e]
            if not hits:
                continue
            event = hits[0]
            start = round(event["time_s"] * rate)
            release = round(event["emission_time_s"] * rate)
            end = min(len(modes), max(start, release) + round(0.20 * rate))
            if start >= end:
                continue
            mask = names == voice
            basis = geometry[voice + "_basis"][:, orders[mask]]
            displacement = modes[start:end, mask] @ basis.T
            stats = dict(
                first_contact_s=event["time_s"],
                acoustic_emission_s=event["emission_time_s"],
                peak_local_flex_mm=round(float(np.max(np.abs(displacement))) * 1000, 4),
            )
            if voice in ("hi_hat", "ride"):
                angles = coordinates[:, [joints.index(voice + "_tilt_0"), joints.index(voice + "_tilt_1")]]
                stats["peak_mount_angle_deg"] = round(float(np.rad2deg(np.linalg.norm(angles, axis=1)).max()), 3)
            else:
                # Check actual free travel after the force reading has returned to zero.
                a = release
                b = min(end, release + round(0.045 * rate))
                window = np.abs(forces[round(a / rate * hz) : round(b / rate * hz), voices.index(voice)])
                stats["post_release_peak_force_N"] = float(window.max()) if len(window) else None
                trace = modes[a:b, mask][:, 0]
                stats["post_release_mode_hz"] = None
                if len(trace) > 2 and np.ptp(trace) > 0:
                    freq = np.fft.rfftfreq(8192, 1 / rate)
                    spectrum = np.abs(np.fft.rfft((trace - trace.mean()) * np.hanning(len(trace)), n=8192))
                    stats["post_release_mode_hz"] = round(float(freq[np.argmax(spectrum)]), 1)
                stats["fixed_end_max_um"] = float(np.abs(displacement[:, [0, -1]]).max() * 1e6)
            result[voice] = stats
    return result


def stage_support(take):
    """Measure signed wheel clearance from the stage and the load at each braked caster."""
    from scipy.spatial.transform import Rotation

    with np.load(take / "telemetry.npz") as data:
        if "grand_caster_normal_N" not in data:
            return None
        loads = data["grand_caster_normal_N"]
        names = data["grand_caster_names"]
        settled = loads[min(len(loads) - 1, round(0.25 / float(data["dt"]))) :]
    stage = json.loads((take / "stage.json").read_text())
    case = stage["bodies"].index("grand_cabinet")
    with np.load(take / "body-poses.npz") as data:
        poses = data["world_xyzw"][:, case]
    rotation = Rotation.from_quat(poses[:, 3:])
    heights = []
    for shape in stage["shapes"]:
        if shape["body"] != case or shape["label"] != "caster_wheel":
            continue
        center_z = (rotation.apply(shape["pose"][:3]) + poses[:, :3])[:, 2]
        local_axle = Rotation.from_quat(shape["pose"][3:]).apply([0, 0, 1])
        axle_z = np.clip(rotation.apply(local_axle)[:, 2], -1, 1)
        radius, half_width = shape["scale"][:2]
        heights.append(center_z - radius * np.sqrt(1 - axle_z**2) - half_width * np.abs(axle_z))
    deck = next(s for s in stage["shapes"] if s["label"] == "stage_deck")
    floor_z = deck["pose"][2] + deck["scale"][1]
    height_mm = 1000 * (np.asarray(heights) - floor_z)
    return dict(
        wheel_bottom_range_mm=[float(height_mm.min()), float(height_mm.max())],
        median_load_N=dict(zip(names, np.median(settled, axis=0).tolist(), strict=True)),
        minimum_load_N=dict(zip(names, settled.min(axis=0).tolist(), strict=True)),
        median_total_load_N=float(np.median(settled.sum(axis=1))),
        all_three_loaded_fraction=float(np.all(settled > 0, axis=1).mean()),
    )


def instrument_layout(take):
    """Measure seating and the separation of the mounted hi-hat lips on the solver clock."""
    from scipy.spatial.transform import Rotation

    stage = json.loads((take / "stage.json").read_text())
    bodies = stage["bodies"]
    shapes = {s["label"]: s for s in stage["shapes"]}
    with np.load(take / "body-poses.npz") as data:
        first = data["world_xyzw"][0]
    hip = next(i for i, name in enumerate(bodies) if name.startswith("piano/") and name.endswith("/pelvis"))
    mid = first[[bodies.index("key_21"), bodies.index("key_108")], 1].mean()
    result = {"pianist_from_keyboard_midpoint_mm": float(1000 * (first[hip, 1] - mid))}
    if bench := shapes.get("piano_cushion"):
        result["bench_from_keyboard_midpoint_mm"] = float(1000 * (bench["pose"][1] - mid))

    if not all(name in shapes for name in ("hi_hat_lathed_bronze", "closed_bottom_hat")):
        return result
    with np.load(take / "geometry.npz") as meshes:
        rims = []
        for name, upper in (("hi_hat_lathed_bronze", True), ("closed_bottom_hat", False)):
            shape = shapes[name]
            vertices = meshes[shape["mesh"] + "_v"]
            radii = np.linalg.norm(vertices[:, :2], axis=1)
            lip = vertices[np.isclose(radii, radii.max(), atol=1e-6)]
            lip = lip[np.isclose(lip[:, 2], lip[:, 2].min() if upper else lip[:, 2].max())]
            lip = lip[np.argsort(np.arctan2(lip[:, 1], lip[:, 0]))]
            pose = shape["pose"]
            rims.append(Rotation.from_quat(pose[3:]).apply(lip) + pose[:3])
    with np.load(take / "telemetry.npz") as data:
        joints = data["instrument_joints"].tolist()
        axes = [joints.index("hi_hat" + suffix) for suffix in ("_tilt_0", "_tilt_1", "_displacement")]
        q = data["instrument_q"][:, axes]
    # X then local Y tilt, followed by displacement along the rotated local Z.
    up_z = Rotation.from_euler("XY", q[:, :2]).as_matrix()[:, 2, :]
    mount_z = first[shapes["hi_hat_lathed_bronze"]["body"], 2]
    gap = (up_z @ rims[0].T + (mount_z + up_z[:, 2] * q[:, 2])[:, None] - rims[1][:, 2]) * 1000
    result["hi_hat_mounted_rim_gap_mm"] = [float(gap.min()), float(gap.max())]
    result["hi_hat_steps_with_overlapping_rims"] = int(np.count_nonzero(np.min(gap, axis=1) < 0))
    return result


def plot_motion(take, surfaces):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(take / "surface-motion.npz") as data:
        speed = float(data["fps"])
        modes, names = data["modes_m"], data["voices"]
    with np.load(take / "telemetry.npz") as data:
        hz = 1 / float(data["dt"])
        forces, voices = data["force_N"], data["voices"].tolist()
        joints, q = data["instrument_joints"].tolist(), data["instrument_q"]
    fig, (wire, plate) = plt.subplots(2, 1, figsize=(9.5, 6.4), constrained_layout=True)
    for ax, voice, onset, span in (
        (wire, "violin_1_76", "acoustic_emission_s", (-0.015, 0.035)),
        (plate, "ride", "first_contact_s", (-0.03, 0.48)),
    ):
        if voice not in surfaces:
            plt.close(fig)
            return
        event = surfaces[voice][onset]
        x = np.arange(max(0, round((event + span[0]) * hz)), min(len(forces), round((event + span[1]) * hz)))
        load = ax.twinx()
        load.fill_between(
            (x / hz - event) * 1000, 0, np.abs(forces[x, voices.index(voice)]), color="#a75e24", alpha=0.25
        )
        load.set_ylabel("Contact force (N)", color="#98541d")
        load.set_ylim(bottom=0)
        ax.axvline(0, color="#626663", lw=0.8, ls="--")
        ax.spines["top"].set_visible(False)
        load.spines["top"].set_visible(False)
        if voice == "ride":
            tilt = q[x, joints.index("ride_tilt_1")]
            ax.plot((x / hz - event) * 1000, np.rad2deg(tilt), color="#225b69", lw=1.7)
            ax.set_ylabel("Mount tilt about y (degrees)")
            ax.set_xlabel("Time from mallet impact (ms)")
            ax.set_title("Ride cymbal rocking on its felt mount", loc="left")
        else:
            ticks = np.arange(
                max(0, round((event + span[0]) * speed)), min(len(modes), round((event + span[1]) * speed))
            )
            wave = modes[ticks][:, names == voice]
            weights = np.sin(0.22 * np.pi * np.arange(1, wave.shape[1] + 1))
            ax.plot(((ticks + 1) / speed - event) * 1000, 1000 * (wave @ weights), color="#225b69", lw=1.5)
            ax.set_ylabel("String displacement (mm)")
            ax.set_xlabel("Time from fingertip release (ms)")
            ax.set_title("Violin I · open E string at the plucking point", loc="left")
        ax.set_zorder(load.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.grid(alpha=0.18)
    fig.savefig(take / "vibration-evidence.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    metrics = dict(
        ensemble=timing(args.take), surfaces=surface_measurements(args.take), keyboard=keyboard_measurements(args.take)
    )
    if support := stage_support(args.take):
        metrics["grand_support"] = support
    if (args.take / "body-poses.npz").exists():
        metrics["instrument_layout"] = instrument_layout(args.take)
    if args.previous:
        metrics["previous_ensemble"] = timing(args.previous)
    (args.take / "performance-review.json").write_text(json.dumps(metrics, indent=2) + "\n")
    plot_motion(args.take, metrics["surfaces"])
    print(json.dumps(metrics, indent=2))
