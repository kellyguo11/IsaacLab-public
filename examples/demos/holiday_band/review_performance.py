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
    metrics = dict(ensemble=timing(args.take), surfaces=surface_measurements(args.take))
    if args.previous:
        metrics["previous_ensemble"] = timing(args.previous)
    (args.take / "performance-review.json").write_text(json.dumps(metrics, indent=2) + "\n")
    plot_motion(args.take, metrics["surfaces"])
    print(json.dumps(metrics, indent=2))
