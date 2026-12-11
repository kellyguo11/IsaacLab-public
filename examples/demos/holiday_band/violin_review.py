# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Photograph the measured Newton joints and compare isolated audio with recorded violin."""

import argparse
import json
import subprocess
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.io import wavfile
from scipy.signal import correlate, find_peaks, resample_poly, welch
from violin_scene import HZ, NUT, STOP, Y, world
from violin_string import RATE


def movie(xml, poses, output, name):
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    options = mujoco.MjvOption()
    options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    options.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 0
    with np.load(output / (name + ".npz")) as capture:
        frames = capture["telemetry"]
        strings = capture["string_xyz_m"]
    model.geom("speaking_1").rgba[3] = 0
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    audio_file = output / (name + ".wav")
    args = [
        ff,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1024x432",
        "-r",
        "30",
        "-i",
        "-",
        "-i",
        str(audio_file),
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-af",
        "volume=3",
        "-shortest",
        str(output / (name + ".mp4")),
    ]
    cameras = []
    for focus, distance, azimuth, elevation in [
        ([0.15, 0.075, 1.21], 0.92, 165, -12),
        (world([NUT + STOP + 0.059, Y, 0]), 0.42, 146, -48),
    ]:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = focus
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        cameras.append(cam)
    with (
        mujoco.Renderer(model, height=384, width=512) as renderer,
        subprocess.Popen(args, stdin=subprocess.PIPE) as encoder,
    ):
        for i, q in enumerate(poses):
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            img = Image.new("RGB", (1024, 432), (23, 27, 29))
            for j, cam in enumerate(cameras):
                renderer.update_scene(data, camera=cam, scene_option=options)
                arc = strings[i]
                for a, b in zip(arc[:-1], arc[1:], strict=True):
                    geom = renderer.scene.geoms[renderer.scene.ngeom]
                    mujoco.mjv_initGeom(
                        geom,
                        mujoco.mjtGeom.mjGEOM_CAPSULE,
                        np.zeros(3),
                        np.zeros(3),
                        np.eye(3).reshape(-1),
                        np.array([0.78, 0.79, 0.82, 1], np.float32),
                    )
                    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.00043, world(a), world(b))
                    renderer.scene.ngeom += 1
                img.paste(Image.fromarray(renderer.render()), (512 * j, 0))
            row = frames[i * (HZ // 30)]
            draw = ImageDraw.Draw(img)
            draw.text((15, 396), f"{name.capitalize()}   |   {row[0]:.2f} s", fill="white", font_size=18)
            draw.text((300, 396), f"Finger load   {row[4]:.2f} N", fill="white", font_size=18)
            draw.text((561, 396), f"Stop from nut   {row[5] * 1000:.1f} mm", fill="white", font_size=18)
            draw.text((846, 396), f"Speed   {row[11]:+.2f} m/s", fill="white", font_size=16)
            if i in (16, 48, 78):
                img.save(output / f"{name}-{i:03d}.jpg", quality=92)
            encoder.stdin.write(img.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Video encoding failed")


def join_movies(output):
    """Join the two independently initialized instrument setups into one review clip."""
    with NamedTemporaryFile(mode="w", dir=output, suffix=".ffconcat") as playlist:
        playlist.write("ffconcat version 1.0\nfile pizzicato.mp4\nfile arco.mp4\n")
        playlist.flush()
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
                "-y",
                "-i",
                playlist.name,
                "-c",
                "copy",
                str(output / "violin-study.mp4"),
            ],
            check=True,
        )


def read_audio(path):
    rate, x = wavfile.read(path)
    if x.dtype.kind in "iu":
        x = x.astype(float) / np.iinfo(x.dtype).max
    if x.ndim == 2:
        x = x.mean(axis=1)
    if rate != RATE:
        from math import gcd

        g = gcd(rate, RATE)
        x = resample_poly(x, RATE // g, rate // g)
    return x


def features(x):
    # Estimate period across the violin D/E register with interpolated autocorrelation peaks.
    x = x.astype(float)
    x -= x.mean()
    if np.max(abs(x)) < 1e-7:
        return None
    c = correlate(x, x, mode="full", method="fft")[len(x) - 1 :]
    lags = np.arange(RATE // 390, RATE // 245)
    peaks = find_peaks(c[lags])[0]
    if not len(peaks):
        return None
    k = lags[peaks[np.argmax(c[lags[peaks]])]]
    shift = 0.5 * (c[k - 1] - c[k + 1]) / (c[k - 1] - 2 * c[k] + c[k + 1])
    f, p = welch(x, RATE, nperseg=min(2048, len(x)))
    return dict(
        hz=float(RATE / (k + shift)),
        centroid_hz=float(f @ p / p.sum()),
        upper_band_db=float(10 * np.log10((p[f >= 1800].sum() + 1e-30) / p.sum())),
        rms=float(np.sqrt(np.mean(x * x))),
    )


def reference_tracks(directory):
    """Use separate forte performances from the public VSCO 2 Community Edition sample set."""
    base = (
        "https://raw.githubusercontent.com/sgossner/VSCO-2-CE/"
        "440300901dfe9275fd84e0b7763af1f8443ae62e/Strings/Solo%20Violin/"
    )
    tracks = {"arco": "Arco%20Vib/LLVln_ArcoVib_E4_f.wav", "pizzicato": "Pizz/LLVln_Pizz_E4_f_RR2.wav"}
    directory.mkdir(parents=True, exist_ok=True)
    for name, src in tracks.items():
        path = directory / (name + ".wav")
        if not path.exists():
            with urllib.request.urlopen(base + src, timeout=30) as response:
                data = response.read()
            path.write_bytes(data)


def rms(x):
    return float(np.sqrt(np.mean(x.astype(float) ** 2)))


def evaluate(take, references, shifted=None):
    report = {}
    for role, starts in (("pizzicato", (0.55, 1.54, 2.55)), ("arco", (0.73, 1.55, 2.52))):
        audio = read_audio(take / (role + ".wav"))
        ref = read_audio(references / (role + ".wav"))
        onset = np.flatnonzero(abs(ref) > abs(ref).max() * 0.025)[0]
        start = onset + int((0.35 if role == "arco" else 0.05) * RATE)
        duration = 0.12 if role == "pizzicato" else 0.24
        feat = [features(audio[int(t * RATE) : int((t + duration) * RATE)].copy()) for t in starts]
        with np.load(take / (role + ".npz")) as recorded:
            telemetry = recorded["telemetry"]
            grip = recorded["grip_clearance_m"]
            maps = recorded["fingerboard_taxel_m"]
            exc = recorded["excitation_taxel_m"]
        near = (telemetry[:, 0] > 1.35) & (telemetry[:, 0] < 1.9)
        middle = telemetry[(telemetry[:, 0] > 1.35) & (telemetry[:, 0] < 1.9)]
        metrics = dict(
            notes=feat,
            reference_E4=features(ref[start : start + int(duration * RATE)].copy()),
            seated_mm=float(1000 * np.median(middle[:, 5])),
            peak_finger_N=float(telemetry[:, 4].max()),
            peak_excitation_N=float(telemetry[:, 9].max()),
            bow_or_pluck_travel_mm=float(1000 * np.ptp(telemetry[:, 10])),
            peak_speed_m_s=float(np.max(abs(telemetry[:, 11]))),
        )
        metrics["finger_taxel_coverage_while_stopped_pct"] = float(100 * np.mean(maps[near].max(axis=1) > 0.00001))
        metrics["pitch_error_cents"] = [
            float(1200 * np.log2(f["hz"] / aim)) if f else None
            for f, aim in zip(feat, [293.6648, 329.6276, 293.6648], strict=True)
        ]
        metrics["level_change_during_E4_db"] = 20 * np.log10(
            max(1e-12, rms(audio[int(1.91 * RATE) : int(1.99 * RATE)]))
            / max(1e-12, rms(audio[int(1.55 * RATE) : int(1.63 * RATE)]))
        )
        ref_anchor = onset / RATE

        def ref_decay(t):
            return rms(ref[round((ref_anchor + t) * RATE) : round((ref_anchor + t + 0.08) * RATE)])

        metrics["reference_level_change_db"] = float(
            20 * np.log10(max(1e-12, ref_decay(0.43)) / max(1e-12, ref_decay(0.07)))
        )
        if shifted:
            control = read_audio(shifted / (role + ".wav"))
            shifted_features = [features(control[int(t * RATE) : int((t + duration) * RATE)]) for t in starts]
            shift_data = np.load(shifted / (role + ".npz"))["telemetry"]
            metrics["displaced_stop_mm"] = float(1000 * np.median(shift_data[near, 5]))
            metrics["displaced_note_hz"] = [f["hz"] if f else None for f in shifted_features]
            metrics["displaced_E4_change_cents"] = (
                float(1200 * np.log2(shifted_features[1]["hz"] / feat[1]["hz"]))
                if shifted_features[1] and feat[1]
                else None
            )
        # Use one gain per excerpt for a level-matched listening comparison. The reference is review-only.
        ref_start = onset if role == "pizzicato" else onset + int(0.15 * RATE)
        sim_start = int((1.46 if role == "pizzicato" else 1.26) * RATE)
        clips = [
            x / max(1e-9, rms(x))
            for x in (ref[ref_start : ref_start + int(0.61 * RATE)], audio[sim_start : sim_start + int(0.61 * RATE)])
        ]
        pair = np.r_[clips[0], np.zeros(RATE // 4), clips[1]]
        wavfile.write(
            take / (role + "-E4-reference-then-sim.wav"), RATE, (0.85 * pair / max(abs(pair))).astype(np.float32)
        )
        if role == "arco":
            stroke = telemetry[(telemetry[:, 0] > 0.42) & (telemetry[:, 0] < 2.88)]
            metrics["finger_to_grip_range_mm"] = (1000 * np.stack([grip.min(axis=0), grip.max(axis=0)])).tolist()
            metrics["min_adjacent_clearance_mm"] = float(1000 * stroke[:, 13].min())
            metrics["max_bow_skew_deg"] = float(abs(stroke[:, 14]).max())
            metrics["right_taxel_coverage_during_draw_pct"] = float(
                100 * np.mean(exc[(telemetry[:, 0] > 0.42) & (telemetry[:, 0] < 2.88)].max(axis=1) > 1e-6)
            )
            metrics["stroke_contact_percent"] = float(100 * np.mean(stroke[:, 9] > 0.01))
        report[role] = metrics
    (take / "review.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    parser.add_argument("--references", type=Path, default=Path.home() / ".cache" / "holiday-violin-review")
    parser.add_argument("--shifted", type=Path, help="Optional displaced-stop control take.")
    args = parser.parse_args()
    reference_tracks(args.references)
    print(json.dumps(evaluate(args.take, args.references, args.shifted), indent=2))
