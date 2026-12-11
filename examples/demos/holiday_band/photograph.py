# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Render a Newton stage capture as camera proofs or a synchronized concert film."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import imageio_ffmpeg
from scipy.io import wavfile

FLOOR_TEXTURES = "Textures/jpg/2k/wood_floor_worn/"
ASSETS = {
    "Textures/jpg/2k/wood_table_001/" + "wood_table_001_diff_2k.jpg": (
        "63ae5cd186197b40f18bc020fe2b652bb08df4d9fc6240c6cbf8a7e3bc32c096"
    ),
    "HDRIs/hdr/2k/studio_small_09_2k.hdr": "36724313c0fc66dab126ff90f081b85a0b1ef47be65eda1417bd20b033f0573f",
    FLOOR_TEXTURES + "wood_floor_worn_diff_2k.jpg": "aff7c4037c3d4d900d2702d9f676ea86338099e98f69fc91b3e3c5de9f488cbf",
    FLOOR_TEXTURES
    + "wood_floor_worn_nor_gl_2k.jpg": "f9b32fe92b13b4a1de3041408f5cc2fd8d9f6caae1a2dbfea780e141982760e0",
}


def prepare_lighting(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for remote, digest in ASSETS.items():
        target = directory / Path(remote).name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
            continue
        with tempfile.TemporaryDirectory(dir=directory) as scratch:
            source = Path(scratch) / target.name
            urllib.request.urlretrieve("https://dl.polyhaven.org/file/ph-assets/" + remote, source)
            if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {target.name}")
            source.replace(target)


def encode_movie(take, prefix, fps, audio_peak, output="jingle-bells-studio.mp4"):
    """Mux the matching floating-point stereo take with its numbered camera frames."""
    movie = Path(prefix).parent / "concert.mp4"
    # A single linear recorder trim keeps the encoded track within full scale.
    trim = min(1.0, 0.94 / max(audio_peak, 1e-9))
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-start_number",
            "1",
            "-i",
            prefix + "%04d.jpg",
            "-i",
            str(take / "jingle-bells.wav"),
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-af",
            f"volume={trim:.9f}",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-movflags",
            "+faststart",
            str(movie),
        ],
        check=True,
    )
    movie.replace(take / output)


def caption_grips(take, prefix, fps):
    """Show the actual contact load of each hand, averaged over one camera exposure interval."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    with np.load(take / "telemetry.npz") as data:
        dt = float(data["dt"])
        loads = data["stick_hand_contact_N"]
        release = float(data["stick_release_s"])
    for frame, path in enumerate(sorted(Path(prefix).parent.glob(Path(prefix).name + "*.jpg"))):
        with Image.open(path) as image:
            draw = ImageDraw.Draw(image)
            size = max(14, round(image.width / 47))
            font = ImageFont.truetype("DejaVuSans.ttf", size)
            start, end = (round(t / (fps * dt)) for t in (frame, frame + 1))
            if start >= len(loads):
                caption = "Acoustic decay"
            else:
                left, right = loads[start : max(start + 1, end)].mean(axis=0)
                action = "Release commanded" if frame / fps >= release else "Holding sticks"
                caption = f"{action}    |    Grip load    Left {left:.1f} N    Right {right:.1f} N"
            h = round(size * 1.9)
            draw.rectangle((0, image.height - h, image.width, image.height), fill=(22, 24, 25))
            draw.text((size, image.height - h // 2), caption, anchor="lm", font=font, fill=(248, 247, 243))
            image.save(path, quality=94)


def study_excerpts(events, keyboard):
    """Choose recorded strikes before inspecting their force or microphone levels."""
    if keyboard:
        piano = [e for e in events if e.get("role") == "piano"]
        notes = [e for e in piano if e["voice"] == "E4"]
        if not notes:
            raise ValueError("The piano study requires a recorded E4 strike.")
        separated = [
            e
            for i, e in enumerate(piano)
            if e["voice"] == "E4"
            and (i == 0 or e["time_s"] - piano[i - 1]["time_s"] > 0.15)
            and (i == len(piano) - 1 or piano[i + 1]["time_s"] - e["time_s"] > 0.40)
        ] or notes
        by_accent = sorted(separated, key=lambda e: e["score_accent"])
        pair = [("soft", by_accent[0]), ("accented", by_accent[-1])]
        if pair[0][1]["score_accent"] == pair[1][1]["score_accent"]:
            pair = [("strike", by_accent[0])]
        for speed, before, span in ((1, 0.13, 0.53), (6, 0.09, 2.4)):
            for marking, event in pair:
                title = f"E4 {marking}"
                if (force := event.get("peak_touch_N")) is not None:
                    title += f" · {force:.1f} N peak"
                yield event, "grand", title, speed, before, span
    else:
        for voice, stem, title, slowdown, before in (
            ("violin_1_76", "violin_1", "Violin I plucking E5", 96, 0.011),
            ("ride", "ride", "Ride cymbal", 6, 0.055),
        ):
            event = next(e for e in events if e["voice"] == voice and "role" in e)
            yield event, stem, title, 1, 0.33, 1.25
            yield event, stem, title, slowdown, before, 4.0


def motion_study(take, base, fps, scratch, keyboard=False):
    """Show a real-time strike and a silent slow-motion replay, both at physical scale."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    report = json.loads((take / "performance.json").read_text())
    rate, _ = wavfile.read(take / "jingle-bells.wav", mmap=True)
    gain = min(1.0, 0.94 / max(report["audio_peak"], 1e-9))
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    excerpts, frame_number = [], 0
    if keyboard:
        from review_performance import key_dip_mm

        with np.load(take / "telemetry.npz") as data:
            dt = float(data["dt"])
            index = data["instrument_joints"].tolist().index("key_hinge_43")
            angle = data["instrument_q"][:, index]
    for event, role, title, speed, before, seconds in study_excerpts(report["attacks"], keyboard):
        emission = event["emission_time_s"]
        at = emission - before
        voice = event["voice"]
        if keyboard:
            rest = np.median(angle[round((emission - 0.12) / dt) : round((emission - 0.065) / dt)])
            travel = key_dip_mm(angle, rest)
        n = round(seconds * fps)
        prefix = scratch / "shot-"
        subprocess.run(
            [
                *base,
                "--detail",
                "keyboard" if keyboard else voice,
                "--at",
                str(at),
                "--slowdown",
                str(speed),
                "--frames",
                str(n),
                "--output",
                str(prefix),
            ],
            check=True,
        )
        block = np.zeros((round(n * rate / fps), 2), dtype=np.float32)
        if speed == 1:
            _, stem = wavfile.read(take / "stems" / (role + ".wav"), mmap=True)
            start = round(at * rate)
            section = stem[start : start + len(block)]
            block[: len(section)] = section * gain
            block[:240] *= np.linspace(0, 1, 240)[:, None]
            block[-240:] *= np.linspace(1, 0, 240)[:, None]
        excerpts.append(block)
        for j in range(n):
            with Image.open(scratch / f"shot-{j + 1:04d}.jpg") as frame:
                pen = ImageDraw.Draw(frame)
                label = "Real time · concert microphone solo" if speed == 1 else f"{speed}× slower · silent replay"
                text = f"{title}    |    {label}"
                if keyboard:
                    tick = np.clip((at + j / (speed * fps)) / dt - 1, 0, len(travel) - 1)
                    k = int(tick)
                    dip = travel[k] + (tick - k) * (travel[min(k + 1, len(travel) - 1)] - travel[k])
                    text += f"    |    Key dip {max(0, dip):.1f} mm"
                pen.rectangle((0, frame.height - 40, frame.width, frame.height), fill=(20, 25, 25))
                pen.text((14, frame.height - 33), text, font=font, fill="white")
                frame_number += 1
                frame.save(scratch / f"study-{frame_number:04d}.jpg", quality=94)
    wavfile.write(scratch / "study.wav", rate, np.concatenate(excerpts))
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(scratch / "study-%04d.jpg"),
            "-i",
            str(scratch / "study.wav"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "17",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(scratch / "study.mp4"),
        ],
        check=True,
    )
    output = "piano-key-action.mp4" if keyboard else "string-and-cymbal-motion.mp4"
    (scratch / "study.mp4").replace(take / output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("take", type=Path)
    p.add_argument("--blender", default=os.environ.get("BLENDER", "blender"), help="Blender 4.5 LTS executable")
    p.add_argument("--assets", type=Path, default=Path.home() / ".cache/holiday-concert-render")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--drum-grips", action="store_true", help="Film both hands and their freely moving drumsticks.")
    mode.add_argument("--proof", nargs="+", type=float, metavar="SECOND", help="Render individual shots to proofs/")
    mode.add_argument(
        "--motion-study", action="store_true", help="Film the violin release and cymbal strike at physical scale."
    )
    mode.add_argument(
        "--piano-study",
        action="store_true",
        help="Film a measured key press and release with its travel in millimeters.",
    )
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--engine", choices=("cycles", "eevee"), default="cycles")
    p.add_argument("--samples", type=int, default=16, help="Render samples per pixel")
    args = p.parse_args()
    if min(args.fps, args.samples) < 1 or args.width < 2 or (not args.proof and args.width % 2):
        p.error("Use positive rates and an even width for video encoding.")
    if args.proof and any(not math.isfinite(t) or t < 0 for t in args.proof):
        p.error("Camera times must be finite and nonnegative.")
    take = args.take.resolve()
    frames = 1
    if not args.proof:
        rate, stereo = wavfile.read(take / "jingle-bells.wav", mmap=True)
        frames = math.ceil(len(stereo) * args.fps / rate)
    blender = shutil.which(args.blender)
    if not blender:
        p.error("Set --blender to the Blender 4.5 LTS executable.")
    prepare_lighting(args.assets)
    script = Path(__file__).with_name("studio.py").resolve()
    base = [
        blender,
        "--background",
        "--factory-startup",
        "-noaudio",
        "-t",
        "12",
        "--python-exit-code",
        "8",
        "--python",
        str(script),
        "--",
        str(take),
        "--assets",
        str(args.assets.resolve()),
        "--width",
        str(args.width),
        "--fps",
        str(args.fps),
        "--engine",
        args.engine,
        "--samples",
        str(args.samples),
        "--frames",
        str(frames),
    ]
    if args.proof:
        subprocess.run([*base, "--output", str(take / "proofs"), "--proof", *map(str, args.proof)], check=True)
        return
    with tempfile.TemporaryDirectory(prefix="concert-", dir=take) as scratch:
        if args.motion_study or args.piano_study:
            motion_study(take, base, args.fps, Path(scratch), keyboard=args.piano_study)
            return
        prefix = str(Path(scratch) / "frame-")
        if args.drum_grips:
            base.extend(["--detail", "drum_grips"])
        subprocess.run([*base, "--output", prefix], check=True)
        report = json.loads((take / "performance.json").read_text())
        if args.drum_grips:
            caption_grips(take, prefix, args.fps)
        output = "drum-grips.mp4" if args.drum_grips else "jingle-bells-studio.mp4"
        encode_movie(take, prefix, args.fps, report["audio_peak"], output)


if __name__ == "__main__":
    main()
