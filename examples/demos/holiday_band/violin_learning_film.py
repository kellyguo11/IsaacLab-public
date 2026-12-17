# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Render an original rhythm-game film from measured Agile violin checkpoint rollouts."""

import argparse
import json
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import mujoco
import numpy as np
from acoustics import receive
from agile_audition import sources
from agile_score_policy import PlayingArm, grade
from performance_score import read_score
from PIL import Image, ImageDraw, ImageFont
from radiation import RATE, render_voice
from scipy.io import wavfile
from shared_violin import PITCHES, VIOLINS
from violin_scene import visual_violin

W, H, FPS = 1280, 720, 30
BG = "#0c1420"
PANEL = "#141f2a"
INK = "#f4eee1"
FAINT = "#a6b3b8"
SUB = "#768894"
GREEN = "#77efce"
GOLD = "#ffc784"
RED = "#ff8d92"
PAIR = (GREEN, GOLD)
PITCH_NAMES = ("G3", "D4", "A4", "E5")
STATION_NAMES = ("Violin I", "Violin II")
FILMED = (0, 2, 6, 288)
PHASES = ("Untrained", "First contact", "More strings", "Trained", "New score")
PLAY_TOP, STRIKE = 192, 524
FIELDS = ((56, 422), (453, 819))
TOLERANCE = 0.035


@lru_cache(maxsize=32)
def font(size, bold=False, mono=False):
    family = "DejaVuSansMono" if mono else "DejaVuSans"
    return ImageFont.truetype(f"{family}{'-Bold' if bold else ''}.ttf", size)


def label(draw, xy, value, size, fill=INK, bold=False, mono=False, anchor="la"):
    draw.text(xy, str(value), font=font(size, bold, mono), fill=fill, anchor=anchor)


class PlayerCamera:
    def __init__(self, xml):
        arm = PlayingArm(xml, VIOLINS[0])
        self.home = arm.home
        root = ET.parse(xml).getroot()
        compiler = root.find("compiler")
        compiler.set("meshdir", str((xml.parent / compiler.get("meshdir")).resolve()))
        ET.SubElement(
            root.find("asset"),
            "texture",
            type="skybox",
            builtin="gradient",
            rgb1=".30 .37 .43",
            rgb2=".12 .17 .22",
            width="256",
            height="1024",
        )
        visual_violin(root, concert_geometry=True)
        scene = root.find("worldbody")
        ET.SubElement(scene, "light", pos="1 -1.4 2.4", dir="-.5 .7 -.7", diffuse=".8 .77 .68", castshadow="false")
        ET.SubElement(scene, "light", pos="-.6 .9 1.85", dir=".5 -.7 -.5", diffuse=".52 .65 .72", castshadow="false")
        ET.SubElement(scene, "geom", type="plane", size="4 4 .05", rgba=".12 .16 .19 1", group="1")
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.model.vis.headlight.ambient[:] = [0.45, 0.47, 0.49]
        self.model.vis.headlight.diffuse[:] = [0.7, 0.68, 0.66]
        self.model.vis.rgba.haze[:] = [0.22, 0.27, 0.30, 1.0]
        self.data = mujoco.MjData(self.model)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [0.12, 0.12, 1.17]
        self.camera.azimuth = 125
        self.camera.elevation = -46
        self.camera.distance = 0.72
        self.renderer = mujoco.Renderer(self.model, height=246, width=376)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        # Native hinge order is the same registration used by the Newton practice builder.
        self.ids = self.model.jnt_qposadr[self.model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE]

    def image(self, q):
        self.data.qpos[:] = self.home
        self.data.qpos[self.ids] = q[: len(self.ids)]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.options)
        return Image.fromarray(self.renderer.render())


def read_take(directory, score, end=None):
    title = score.stem.removesuffix("-pizzicato").removesuffix("-backbeat").replace("-", " ").title()
    take = {"title": title, "lanes": [], "judgments": []}
    for k, desk in enumerate(VIOLINS):
        path = directory / desk
        record = json.loads((path / "evaluation.json").read_text())
        if record["desk"] != desk or record["score"] != score.name:
            raise ValueError("The recorded part must match the displayed score")
        channel = record.get("selected_channel")
        parts, _, duration = read_score(score, selected_part=(channel - 1, desk) if channel is not None else None)
        take["duration"] = duration if end is None else min(duration, end)
        events = record["events"]
        hits, extra = grade(parts[desk], events)
        notes = []
        for n, hit in zip(parts[desk], hits, strict=True):
            if n.start + 0.12 >= take["duration"]:
                continue
            notes.append(n)
            if hit is None:
                take["judgments"].append((n.start + 0.12, k, n.pitch, "MISS", -1, None))
            else:
                dt = hit[1] - n.start
                precise = abs(dt) <= TOLERANCE
                take["judgments"].append(
                    (
                        hit[1],
                        k,
                        n.pitch,
                        "HIT" if precise else "LATE" if dt > 0 else "EARLY",
                        1 if precise else -1,
                        1000 * dt,
                    )
                )
        take["judgments"].extend(
            (events[i][1], k, events[i][0], "EXTRA", -1, None) for i in extra if events[i][1] < take["duration"]
        )
        with np.load(path / "contacts.npz") as z:
            take["lanes"].append(dict(notes=notes, q=z["joint_q"], qhz=int(z["joint_rate"])))
    take["judgments"].sort()
    take["total"] = sum(len(lane["notes"]) for lane in take["lanes"])
    return take


def audio_for(directory, backing, duration):
    count = round(duration * 1200)
    stereo = np.zeros((count * (RATE // 1200), 2))
    roles = VIOLINS if backing is None else (*VIOLINS, "piano", "drums", "viola", "cello")
    for role in roles:
        principal = role in VIOLINS
        path = directory / role if principal else backing / role
        piano = role == "piano"
        with np.load(path / ("piano-contact.npz" if piano else "contacts.npz")) as z:
            voices, station = sources(role)
            force = z["wire_force" if piano else "force"][:count]
            dampers = z["closed"][:count] if piano else None
            for i, (v, f) in enumerate(zip(voices, force.T, strict=True)):
                f = np.pad(f, (0, count - len(f)))
                if np.max(np.abs(f)) < 0.035:
                    continue
                closed = (
                    None if dampers is None else np.pad(dampers[:, i], (0, count - len(dampers)), constant_values=True)
                )
                dry = render_voice(v, f, 1200, closed)
                receive(
                    stereo, (1.0 if principal else 0.36) * dry, np.asarray(v.source) + [0, station, 0], (2.3, 0, 1.3)
                )
    # Short fades join takes without clicks and preserve one common gain across the film.
    fade = round(0.12 * RATE)
    stereo[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return stereo


def lane_x(desk, pitch):
    x0, x1 = FIELDS[desk]
    return round(x0 + (PITCHES.index(pitch) + 0.5) * (x1 - x0) / 4)


def board(take, t, stage, view):
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((32, 114, 842, 601), radius=20, fill=PANEL)
    label(d, (38, 23), "AGILE ONE SN   /   VIOLIN TRAINING", 15, GREEN, True, True)
    label(d, (36, 42), take["title"], 44, INK, True)
    label(
        d,
        (834, 78),
        ("CONTACT AUDIO  /  FIXED BACKING" if take.get("backing", True) else "VIOLIN CONTACT AUDIO"),
        14,
        FAINT,
        False,
        True,
        "ra",
    )
    d.rounded_rectangle((869, 22, 1248, 95), radius=14, fill="#1c2b37")
    label(d, (888, 29), PHASES[stage], 23, INK, True)
    count = FILMED[min(stage, 3)]
    label(d, (889, 63), f"{count} training notes  /  shared weights", 14, FAINT, False, True)
    judgments = [event for event in take["judgments"] if event[0] <= t]
    for k, lane in enumerate(take["lanes"]):
        x0, x1 = FIELDS[k]
        c = PAIR[k]
        label(d, (x0, 131), STATION_NAMES[k], 25, c, True)
        right = sum(e[4] > 0 for e in judgments if e[1] == k)
        label(d, (x1, 147), f"{right} / {len(lane['notes'])}", 16, FAINT, False, True, "ra")
        d.rectangle((x0, PLAY_TOP, x1, STRIKE + 3), fill="#101a27")
        for j, p in enumerate(PITCHES):
            x = lane_x(k, p)
            d.line((x, PLAY_TOP, x, STRIKE), fill="#2a3948", width=1)
            label(d, (x, 550), PITCH_NAMES[j], 17, c, True, True, "ma")
        for offs in (0.5, 1, 1.5):
            y = STRIKE - offs * 205
            d.line((x0, y, x1, y), fill="#27323f", width=1)
        d.line((x0, STRIKE, x1, STRIKE), fill=c, width=3)
        for n in lane["notes"]:
            y = STRIKE - (n.start - t) * 205
            if y < PLAY_TOP + 7 or y > STRIKE + 3:
                continue
            x = lane_x(k, n.pitch)
            d.rounded_rectangle((x - 22, y - 8, x + 22, y + 6), radius=6, fill=c)
            d.line((x - 13, y - 3, x + 13, y - 3), fill="#384c52", width=2)
        recent = [e for e in judgments if e[1] == k]
        if recent:
            at, _, p, word, points, ms = recent[-1]
            age = t - at
            if age < 0.5:
                x = lane_x(k, p)
                col = c if points > 0 else RED
                radius = round(11 + 30 * age)
                d.ellipse((x - radius, STRIKE - radius, x + radius, STRIKE + radius), outline=col, width=2)
                label(
                    d,
                    ((x0 + x1) // 2, 174),
                    f"{word}  {points:+d}" + (f"   {ms:+.1f} ms" if ms is not None else ""),
                    14,
                    col,
                    True,
                    True,
                    "ma",
                )
    label(d, (56, 579), "Release the matching string at the line.", 14, FAINT)
    d.rounded_rectangle((864, 114, 1248, 601), radius=17, fill=PANEL)
    canvas.paste(view, (868, 119))
    d.rectangle((868, 340, 1243, 369), fill="#111c28")
    active = int(t >= take["duration"] / 2)
    label(d, (882, 346), f"{STATION_NAMES[active].upper()}   /   NEWTON REPLAY", 13, PAIR[active], True, True)
    label(d, (884, 386), "POINTS", 15, FAINT, True, True)
    total = sum(e[4] for e in judgments)
    label(d, (881, 404), str(total), 62, INK if total >= 0 else RED, True)
    label(d, (1227, 439), f"/ {take['total']}", 25, FAINT, False, True, "ra")
    d.line((885, 494, 1225, 494), fill="#31404c")
    label(d, (886, 512), "Correct string within 35 ms", 16, GREEN)
    label(d, (1226, 512), "+1", 17, GREEN, True, True, "ra")
    label(d, (886, 548), "Miss, off-time or extra", 16, RED)
    label(d, (1226, 548), "-1", 17, RED, True, True, "ra")
    label(d, (36, 626), "CHECKPOINT", 13, FAINT, True, True)
    for j, name in enumerate(("Start", "2 notes", "6 notes", "288 notes", "Transfer")):
        x = 39 + j * 244
        d.rounded_rectangle((x, 658, x + 223, 662), radius=2, fill=PAIR[0] if j <= stage else "#2b3948")
        label(d, (x, 673), name, 17, INK if j == stage else FAINT, j == stage)
    return canvas


def result_screen(rows):
    image = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(image)
    label(d, (72, 53), "AGILE ONE SN   /   VIOLIN DUET", 18, GREEN, True, True)
    label(d, (68, 96), "Checkpoint results", 48, INK, True)
    audition = rows[0][1]
    label(
        d,
        (73, 180),
        f"{audition['title']}  •  identical {audition['total']}-note audition at each checkpoint",
        21,
        FAINT,
    )
    for x, word in [(77, "TRAINING NOTES"), (467, "PRECISE HITS"), (762, "PENALTIES"), (1050, "POINTS")]:
        label(d, (x, 255), word, 17, FAINT, True, True)
    for i, (count, take) in enumerate(rows):
        y = 300 + i * 58
        d.line((73, y - 12, 1197, y - 12), fill="#31404c")
        hits = sum(e[4] > 0 for e in take["judgments"])
        pen = len(take["judgments"]) - hits
        for x, value in [(79, count), (468, f"{hits} / {take['total']}"), (764, pen), (1053, hits - pen)]:
            label(d, (x, y), value, 32, GREEN if hits == take["total"] and pen == 0 else INK, True, True)
    label(
        d,
        (74, 620),
        (
            "Audio follows contact. The other four players supply the same backing for each attempt."
            if audition.get("backing", True)
            else "Audio follows the measured releases of the two violins."
        ),
        19,
        FAINT,
    )
    return image


def film(
    xml,
    root,
    scores,
    backing,
    destination,
    preview=None,
    audition="lightly-row-backbeat",
    transfer="jingle-bells-pizzicato",
):
    paths = [root / "replay" / f"{n:03}" for n in FILMED] + [root / "test" / transfer]
    names = [audition] * len(FILMED) + [transfer]
    takes = [
        read_take(p, scores / (name + ".mid"), end=9.05 if i == 4 else None)
        for i, (p, name) in enumerate(zip(paths, names, strict=True))
    ]
    for take in takes:
        take["backing"] = backing is not None
    camera = PlayerCamera(xml)
    if preview:
        take = takes[-2]
        t = min(3.15, take["duration"] / 3)
        board(take, t, 3, camera.image(take["lanes"][0]["q"][round(t * 120) - 1])).save(preview)
        camera.renderer.close()
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoder = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmp:
        silent = Path(tmp) / "frames.mp4"
        writer = imageio_ffmpeg.write_frames(
            str(silent),
            (W, H),
            fps=FPS,
            codec="libx264",
            quality=7,
            macro_block_size=1,
            output_params=["-preset", "veryfast"],
        )
        writer.send(None)
        audio = []
        try:
            for i, (take, path, title) in enumerate(zip(takes, paths, names, strict=True)):
                frames = round(take["duration"] * FPS)
                for f in range(frames):
                    t = f / FPS
                    lane = take["lanes"][int(t >= take["duration"] / 2)]
                    q = lane["q"][np.clip(round(t * lane["qhz"]) - 1, 0, len(lane["q"]) - 1)]
                    writer.send(np.asarray(board(take, t, i, camera.image(q))))
                section = audio_for(path, backing / title if backing is not None else None, take["duration"])
                needed = frames * (RATE // FPS)
                audio.append(np.pad(section[:needed], ((0, max(0, needed - len(section))), (0, 0))))
            rows = dict(zip(FILMED, takes[: len(FILMED)], strict=True))
            rows[8] = read_take(root / "replay/008", scores / (audition + ".mid"))
            summary = np.asarray(result_screen(sorted(rows.items())))
            for _ in range(4 * FPS):
                writer.send(summary)
            audio.append(np.zeros((4 * RATE, 2)))
        finally:
            writer.close()
            camera.renderer.close()
        track = np.concatenate(audio)
        wav = Path(tmp) / "audio.wav"
        wavfile.write(wav, RATE, np.rint(track * (0.92 * 32767 / max(np.max(np.abs(track)), 1e-12))).astype(np.int16))
        subprocess.run(
            [
                encoder,
                "-v",
                "error",
                "-y",
                "-i",
                str(silent),
                "-i",
                str(wav),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(destination),
            ],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("xml", "recordings", "scores", "backing", "mp4"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--audition", default="lightly-row-backbeat", help="Stem of the repeated audition MIDI file")
    parser.add_argument("--transfer", default="jingle-bells-pizzicato", help="Stem of the transfer MIDI file")
    parser.add_argument("--duet-only", action="store_true", help="Render the two violin signals alone")
    options = parser.parse_args()
    film(
        options.xml,
        options.recordings,
        options.scores,
        None if options.duet_only else options.backing,
        options.mp4,
        options.preview,
        options.audition,
        options.transfer,
    )
