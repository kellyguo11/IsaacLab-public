# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Film one soloist. Only solved impacts or releases can light up a note and excite the microphone."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from motor_camera import Closeup
from motor_policy import SCALE, TOLERANCE, events
from motor_practice import HZ, PRACTICE_KIT, ROLES, STRIDE
from performance_score import LEAD
from PIL import Image, ImageDraw
from radiation import RATE, render_voice
from scipy.io import wavfile
from violin_learning_film import FAINT, GOLD, GREEN, INK, RED, label

FPS = 30
BG = "#101820"
PANEL = "#192631"
BLUE = "#76bafb"
DRUM_NAMES = {38: "Snare", 45: "Tom", 51: "Ride"}
NAMES = {"piano": "Piano", "drums": "Drum kit", "violin": "Violin", "viola": "Viola", "cello": "Cello"}


def name(role, pitch):
    if role == "drums":
        return DRUM_NAMES[pitch]
    return ("C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B")[pitch % 12] + str(pitch // 12 - 1)


class Take:
    def __init__(self, path, camera):
        self.record = json.loads((path / "performance.json").read_text())
        self.role = self.record["role"]
        self.camera = camera
        self.notes = self.record["notes"]
        self.rows = self.record["judgments"]
        self.trials = self.record["trials"]
        with np.load(path / "trace.npz") as z:
            self.force = z["force"]
            self.q = z["q"]
            if (
                camera.role != self.role
                or z["pitches"].tolist() != camera.pitches
                or not np.allclose(camera.home, z["home"])
                or not np.array_equal(camera.ids, z["ids"])
            ):
                raise ValueError("The camera must match the recorded practice station")
        self.plucked = self.role not in ("piano", "drums")
        measured = events(self.force, camera.pitches, self.plucked)
        scored = sorted((r["pitch"], r["time"], r["impulse"]) for r in self.rows if "impulse" in r)
        if not np.allclose(sorted(measured), scored):
            raise ValueError("Contact recording and scored sounds differ")
        self.duration = len(self.force) / HZ
        self.touch = self.force[:, len(camera.pitches) :] if self.role == "piano" else self.force
        self.pressure = abs(self.touch).max(axis=1)
        self.audio = self.render_audio()

    def render_audio(self):
        # The sound path has no MIDI input. Each physical receiver has its own measured excitation.
        samples = np.zeros(len(self.force) * (RATE // HZ))
        for i, voice in enumerate(self.camera.voices):
            closed = None
            if self.role == "piano":
                closed = np.repeat(self.q[:, 7 + 4 * i] < 0.006, STRIDE)
            samples += render_voice(voice, self.force[:, i], HZ, closed, gap=0.055, pluck_loss=3.25)
        return samples

    def frame(self, t, stage, slow=False):
        k = int(np.clip(round(t * HZ / STRIDE) - 1, 0, len(self.q) - 1))
        q = self.q[k]
        image = Image.new("RGB", (1280, 720), BG)
        image.paste(self.camera.image(q), (32, 86))
        d = ImageDraw.Draw(image)
        past = [r for r in self.rows if r["time"] <= t]
        if slow:
            # The close-up isolates one note even if earlier cues in this take were missed.
            hit = next(row for row in self.rows if row["status"] == "HIT")
            past = [hit] if t >= hit["time"] else []
        score = sum(r["points"] for r in past)
        event = past[-1] if past else None
        bpm = round(next(x["bpm"] for x in reversed(self.record["tempo"]) if x["score_s"] <= max(0, t - LEAD)))
        active = event and t - event["time"] < 0.44
        cue = next((n for n in self.notes if n["start"] >= t), self.notes[-1])
        if active:
            cue = min(self.notes, key=lambda n: abs(n["start"] - event["time"]))
        label(d, (32, 23), NAMES[self.role] + ("   /   Pizzicato" if self.plucked else ""), 31, INK, True)
        label(d, (832, 31), stage, 21, GOLD, True, anchor="ra")
        label(d, (864, 30), "ONE NOTE  /  ⅛ SPEED" if slow else f"{bpm} BPM", 19, FAINT, True)
        label(d, (1247, 25), f"{score:+d} pts", 28, GREEN if score >= 0 else RED, True, anchor="ra")
        d.rounded_rectangle((852, 86, 1248, 542), radius=14, fill=PANEL)
        label(d, (878, 109), "SCORE", 16, FAINT, True)
        label(d, (1060, 109), "HEARD", 16, FAINT, True)
        label(d, (878, 137), name(self.role, cue["pitch"]), 38, GOLD, True)
        heard = name(self.role, event["pitch"]) if active and "impulse" in event else "—"
        color = (GREEN if event["points"] > 0 else RED) if active else FAINT
        label(d, (1060, 137), heard, 38, color, True)
        d.line((878, 201, 1220, 201), fill="#354558", width=2)
        if active:
            status = event["status"]
            lag = event.get("ms")
            label(d, (878, 223), f"{status}   {event['points']:+d}", 30, color, True)
            if lag is not None:
                label(d, (1222, 233), f"{lag:+.1f} ms", 20, INK, True, anchor="ra")
            label(d, (878, 275), "Note reward", 20, FAINT)
            label(d, (1222, 275), f"{event['reward']:+.2f}", 21, INK, True, True, anchor="ra")
            label(d, (878, 314), "Impulse / goal", 17, FAINT)
            label(
                d,
                (1222, 314),
                f"{1000 * event.get('impulse', 0):.1f} / {1000 * SCALE[self.role] * cue['velocity']:.1f} mN·s",
                16,
                INK,
                True,
                True,
                anchor="ra",
            )
        else:
            label(d, (878, 226), "Waiting for contact", 23, FAINT, True)
            label(d, (878, 272), "Correct note within ±35 ms = +1", 18, INK)
            label(d, (878, 306), "Reward also grades strike strength.", 17, INK)
        if self.role == "drums":
            for pitch, (_, center, _, _) in PRACTICE_KIT.items():
                x, y = self.camera.project(np.asarray(center))
                x += 32
                y += 120 if pitch == 51 else 86
                shade = color if active and "impulse" in event and event["pitch"] == pitch else PANEL
                d.rounded_rectangle((x - 42, y - 15, x + 42, y + 15), radius=8, fill=shade)
                label(d, (x, y), name(self.role, pitch), 17, INK if shade == PANEL else BG, True, anchor="mm")
        # Show the sound-producing surface at the measured event, even when the hand has moved on.
        if active and "impulse" in event and t - event["time"] < 0.18:
            ix = max(0, round(event["time"] * HZ / STRIDE) - 1)
            x, y = self.camera.point(event["pitch"], self.q[ix])
            x += 32
            y += 86
            radius = 15 + round(130 * (t - event["time"]))
            if 55 < x < 805 and 113 < y < 514:
                d.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=4)
        d.line((878, 357, 1220, 357), fill="#354558", width=2)
        end = min(len(self.force), round(t * HZ))
        recent = self.pressure[max(0, end - 300) : end]
        peak = max(recent, default=0.0)
        label(d, (878, 376), "CONTACT FORCE", 16, BLUE, True)
        label(d, (1222, 374), f"{peak:.2f} N", 18, INK, True, True, anchor="ra")
        d.line((879, 471, 1221, 471), fill="#486175")
        scale = max(1.0, peak)
        line = [
            (880 + i * 340 / 299, 470 - 59 * val / scale)
            for i, val in enumerate(np.pad(recent, (300 - len(recent), 0)))
        ]
        d.line(line, fill=BLUE, width=3)
        if active and "impulse" in event and t - event["time"] < 0.25:
            marker = 1220 - 340 * (t - event["time"]) / 0.25
            d.line((marker, 404, marker, 475), fill=color, width=2)
            label(d, (878, 494), "Peak over 250 ms   •   line = sound", 16, FAINT)
        else:
            label(d, (878, 494), "Peak over the last 250 ms", 16, FAINT)
        phrase = {
            "piano": "Finger presses key   →   hammer hits wire",
            "drums": "Stick hits surface   →   drum or cymbal rings",
        }.get(self.role, "Finger deflects string   →   release sounds the note")
        d.rectangle((32, 497, 831, 542), fill="#1e303d")
        label(d, (432, 509), phrase, 18, INK, True, anchor="ma")
        # A shared horizontal clock places the written cue and its actual outcome on the same line.
        d.rounded_rectangle((32, 562, 1248, 686), radius=12, fill=PANEL)
        label(d, (54, 585), "SCORE", 15, GOLD, True)
        label(d, (54, 641), "PLAYED", 15, FAINT, True)
        cursor = 520
        d.rectangle((cursor - 13, 568, cursor + 13, 679), fill="#304351")
        d.line((cursor, 565, cursor, 683), fill=INK, width=3)
        for n in self.notes:
            x = cursor + 375 * (n["start"] - t)
            if 170 < x < 1197:
                d.rounded_rectangle((x - 39, 576, x + 39, 614), radius=9, fill=GOLD)
                label(d, (x, 595), name(self.role, n["pitch"]), 18, BG, True, anchor="mm")
        for row in past:
            x = cursor + 375 * (row["time"] - t)
            if 170 < x < 1197:
                good = row["points"] > 0
                shade = GREEN if good else RED
                d.ellipse((x - 17, 634, x + 17, 668), fill=shade)
                label(d, (x, 651), "+1" if good else "−1", 16, BG, True, anchor="mm")
        return image


def film(camera, paths, destination):
    takes = [Take(path, camera) for path in paths]
    final = takes[-1]
    count_in_common = min(8, *(len(take.notes) for take in takes))
    if count_in_common == 0 or any(take.notes[:count_in_common] != final.notes[:count_in_common] for take in takes):
        raise ValueError("Compare recordings with the same nonempty opening phrase")
    anchor = next((r["time"] for r in final.rows if r["status"] == "HIT"), None)
    scenes = []
    if anchor is not None:
        scenes.append((final, anchor - 0.20, 3.6, 8, "How a note earns a point"))
    for take in takes:
        title = f"{take.trials:,} practice attempts"
        end = take.duration
        if take.trials == 0:
            title = "0 attempts   /   first 3 cues"
            end = min(end, take.notes[min(2, len(take.notes) - 1)]["start"] + 0.50)
        scenes.append((take, 0, end, 1, title))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        silent = Path(tmp) / "video.mp4"
        writer = imageio_ffmpeg.write_frames(
            str(silent),
            (1280, 720),
            fps=FPS,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            output_params=["-preset", "veryfast"],
        )
        writer.send(None)
        pieces = []
        try:
            for take, start, duration, stretch, stage in scenes:
                frames = round(duration * FPS)
                count = frames * (RATE // FPS)
                track = np.zeros(count)
                if stretch == 1:
                    track[: min(count, len(take.audio))] = take.audio[:count]
                else:
                    # Preserve acoustic pitch and decay while stretching only the visual clock.
                    offset = round((anchor - start) * stretch * RATE)
                    sample = round(anchor * RATE)
                    following = [r["time"] for r in take.rows if "impulse" in r and r["time"] > anchor]
                    end_sample = (
                        round(min(anchor + 0.55, *following) * RATE) if following else sample + round(0.55 * RATE)
                    )
                    tail = take.audio[sample:end_sample]
                    track[offset : offset + len(tail)] = tail
                    fade = min(960, len(tail))
                    track[offset + len(tail) - fade : offset + len(tail)] *= np.linspace(1, 0, fade)
                track[-960:] *= np.linspace(1, 0, 960)
                pieces.append(track)
                for i in range(frames):
                    frame = take.frame(start + i / (FPS * stretch), stage, stretch != 1)
                    writer.send(np.asarray(frame))
            summary = Image.new("RGB", (1280, 720), BG)
            d = ImageDraw.Draw(summary)
            label(d, (100, 85), NAMES[camera.role] + "   /   Same opening phrase", 42, INK, True)
            tempos = [round(item["bpm"]) for item in final.record["tempo"]]
            opening = "eight" if count_in_common == 8 else str(count_in_common)
            subtitle = f"First {opening} cues at {tempos[0]} BPM   •   correct within ±{1000 * TOLERANCE:.0f} ms"
            label(d, (100, 160), subtitle, 24, FAINT)
            columns = (100, 550, 815, 1095)
            for x, title in zip(columns, ("ATTEMPTS", "HITS", "EXTRAS", "POINTS"), strict=True):
                label(d, (x, 260), title, 19, GOLD, True)
            for i, take in enumerate(takes):
                last = take.notes[count_in_common - 1]["start"]
                end = (
                    min(last + 0.40, take.notes[count_in_common]["start"] - 0.12)
                    if len(take.notes) > count_in_common
                    else last + 0.40
                )
                rows = [r for r in take.rows if r["time"] < end]
                values = (
                    f"{take.trials:,}",
                    f"{sum(r['points'] == 1 for r in rows)} / {count_in_common}",
                    sum(r["status"] == "EXTRA" for r in rows),
                    f"{sum(r['points'] for r in rows):+d}",
                )
                for x, value in zip(columns, values, strict=True):
                    label(d, (x, 311 + 64 * i), value, 30, GREEN if take is final else INK, True, True)
            label(
                d,
                (100, 601),
                f"Full tempo test    {final.record['hits']} / {len(final.notes)} hits    •    "
                f"{final.record['extras']} extras    •    {min(tempos)} to {max(tempos)} BPM",
                25,
                INK,
                True,
            )
            for _ in range(3 * FPS):
                writer.send(np.asarray(summary))
            pieces.append(np.zeros(3 * RATE))
        finally:
            writer.close()
            camera.renderer.close()
        audio = np.concatenate(pieces)
        wav = Path(tmp) / "solo.wav"
        audio = audio / max(abs(audio).max(), 1e-10)
        wavfile.write(wav, RATE, np.rint(30000 * np.tanh(2.0 * audio)).astype(np.int16))
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-loglevel",
                "error",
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
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("xml", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("takes", nargs="+", type=Path)
    args = parser.parse_args()
    film(Closeup(args.xml, args.role), args.takes, args.destination)
