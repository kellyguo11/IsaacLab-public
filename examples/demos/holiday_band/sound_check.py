# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fit resonator parameters and compare a concert take with independent acoustic recordings."""

import argparse
import json
import math
import struct
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from radiation import DECAY_RATES, RATE
from scipy.io import wavfile
from scipy.optimize import nnls
from scipy.signal import butter, resample_poly, sosfilt

NOTES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
STRINGS = {"violin": (55, 62, 69, 76), "viola": (48, 55, 62, 69), "cello": (36, 43, 50, 57)}
KIT = {
    "snare": "38-Snare",
    "rack_tom": "45-Tom",
    "floor_tom": "41-FloorTom",
    "hi_hat": "42-HatClosed",
    "ride": "51-RideTip",
    "kick": "36-Kick",
}


def note(midi):
    return NOTES[midi % 12] + str(midi // 12 - 1)


def references(cache):
    """Use a neighboring stopped pitch for fitting and the open string for validation."""
    import imageio_ffmpeg

    cache.mkdir(parents=True, exist_ok=True)
    urls = {}
    for inst, midis in STRINGS.items():
        for midi in midis:
            for shift, tag in ((1, "fit"), (0, "check")):
                filename = f"{inst.title()}.pizz.ff.sul{NOTES[midi % 12]}.{note(midi + shift)}.stereo.aif"
                url = (
                    "https://theremin.music.uiowa.edu/sound%20files/"
                    "MIS%20Pitches%20-%202014/Strings/"  # codespell:ignore mis
                )
                urls[f"{inst}_{midi}_{tag}"] = url + inst.title() + "/" + urllib.parse.quote(filename)

    # A stopped G-sharp on the lowest violin string has very different bridge
    # coupling from an open G. Use an open-string recording from a different violin.
    urls["open_violin_G3_fit"] = (
        "https://raw.githubusercontent.com/sgossner/VSCO-2-CE/440300901dfe9275fd84e0b7763af1f8443ae62e/"
        "Strings/Solo%20Violin/Pizz/LLVln_Pizz_G3_f_RR1.wav"
    )
    for pitch, tag in (("Ds4", "fit"), ("C4", "check")):
        urls["grand_" + tag] = f"https://tonejs.github.io/audio/salamander/{pitch}.mp3"
    for tag, url in urls.items():
        dst = cache / (tag + ".wav")
        if dst.exists():
            continue
        if url.endswith(".wav"):
            urllib.request.urlretrieve(url, dst)
            continue
        raw = cache / (tag + Path(url).suffix)
        urllib.request.urlretrieve(url, raw)
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
                "-y",
                "-i",
                str(raw),
                "-ar",
                str(RATE),
                "-ac",
                "1",
                "-c:a",
                "pcm_f32le",
                str(dst),
            ],
            check=True,
        )
    sf2 = cache / "Black_Pearl_4_LV2.sf2"
    if not all((cache / (k + "_check.wav")).exists() and (cache / (k + "_fit.wav")).exists() for k in KIT):
        if not sf2.exists():
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/x42/avldrums.lv2/9389f16f139410d9a55f9006976bd54cbd8b7806/sf2/Black_Pearl_4_LV2.sf2",
                sf2,
            )
        data = sf2.read_bytes()
        table = data.index(b"shdr")
        length = struct.unpack_from("<I", data, table + 4)[0]
        sample = data.index(b"smpl")
        pcm = np.frombuffer(data, "<i2", count=struct.unpack_from("<I", data, sample + 4)[0] // 2, offset=sample + 8)
        for off in range(table + 8, table + 8 + length, 46):
            name, begin, end, _, _, rate, *_ = struct.unpack_from("<20sIIIIIBbHH", data, off)
            for instrument, key in KIT.items():
                for layer, tag in (("03", "fit"), ("04", "check")):
                    if name.rstrip(b"\0").decode() == key + "-" + layer:
                        wavfile.write(cache / f"{instrument}_{tag}.wav", rate, pcm[begin:end])
    return urls


def mono(path):
    rate, values = wavfile.read(path)
    values = values.astype(float)
    if values.ndim == 2:
        values = values.mean(axis=1)
    if rate != RATE:
        g = math.gcd(rate, RATE)
        values = resample_poly(values, RATE // g, rate // g)
    return trim(values)


def trim(values):
    values = values - np.median(values)
    envelope = np.sqrt(np.convolve(values**2, np.ones(48) / 48, mode="same"))
    start = np.flatnonzero(envelope > 0.015 * envelope.max())[0]
    values = values[max(0, start - 48) :]
    return values / max(np.abs(values).max(), 1e-12)


def fit_profile(wave, midi=None, metal=False):
    # Fit parallel damped resonances from band energy versus time. No sample
    # waveform, recording phase or score event is stored in a radiation profile.
    f0 = 440 * 2 ** ((midi - 69) / 12) if midi is not None else None
    duration = min(4.0, len(wave) / RATE)
    signal = np.pad(wave[: round(duration * RATE)], (0, RATE // 4))
    fft = np.abs(np.fft.rfft(signal[:RATE], n=65536)) ** 2
    frequencies = np.fft.rfftfreq(65536, 1 / RATE)
    groups = []
    if f0 is not None:
        for h in range(1, min(56, int(9000 / f0)) + 1):
            groups.append((f0 * (h - 0.43), f0 * (h + 0.43), h))
        upper = f0 * (groups[-1][2] + 0.48)
        edges = np.geomspace(upper, 18000, 8)
    else:
        edges = np.geomspace(28, 18600, 30)
    groups.extend((lo, hi, 0) for lo, hi in zip(edges[:-1], edges[1:], strict=True))
    bands = []
    for lo, hi, harmonic in groups:
        filt = butter(2, [lo, hi], fs=RATE, btype="bandpass", output="sos")
        filtered = sosfilt(filt, signal)
        nwin = 384
        energy = np.sqrt(np.mean(filtered[: len(filtered) // nwin * nwin].reshape(-1, nwin) ** 2, axis=1))
        peak_at = np.argmax(energy[:16])
        energy = energy[peak_at:]
        t = np.arange(len(energy)) * nwin / RATE
        # Weight quieter parts of the decay while excluding the microphone floor.
        threshold = max(energy.max() * 0.007, 0.00015)
        keep = energy > threshold
        if keep.sum() < 2:
            continue
        weights = 1 / np.sqrt(np.maximum(energy[keep], threshold))
        residues, _ = nnls(np.exp(-t[keep, None] * DECAY_RATES) * weights[:, None], energy[keep] * weights)
        ix = np.flatnonzero((frequencies >= lo) & (frequencies < hi))
        power = fft[ix]
        if harmonic:
            modes = [float(harmonic)]
        else:
            # Broad metal bands contain many resolvable bending modes.
            count = min(len(ix), max(2, min(28 if metal else 14, round((hi - lo) / 20))))
            cdf = np.cumsum(power) / max(power.sum(), 1e-24)
            modes = np.round(np.interp((np.arange(count) + 0.5) / count, cdf, frequencies[ix]), 1).tolist()
        # Remove the analysis filter's delay before assigning the modal attack.
        delay = max(0.0, float(peak_at + 0.5) * nwin / RATE - 1 / (np.pi * (hi - lo)))
        bands.append(
            dict(
                frequencies=modes,
                harmonic=bool(harmonic),
                rise_s=round(delay, 5),
                residues=np.round(residues, 6).tolist(),
            )
        )
    return {"tail_s": round(min(duration + 0.12, 4.0), 3), "rise_s": 0.0015 if midi else 0.00065, "bands": bands}


def fit(cache, destination):
    bank = {k: fit_profile(mono(cache / f"{k}_fit.wav"), metal=k in ("hi_hat", "ride")) for k in KIT}
    bank["grand"] = fit_profile(mono(cache / "grand_fit.wav"), 63)
    for inst, notes in STRINGS.items():
        for midi in notes:
            bank[f"{inst}_{midi}"] = fit_profile(mono(cache / f"{inst}_{midi}_fit.wav"), midi + 1)
    bank["violin_55"] = fit_profile(mono(cache / "open_violin_G3_fit.wav"), 55)
    destination.write_text(json.dumps(bank, separators=(",", ":")) + "\n")


def spectrum(samples):
    """Measure the energy across third-octave bands and the fraction above 2 kHz."""
    from scipy.signal import welch

    fs, density = welch(samples, fs=RATE, nperseg=min(4096, len(samples)), scaling="density")
    edges = 25 * 2 ** (np.arange(30) / 3)
    energy = np.histogram(fs, bins=edges, weights=density)[0]
    energy /= max(energy.sum(), 1e-24)
    centroid = float(np.sum(fs * density) / density.sum())
    treble = float(density[fs >= 2000].sum() / density.sum())
    return energy, centroid, treble


def pitch(samples, midi):
    """Estimate the fundamental by normalized autocorrelation near the expected register."""
    start = round(0.015 * RATE)
    signal = samples[start : start + round(0.12 * RATE)]
    frequency = 440 * 2 ** ((midi - 69) / 12)
    lags = np.arange(round(RATE / (frequency * 1.18)), round(RATE / (frequency * 0.84)) + 1)
    scores = np.array(
        [
            np.dot(signal[k:], signal[:-k]) / max(np.linalg.norm(signal[k:]) * np.linalg.norm(signal[:-k]), 1e-12)
            for k in lags
        ]
    )
    i = scores.argmax()
    lag = float(lags[i])
    if 0 < i < len(scores) - 1:
        a, b, c = scores[i - 1 : i + 2]
        lag += 0.5 * (a - c) / (a - 2 * b + c)
    return round(RATE / lag, 1)


def concert_excerpt(take, report, role, voice):
    """Choose the most isolated scored event before inspecting its waveform."""

    def belongs(event):
        name = event["voice"]
        return name == role or name.startswith(role + "_") or (role == "grand" and name[0].isupper())

    events = sorted(filter(belongs, report["attacks"]), key=lambda e: e["mic_arrival_s"])
    choices = []
    for i, event in enumerate(events):
        if event["voice"] != voice or "score_accent" not in event:
            continue
        start = event["mic_arrival_s"]
        before = start - events[i - 1]["mic_arrival_s"] if i else start
        after = (events[i + 1]["mic_arrival_s"] if i + 1 < len(events) else report["duration_s"] + 2) - start
        quality = (min(1.2, after), min(0.6, before), event["score_accent"])
        if after > 0.12:
            choices.append((quality, start, min(1.4, after - 0.015)))
    if not choices:
        return None
    _, start, length = max(choices)
    rate, stem = wavfile.read(take / "stems" / (role + ".wav"), mmap=True)
    if rate != RATE:
        raise ValueError(f"Expected {RATE} Hz stem for {role}")
    return start, trim(stem[round(start * RATE) : round((start + length) * RATE)].mean(axis=1).astype(float))


def same_pitch(take, report, review):
    """Compare a hammer strike and pizzicato at the same pitch and listening level."""
    clips = [
        concert_excerpt(take, report, role, voice) for role, voice in (("grand", "D4"), ("violin_1", "violin_1_62"))
    ]
    if any(clip is None for clip in clips):
        return ""
    count = min(round(0.85 * RATE), *(len(clip[1]) for clip in clips))
    samples = [clip[1][:count].copy() for clip in clips]
    for x in samples:
        x /= np.sqrt(np.mean(x**2))
        x[-240:] *= np.linspace(1, 0, 240)
    phrase = np.concatenate([samples[0], np.zeros(round(0.3 * RATE)), samples[1]])
    wavfile.write(review / "piano-violin-D4.wav", RATE, np.int16(phrase * (29000 / np.abs(phrase).max())))
    return (
        "<h2>The same D4 on piano and violin</h2><p>First the piano hammer, then violin I plucking its open D. "
        f"The strikes come from {clips[0][0]:.2f} s and {clips[1][0]:.2f} s in the concert.</p>"
        '<audio aria-label="Piano and violin on D4" controls src="piano-violin-D4.wav"></audio>'
    )


def compare(take, cache):
    from html import escape

    review = take / "sound-check"
    review.mkdir(exist_ok=True)
    report = json.loads((take / "performance.json").read_text())
    urls = references(cache)
    license_file = cache / "AVL-Drumkits-README.txt"
    if not license_file.exists():
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/x42/avldrums.lv2/9389f16f139410d9a55f9006976bd54cbd8b7806/sf2/README",
            license_file,
        )
    (review / license_file.name).write_bytes(license_file.read_bytes())
    rows = [
        ("Grand piano", "grand", "C4", "grand", 60),
        ("Snare", "snare", "snare", "snare", None),
        ("Rack tom", "rack_tom", "rack_tom", "rack_tom", None),
        ("Floor tom", "floor_tom", "floor_tom", "floor_tom", None),
        ("Closed hi-hat", "hi_hat", "hi_hat", "hi_hat", None),
        ("Ride cymbal", "ride", "ride", "ride", None),
        ("Kick", "kick", "kick", "kick", None),
        ("Violin I", "violin_1", "violin_1_76", "violin_76", 76),
        ("Violin II", "violin_2", "violin_2_55", "violin_55", 55),
        ("Viola", "viola", "viola_48", "viola_48", 48),
        ("Cello", "cello", "cello_36", "cello_36", 36),
    ]
    result = {}
    html = []
    for label, role, voice, ref, midi in rows:
        solo = concert_excerpt(take, report, role, voice)
        if solo is None:
            continue
        start, actual = solo
        rate = RATE
        reference = mono(cache / (ref + "_check.wav"))
        n = min(len(actual), len(reference), round(1.4 * rate))
        pair = [x[:n].copy() for x in (actual, reference)]
        features = [spectrum(x) for x in pair]
        similarity = float(np.sqrt(features[0][0] * features[1][0]).sum())
        metrics = dict(
            voice=voice,
            time_s=round(start, 4),
            duration_s=round(n / rate, 4),
            spectral_overlap=round(similarity, 3),
            energy_above_2khz=[round(x[2], 4) for x in features],
            energy_centroid_hz=[round(x[1]) for x in features],
        )
        metrics["half_energy_ms"] = [
            round(float(np.searchsorted(np.cumsum(x**2), np.sum(x**2) / 2)) * 1000 / rate, 1) for x in pair
        ]
        if midi is not None:
            metrics["fundamental_hz"] = [pitch(x, midi) for x in pair]
        for x in pair:
            x *= 1 / max(np.sqrt(np.mean(x**2)), 1e-12)
        gain = 0.9 / max(np.abs(x).max() for x in pair)
        controls = []
        for tag, x in zip(("simulated", "reference"), pair, strict=True):
            x[-240:] *= np.linspace(1, 0, 240)
            filename = role + "-" + tag + ".wav"
            wavfile.write(review / filename, rate, np.int16(32767 * gain * x))
            controls.append(
                f'<td><audio aria-label="{label} {tag}" controls preload="none" src="{filename}"></audio></td>'
            )
        source = urls.get(ref + "_check", "https://github.com/x42/avldrums.lv2/tree/master/sf2")
        metrics["reference"] = source
        result[role] = metrics
        desc = (f"{note(midi)} · " if midi is not None else "") + f"{start:.2f} s"
        html.append(
            f'<tr><th scope="row">{label}<small>{desc}</small></th>{"".join(controls)}'
            f'<td>{similarity:.2f}<small><a href="{escape(source)}">Source</a></small></td></tr>'
        )
    (review / "measurements.json").write_text(json.dumps(result, indent=2) + "\n")
    (review / "index.html").write_text(
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Jingle Bells | instrument sound check</title>
<style>body{margin:3rem auto;padding:0 1rem;max-width:64rem;background:#faf8f1;color:#252922;font:17px/1.5 system-ui}
h1,h2{font-family:Georgia,serif}table{border-collapse:collapse;width:100%}th,td{text-align:left;
padding:.55rem;border-bottom:1px solid #bfc6b6}
small{display:block;font-weight:normal;color:#565e50}audio{width:min(27vw,220px)}a{color:#1d6149}</style>
<h1>Jingle Bells · instrument sound check</h1><p>Compare a solo from the concert with a recording of the same
instrument.
The string quartet plays pizzicato. Each pair has matching duration and RMS level so you can compare the tone and
attack.
The film preserves the original concert dynamics.</p><table><thead><tr><th>Instrument</th>
<th>Concert simulation</th>
<th>Acoustic recording</th><th>Spectral overlap</th></tr></thead><tbody>"""
        + "".join(html)
        + "</tbody></table>"
        + same_pitch(take, report, review)
        + """
<p>Overlap measures shared energy across third-octave bands on a scale of 0 to 1. It does not measure perceptual
realism. The comparison uses separate reference notes or stroke layers from those used to fit the resonances.
The excerpts come from the audience microphone stems and may include a preceding note’s decay.</p>
<p>Recordings by the University of Iowa Electronic Music Studios (strings), Glen MacArthur, Black Pearl kit,
AVL Drumkits (drums, CC BY-SA with the author's audio works exception), and Alexander Holm, Salamander Grand Piano
(piano, CC BY 3.0). The reference clips were trimmed, converted to mono and level matched.
The modified kit excerpts retain <a href="https://creativecommons.org/licenses/by-sa/3.0/">CC BY-SA 3.0</a>.
<a href="AVL-Drumkits-README.txt">AVL Drumkits credits and license</a>.</p>
<p><a href="../jingle-bells-studio.mp4">Full concert</a> · <a href="../soft-and-strong.wav">Soft and strong
strokes</a> ·
<a href="measurements.json">Measurements</a></p></html>"""
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    parser.add_argument("--references", type=Path, default=Path.home() / ".cache" / "holiday-band-references")
    parser.add_argument("--fit", action="store_true", help="Refit and replace the checked-in radiation coefficients.")
    args = parser.parse_args()
    if args.fit:
        references(args.references)
        fit(args.references, Path(__file__).with_name("radiation_modes.json"))
    comparison = compare(args.take, args.references)
    print(f"Compared {len(comparison)} voices. Open {args.take / 'sound-check' / 'index.html'}.")
