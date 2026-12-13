# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Import named MusicXML parts into the ensemble performance score."""

import io
import re
import xml.etree.ElementTree as ET

import mido
from performance_score import PERCUSSION


def assign_kit_pitches(root):
    # music21 imports unpitched noteheads without preserving each note's GM kit ID.
    # Encode the published midi-unpitched assignment before expanding written repeats.
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    for declaration in root.findall("part-list/score-part"):
        sounds = {
            m.get("id"): int(m.findtext("midi-unpitched")) - 1
            for m in declaration.findall("midi-instrument")
            if m.find("midi-unpitched") is not None
        }
        part = next((p for p in root.findall("part") if p.get("id") == declaration.get("id")), None)
        if part is None:
            continue
        heads = [n for n in part.iter("note") if n.find("unpitched") is not None]
        for note in heads:
            identifier = note.find("instrument")
            assigned = sounds.get(identifier.get("id")) if identifier is not None else None
            if identifier is None and len(sounds) == 1:
                assigned = next(iter(sounds.values()))
            if assigned not in PERCUSSION:
                raise ValueError("An unpitched note needs a supported MusicXML midi-unpitched instrument assignment.")
            head = note.find("unpitched")
            head.clear()
            head.tag = "pitch"
            step = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")[assigned % 12]
            ET.SubElement(head, "step").text = step[0]
            if len(step) == 2:
                ET.SubElement(head, "alter").text = "1"
            ET.SubElement(head, "octave").text = str(assigned // 12 - 1)
            if identifier is not None:
                note.remove(identifier)
        if heads:
            for item in list(declaration):
                if item.tag in ("midi-instrument", "score-instrument", "midi-device"):
                    declaration.remove(item)
            proxy = ET.SubElement(declaration, "score-instrument", id=declaration.get("id") + "-playback")
            ET.SubElement(proxy, "instrument-name").text = "Piano"


def import_musicxml(source, destination):
    """Read a named ensemble arrangement and preserve its distinct desks in standard MIDI."""
    from music21 import converter, instrument, midi

    data = converter.ArchiveManager(source).getData() if source.suffix.lower() == ".mxl" else source.read_bytes()
    root = ET.fromstring(data)
    if any(el.tag.rsplit("}", 1)[-1] == "pedal" or any(k.endswith("-pedal") for k in el.attrib) for el in root.iter()):
        raise ValueError("Use MIDI CC64/CC66 for a score with pedal notation.")
    assign_kit_pitches(root)
    score = converter.parseData(ET.tostring(root, encoding="unicode"), format="musicxml")
    desks = {
        "piano": 0,
        "grandpiano": 0,
        "pianoforte": 0,
        "violini": 1,
        "violin1": 1,
        "firstviolin": 1,
        "violinii": 2,
        "violin2": 2,
        "secondviolin": 2,
        "viola": 3,
        "cello": 4,
        "violoncello": 4,
        "drums": 9,
        "drumkit": 9,
        "drumset": 9,
        "percussion": 9,
    }
    tracks = {}
    for number, part in enumerate(score.parts):
        name = part.partName or part.id
        desk = re.sub(r"[^a-z0-9]", "", str(name).lower())
        if desk not in desks:
            raise ValueError(f"Unassigned MusicXML part {name!r}. Name the part after its ensemble player.")
        # Two violins share a General MIDI program, so preserve the identity of each staff.
        tag = f"Desk {number + 1}"
        tracks[tag] = (desks[desk], str(name))
        instruments = list(part.recurse().getElementsByClass(instrument.Instrument))
        if not instruments:
            default = instrument.Instrument()
            part.insert(0, default)
            instruments.append(default)
        for item in instruments:
            item.partName = tag
            item.instrumentName = tag
        part.partName = tag
    performance = mido.MidiFile(file=io.BytesIO(midi.translate.streamToMidiFile(score).writestr()))
    for track in performance.tracks:
        if not any(msg.type in ("note_on", "note_off") for msg in track):
            continue
        channel, name = tracks[track.name]
        track.name = name
        for msg in track:
            if msg.type == "pitchwheel" and msg.pitch:
                raise ValueError(f"Microtonal pitch bends are outside the learned range of {name}")
            if hasattr(msg, "channel"):
                msg.channel = channel
    performance.save(destination)
