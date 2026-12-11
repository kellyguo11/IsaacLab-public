# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Plot tactile force and received sound for repeated notes in a recorded concert."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(take):
    report = json.loads((take / "performance.json").read_text())
    traces = (
        ("E4", "Piano · E4"),
        ("snare", "Snare"),
        ("hi_hat", "Hi-hat"),
        ("kick", "Kick"),
        ("violin_1_76", "Violin I · E5"),
        ("violin_2_55", "Violin II · G3"),
        ("viola_48", "Viola · C3"),
        ("cello_36", "Cello · C2"),
    )
    traces = [(voice, label) for voice, label in traces if any(e["voice"] == voice for e in report["attacks"])]
    if not traces:
        traces = [("E4", "Piano · E4")]
    fig, axes = plt.subplots(
        len(traces), 2, figsize=(11, 1.8 * len(traces)), sharex=True, squeeze=False, layout="constrained"
    )
    fig.suptitle("Jingle Bells   /   dynamics in the recorded take", fontsize=19, fontweight="bold")
    axes[0, 0].set_title("Peak tactile estimate (N)")
    axes[0, 1].set_title("Microphone level over 100 ms (dBFS)")
    for row, (voice, label) in enumerate(traces):
        notes = [e for e in report["attacks"] if e["voice"] == voice and "peak_touch_N" in e]
        time = [e["time_s"] for e in notes]
        force = [e["peak_touch_N"] for e in notes]
        received = [20 * np.log10(max(e["mic_rms_100ms"], 1e-12)) for e in notes]
        for col, values in enumerate((force, received)):
            ax = axes[row, col]
            ax.scatter(time, values, s=26, color=("#22695b", "#a33d36")[col], zorder=3)
            ax.grid(axis="y", color="#dedbd2", linewidth=0.7)
            ax.spines[["right", "top"]].set_visible(False)
            ax.axvspan(
                0.8 + 60 / report["tempo_bpm"] * 32, 0.8 + 60 / report["tempo_bpm"] * 40, color="#e1ede8", zorder=0
            )
            if col == 0:
                ax.set_ylabel(label)
                ax.set_ylim(bottom=0)
            if row == len(traces) - 1:
                ax.set_xlabel("Time in the performance (s)")
    fig.savefig(take / "dynamics.png", dpi=160)
    plt.close(fig)
    plot_pedals(take, report)
    plot_contacts(take)


def plot_pedals(take, report):
    """Compare toe load, hinge travel, and individual dampers in two measured phrases."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    pedals = report.get("piano_pedals", {})
    names = [name for name, windows in pedals.items() if windows]
    if not names:
        (take / "piano-pedals.png").unlink(missing_ok=True)
        return
    fig, axes = plt.subplots(
        3,
        len(names),
        figsize=(6 * len(names), 6.3),
        squeeze=False,
        layout="constrained",
        sharex="col",
        height_ratios=(1, 1, 1.4),
    )
    fig.suptitle("What the pianist’s foot holds", fontsize=18, fontweight="bold")
    with np.load(take / "telemetry.npz") as data:
        dt = float(data["dt"])
        hinges = list(data["instrument_joints"])
        angles = data["instrument_q"][:, [hinges.index(name + "_hinge") for name in names]]
        lifted, keyed = ~data["dampers_closed"], data["key_damper_lift"]
        pedal_names = ("sostenuto", "sustain")
        for col, name in enumerate(names):
            window = pedals[name][0]
            lo = max(0, int((window["start_s"] - 0.20) / dt))
            hi = min(len(lifted), int((window["end_s"] + 0.25) / dt))
            time = np.arange(lo, hi) * dt
            axes[0, col].set_title(name.title())
            axes[0, col].plot(time, data["sole_feedback_N"][lo:hi, pedal_names.index(name)], color="#276954")
            axes[1, col].plot(time, np.rad2deg(angles[lo:hi, col]), color="#315b78")
            for row, title in enumerate(("Toe force (N est.)", "Lever angle (°)")):
                axes[row, col].set_ylabel(title)
                axes[row, col].grid(axis="y", color="#e5e2d9")
                axes[row, col].spines[["top", "right"]].set_visible(False)
            notes = np.array([60, 62, 64, 65, 67]) - 21
            states = np.where(keyed[lo:hi, notes], 2, np.where(lifted[lo:hi, notes], 1, 0))
            axes[2, col].imshow(
                states.T,
                origin="lower",
                aspect="auto",
                interpolation="nearest",
                vmin=0,
                vmax=2,
                extent=(lo * dt, hi * dt, -0.5, 4.5),
                cmap=ListedColormap(["#eeeae2", "#e5ac54", "#276954"]),
            )
            axes[2, col].set_yticks(range(5), ["C4", "D4", "E4", "F4", "G4"])
            axes[2, col].set_xlabel("Concert time (s)")
            for ax in axes[:, col]:
                for x in (window["start_s"], window["end_s"]):
                    ax.axvline(x, ls=":", lw=1, color="#63716b")
    fig.legend(
        handles=[
            Patch(color=color, label=label)
            for color, label in (("#eeeae2", "Damper closed"), ("#e5ac54", "Lifted by pedal"), ("#276954", "Key down"))
        ],
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(take / "piano-pedals.png", dpi=150)
    plt.close(fig)


def plot_contacts(take):
    """Show both sides at the same physics tick for six representative contacts."""
    with np.load(take / "telemetry.npz") as data:
        if "sole_feedback_N" not in data:
            return
        voices = list(data["voices"])
        hands = json.loads((take / "controller.json").read_text())["hands"]
        snare_hand = next(
            i
            for i, side in enumerate(("left", "right"))
            if any(stroke["voice"] == voices.index("snare") for stroke in hands["drums_" + side]["strokes"])
        )
        rows = (
            ("Piano E4", "deformation_m", None, (3, 3), "key", voices.index("E4"), (5, 3)),
            ("Snare", "mallet_deformation_m", snare_hand, (5, 5), "kit", 0, (7, 7)),
            ("Kick", "beater_deformation_m", None, (5, 5), "kick_head", 0, (7, 7)),
            (
                "Cello C2",
                "pick_deformation_m",
                3,
                (6, 12),
                "string",
                voices.index("cello_36") - voices.index("violin_1_55"),
                (7, 12),
            ),
            ("Sostenuto", "sole_deformation_m", 0, (5, 5), "tread", 0, (11, 5)),
            ("Sustain", "sole_deformation_m", 1, (5, 5), "tread", 1, (11, 5)),
        )
        fig, axes = plt.subplots(2, 6, figsize=(13, 4.4), layout="constrained")
        fig.suptitle("Contact on both sides", fontsize=19, fontweight="bold")
        for col, (name, source, i, shape, surface, j, other_shape) in enumerate(rows):
            player = data[source]
            if i is not None:
                player = player[:, i]
            instrument = data[surface + "_deformation_m"][:, j]
            # Select the strongest receiving-side compression while the player also senses touch.
            overlap = instrument.max(axis=1) * (player.max(axis=1) > 0)
            if not overlap.any():
                axes[0, col].set_title(name)
                for ax in axes[:, col]:
                    ax.set_axis_off()
                axes[0, col].text(
                    0.5, 0.5, "No shared contact", ha="center", va="center", transform=axes[0, col].transAxes
                )
                continue
            tick = np.argmax(overlap)
            axes[0, col].set_title(name + "\n" + f"{tick * float(data['dt']):.3f} s", fontsize=12)
            for row, (grid, scale, unit) in enumerate(
                ((player[tick].reshape(shape), 1000, "mm"), (instrument[tick].reshape(other_shape), 1e6, "µm"))
            ):
                ax = axes[row, col]
                values = grid * scale
                ax.imshow(values, cmap="magma", vmin=0, vmax=max(values.max(), 1e-6), interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_xlabel(f"Peak {values.max():.2f} {unit}")
        axes[0, 0].set_ylabel("Player", fontsize=12)
        axes[1, 0].set_ylabel("Instrument", fontsize=12)
        fig.text(
            0.5,
            -0.03,
            "Each panel uses its own depth scale. Both surfaces in a column share a time sample.",
            ha="center",
            fontsize=10,
        )
        fig.savefig(take / "contact-maps.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    plot(parser.parse_args().take)
