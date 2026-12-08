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
    traces = (("E4", "Piano · E4"), ("snare", "Snare"), ("hi_hat", "Hi-hat"), ("kick", "Kick"))
    fig, axes = plt.subplots(4, 2, figsize=(11, 7.5), sharex=True, layout="constrained")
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
            if row == 3:
                ax.set_xlabel("Time in the performance (s)")
    fig.savefig(take / "dynamics.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    plot(parser.parse_args().take)
