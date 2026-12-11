# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure hand contact and stick displacement during a recorded Newton performance."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def measure(take):
    """Compare each handle's measured position against its initial location in its own wrist."""
    result = {}
    score = json.loads((take / "performance.json").read_text())["score"]
    with np.load(take / "telemetry.npz") as data:
        poses = data["stick_and_wrist_xyzw"]
        grips = data["stick_grip_local_m"]
        loads = data["stick_hand_contact_N"]
        pose_hz = float(data["stick_pose_hz"])
        pose_t = np.arange(len(poses)) / pose_hz
        load_t = np.arange(len(loads)) * float(data["dt"])
        release = float(data["stick_release_s"])
    closed_end = release if np.isfinite(release) else np.inf
    for i, side in enumerate(("left", "right")):
        stick, wrist = poses[:, i], poses[:, 2 + i]
        wrist_rotation = Rotation.from_quat(wrist[:, 3:])
        center = Rotation.from_quat(stick[:, 3:]).apply(grips[i]) + stick[:, :3]
        slip = np.linalg.norm(wrist_rotation.inv().apply(center - wrist[:, :3]) - grips[i], axis=1) * 1000
        load = loads[load_t < closed_end, i]
        held = slip[pose_t < closed_end]
        # Distinguish a brief impact deflection from a handle moving well outside its registered grip.
        far = (held > 40).astype(int)
        window = max(1, round(0.10 * pose_hz))
        sustained = (
            np.flatnonzero(np.convolve(far, np.ones(window, dtype=int), mode="valid") == window)
            if len(far) >= window
            else []
        )
        result[side] = dict(
            score=score["drums_" + side],
            first_100ms_beyond_40mm_s=float(pose_t[sustained[0]]) if len(sustained) else None,
            peak_grip_shift_mm=float(np.max(held, initial=0)),
            median_contact_load_N=float(np.median(load)) if len(load) else None,
            hand_contact_fraction=float(np.mean(load > 0.01)) if len(load) else None,
            final_grip_shift_mm=float(slip[-1]),
            final_contact_load_N=float(loads[-1, i]),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    print(json.dumps(measure(parser.parse_args().take), indent=2))
