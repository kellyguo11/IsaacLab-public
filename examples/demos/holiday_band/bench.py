# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Map the exported feedback controller to G1-29 arm motor slots and verify it against a take."""

import argparse
import json
from pathlib import Path

import numpy as np
from controller import StrokeController

# Unitree G1 arm7 SDK ordering, shared by the physical LowState and LowCmd messages.
ARM_AXES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
MOTOR_SLOTS = {
    f"{side}_{axis}_joint": first + i
    for side, first in (("left", 15), ("right", 22))
    for i, axis in enumerate(ARM_AXES)
}


class G1ArmPlayer:
    """One fixture's arm commands. The caller owns the device clock, gains, limits and transport."""

    def __init__(self, plan, role):
        if role not in ("piano", "drums"):
            raise ValueError("Choose piano or drums.")
        self.role = role
        self.dt = 1 / plan["control_hz"]
        self.hands = [StrokeController.from_dict(v) for k, v in plan["hands"].items() if k.startswith(role + "_")]
        self.slots = [MOTOR_SLOTS[name] for hand in self.hands for name in hand.names]
        self.joints = [name for hand in self.hands for name in hand.names]
        self.last_tick = -1

    def step(self, tick, force_n):
        """Return {SDK motor index: position in radians} at consecutive control ticks."""
        if tick != self.last_tick + 1:
            raise ValueError(f"Expected control tick {self.last_tick + 1}, received {tick}.")
        command = np.concatenate([hand.command(tick * self.dt, force_n, self.dt) for hand in self.hands])
        self.last_tick = tick
        return dict(zip(self.slots, command.tolist(), strict=True))

    def write_arm_positions(self, low_cmd, targets):
        """Populate the position fields of an operator-owned Unitree HG LowCmd before CRC and publish."""
        if set(targets) != set(self.slots) or not np.isfinite(list(targets.values())).all():
            raise ValueError("Invalid arm targets for this musician.")
        for slot, angle in targets.items():
            low_cmd.motor_cmd[slot].q = angle


def verify_take(directory):
    """Replay the recorded pad feedback through the very same controller and compare all 21 arm axes."""
    plan = json.loads((directory / "controller.json").read_text())
    players = [G1ArmPlayer(plan, role) for role in ("piano", "drums")]
    with np.load(directory / "telemetry.npz") as data:
        stride = round(1 / (plan["control_hz"] * float(data["dt"])))
        names = list(data["joint_names"])
        columns = [names.index(f"{p.role}/{joint}") for p in players for joint in p.joints]
        expected = data["commanded_rad"][::stride, columns]
        forces = data["index_feedback_force_N"]
        for tick, recorded in enumerate(expected):
            index_force = float(forces[tick * stride - 1]) if tick else 0.0
            targets = [players[0].step(tick, index_force), players[1].step(tick, 0.0)]
            replay = [cmd[slot] for player, cmd in zip(players, targets, strict=True) for slot in player.slots]
            np.testing.assert_allclose(replay, recorded, atol=2e-6, rtol=0, err_msg=f"Control tick {tick}")
    print(f"Reproduced {len(expected)} control ticks on {len(columns)} G1 arm axes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    verify_take(parser.parse_args().take)
