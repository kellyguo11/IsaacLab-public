# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Map the exported feedback controller to G1-29 arm motor slots and verify it against a take."""

import argparse
import json
from pathlib import Path

import numpy as np
from controller import PedalController, StrokeController, drum_finger_command

# Unitree G1 arm7 SDK ordering, shared by the physical LowState and LowCmd messages.
ARM_AXES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
MOTOR_SLOTS = {
    f"{side}_{axis}_joint": first + i
    for side, first in (("left", 15), ("right", 22))
    for i, axis in enumerate(ARM_AXES)
}


MOTOR_SLOTS["right_ankle_pitch_joint"] = 10
MOTOR_SLOTS["left_ankle_pitch_joint"] = 4
ROLES = ("piano", "drums", "violin_1", "violin_2", "viola", "cello")


class G1ArmPlayer:
    """One fixture's arm commands. The caller owns the device clock, gains, limits and transport."""

    def __init__(self, plan, role):
        if role not in ROLES:
            raise ValueError(f"Choose one of {ROLES}.")
        self.role = role
        self.dt = 1 / plan["control_hz"]
        self.hands = [
            (
                PedalController(v["joints"], v["windows_s"], v["up_rad"], v["down_rad"])
                if v.get("kind") == "pedal"
                else StrokeController.from_dict(v)
            )
            for k, v in plan["hands"].items()
            if k == role or k.startswith(role + "_")
        ]
        self.slots = [MOTOR_SLOTS[name] for hand in self.hands for name in hand.names]
        self.joints = [name for hand in self.hands for name in hand.names]
        self.holding_effort = {
            MOTOR_SLOTS[name.rsplit("/", 1)[-1]]: torque
            for name, torque in plan.get("holding_effort_Nm", {}).items()
            if name.startswith(role + "/") and name.rsplit("/", 1)[-1] in self.joints
        }
        self.last_tick = -1

    def step(self, tick, force_n, *, stick_trim_rad=None):
        """Return {SDK motor index: position in radians} at consecutive control ticks."""
        if tick != self.last_tick + 1:
            raise ValueError(f"Expected control tick {self.last_tick + 1}, received {tick}.")
        forces = np.atleast_1d(force_n)
        if len(forces) != len(self.hands):
            raise ValueError(f"Expected {len(self.hands)} contact input(s) for {self.role}")
        command = np.concatenate(
            [hand.command(tick * self.dt, force, self.dt) for hand, force in zip(self.hands, forces, strict=True)]
        )
        if stick_trim_rad is not None:
            trim = np.asarray(stick_trim_rad)
            if self.role != "drums" or trim.shape != (2, 7) or not np.isfinite(trim).all():
                raise ValueError("Two seven-axis stick tracking corrections are required for the drummer.")
            command[:14] += trim.ravel()
        self.last_tick = tick
        return dict(zip(self.slots, command.tolist(), strict=True))

    def write_arm_positions(self, low_cmd, targets):
        """Populate the position fields of an operator-owned Unitree HG LowCmd before CRC and publish."""
        if set(targets) != set(self.slots) or not np.isfinite(list(targets.values())).all():
            raise ValueError("Invalid arm targets for this musician.")
        for slot, angle in targets.items():
            low_cmd.motor_cmd[slot].q = angle
            if slot in self.holding_effort:
                low_cmd.motor_cmd[slot].tau = self.holding_effort[slot]


def wuji_positions(plan, role, side, time_s=None):
    """Return native Wuji motor positions, including an optional timed drumstick release."""
    model = plan.get("drummer_hand_model", plan.get("hand_model")) if role == "drums" else plan.get("hand_model")
    if model != "wuji" or role not in ROLES or side not in ("left", "right"):
        raise ValueError("Choose a Wuji performance, a concert role and a hand side.")
    setup = {
        label.rsplit("/", 1)[-1]: q
        for label, q in plan["wuji_position_targets_rad"].items()
        if label.startswith(role + "/")
    }
    closed = np.asarray([[setup[f"{side}_finger{i}_joint{j}"] for j in range(1, 5)] for i in range(1, 6)])
    if role == "drums" and time_s is not None and plan.get("stick_release_s") is not None:
        return drum_finger_command(time_s, plan["stick_release_s"], closed, np.asarray(plan["stick_open_rad"][side]))
    return closed


def verify_take(directory):
    """Replay the recorded pad feedback through the very same controller and compare all active arm and pedal axes."""
    plan = json.loads((directory / "controller.json").read_text())
    players = [G1ArmPlayer(plan, role) for role in ROLES]
    with np.load(directory / "telemetry.npz") as data:
        if plan.get("hand_model") == "wuji":
            settings = np.concatenate(
                [wuji_positions(plan, role, side).ravel() for role in ROLES for side in ("left", "right")]
            )
            np.testing.assert_allclose(data["wuji_target_rad"], settings, rtol=0, atol=2e-6)
            positions = data["wuji_measured_rad"]
            if positions.shape[1] != 240 or not np.isfinite(positions).all():
                raise ValueError("Invalid Wuji encoder recording.")
        if "stick_finger_command_rad" in data:
            commands = data["stick_finger_command_rad"]
            expected_fingers = [
                np.concatenate(
                    [
                        wuji_positions(plan, "drums", side, tick / plan["control_hz"]).ravel()
                        for side in ("left", "right")
                    ]
                )
                for tick in range(len(commands))
            ]
            np.testing.assert_allclose(expected_fingers, commands, rtol=0, atol=2e-6)
        stride = round(1 / (plan["control_hz"] * float(data["dt"])))
        names = list(data["joint_names"])
        columns = [names.index(f"{p.role}/{joint}") for p in players for joint in p.joints]
        expected = data["commanded_rad"][::stride, columns]
        forces = data["index_feedback_force_N"]
        data_mallets = data["mallet_feedback_N"]
        beater = data["beater_feedback_N"]
        extended = plan["version"] >= 3
        if extended:
            picks, soles = data["pick_feedback_N"], data["sole_feedback_N"]
        stick_trims = data.get("stick_arm_trim_rad")
        for tick, recorded in enumerate(expected):
            previous = slice(max(0, (tick - 1) * stride), tick * stride)
            piano = float(forces[previous].max()) if tick else 0.0
            mallets = data_mallets[previous].max(axis=0) if tick else [0.0, 0.0]
            inputs = (piano, [*mallets, float(beater[previous].max()) if tick else 0.0], 0.0, 0.0, 0.0, 0.0)
            if extended:
                foot = soles[previous].max(axis=0) if tick else np.zeros(3)
                string = picks[previous].max(axis=0) if tick else np.zeros(4)
                inputs = ([piano, *foot[:2]], inputs[1], *string)
            targets = [
                p.step(
                    tick,
                    f,
                    stick_trim_rad=stick_trims[tick] if p.role == "drums" and stick_trims is not None else None,
                )
                for p, f in zip(players, inputs, strict=True)
            ]
            replay = [cmd[slot] for player, cmd in zip(players, targets, strict=True) for slot in player.slots]
            np.testing.assert_allclose(replay, recorded, atol=2e-6, rtol=0, err_msg=f"Control tick {tick}")
    print(f"Reproduced {len(expected)} control ticks on {len(columns)} G1 motor axes.")
    if plan.get("hand_model") == "wuji":
        print(f"Verified 240 Wuji finger targets and {len(positions)} encoder samples per joint.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    verify_take(parser.parse_args().take)
