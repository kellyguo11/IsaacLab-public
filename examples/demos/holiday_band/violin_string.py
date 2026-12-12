# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Two travelling transverse waves coupled at a moving bow or fingertip contact."""

import numpy as np
from posture import SCALES, string_modes
from scipy.signal import butter, lfilter, sosfilt

RATE = 48000
LENGTH = SCALES[0]
D_STRING = string_modes(0, 1)
SPEED = 2 * LENGTH * D_STRING.frequency[0]
IMPEDANCE = 51.0 / SPEED


class ViolinString:
    """Reflect velocity waves at the nut (or seated finger) and at the bridge."""

    def __init__(self):
        size = int(np.ceil(2 * LENGTH * RATE / SPEED)) + 4
        self.left = np.zeros(size)
        self.right = np.zeros(size)
        self.integral_left = np.zeros(size)
        self.integral_right = np.zeros(size)
        self.index = 0
        self.old_right = self.old_left = 0.0
        self.stop = 0.0
        self.previous = None

    def block(self, dt, stop, distance, velocity, normal, bowed):
        """Return bridge force and average force on the string over one mechanical tick."""
        current = np.array([stop, distance, velocity, normal])
        if self.previous is None:
            self.previous = current
        samples = round(dt * RATE)
        trace = np.empty(samples)
        total_force = 0.0
        size = len(self.left)
        change = (current - self.previous) / samples
        parameters = self.previous.copy()

        def incident(buffer, delay):
            whole = int(delay)
            frac = delay - whole
            return (1 - frac) * buffer[(self.index - whole) % size] + frac * buffer[(self.index - whole - 1) % size]

        for i in range(samples):
            parameters += change
            end, bridge_distance, speed, load = parameters
            # Slew boundary changes to avoid a discontinuous read head when a finger seats.
            self.stop += min(0.00035, max(-0.00035, end - self.stop))
            bridge_delay = min(size - 2, max(2.0, 2 * bridge_distance * RATE / SPEED))
            finger_delay = min(size - 2, max(2.0, 2 * (LENGTH - self.stop - bridge_distance) * RATE / SPEED))
            from_bridge = -0.992 * incident(self.right, bridge_delay)
            from_finger = -0.992 * incident(self.left, finger_delay)
            # Small high-frequency losses at both reflections.
            from_bridge, self.old_right = 0.96 * from_bridge + 0.04 * self.old_right, from_bridge
            from_finger, self.old_left = 0.96 * from_finger + 0.04 * self.old_left, from_finger
            needed = 2 * IMPEDANCE * (speed - from_finger - from_bridge)
            if bowed and load > 0:
                # Velocity-weakening bow/string scattering curve (Smith). At low relative
                # speed the hair carries the wire; at larger slip the force falls.
                # The curve reaches peak sticking traction at 0.28 N per newton of
                # normal load. Beyond breakaway the sliding traction decreases.
                breakaway = 0.28 * load
                force = needed * min(1.0, (0.75 + 0.25 * abs(needed) / breakaway) ** -4)
            elif not bowed:
                force = min(load, max(-load, needed))
            else:
                force = 0.0
            delta = force / (2 * IMPEDANCE)
            self.right[self.index] = from_finger + delta
            self.left[self.index] = from_bridge + delta
            self.integral_right[self.index] = self.integral_right[self.index - 1] + self.right[self.index] / RATE
            self.integral_left[self.index] = self.integral_left[self.index - 1] + self.left[self.index] / RATE
            # The bridge sees the outgoing wave after the one-way travel time.
            trace[i] = 2 * IMPEDANCE * incident(self.right, bridge_delay / 2)
            self.index = (self.index + 1) % size
            total_force += force
        self.previous = current
        return trace, total_force / samples

    def displacement(self, from_nut):
        """Sample the outgoing and reflected waves' displacement at camera exposure time."""
        if self.previous is None:
            return np.zeros_like(from_nut)
        bridge_distance = self.previous[1]
        contact = LENGTH - bridge_distance
        on_right = from_nut >= contact
        travel = np.abs(from_nut - contact)
        branch = np.where(on_right, bridge_distance, contact - self.stop)

        def delayed(history, distance):
            t = self.index - 1 - distance * RATE / SPEED
            i = np.floor(t).astype(int)
            return history[i % len(history)] * (1 - (t - i)) + history[(i + 1) % len(history)] * (t - i)

        def reflected(history):
            return delayed(history, travel) - delayed(history, 2 * branch - travel)

        return np.where(
            from_nut >= self.stop, np.where(on_right, reflected(self.integral_right), reflected(self.integral_left)), 0
        )


def radiate(bridge, *, chamber_body=False):
    """A reduced violin body with air, body and broad bridge-hill resonances."""
    from scipy.signal import iirpeak

    signal = 0.10 * bridge
    for frequency, quality, gain in (
        (280, 5, 0.65),
        (460, 7, 1.0),
        (540, 8, 0.9),
        (1050, 3, 0.56),
        (2450, 1.8, 0.62 if chamber_body else 1.05),
        (3600, 2.7, 0.24),
    ):
        b, a = iirpeak(frequency, quality, fs=RATE)
        signal += gain * lfilter(b, a, bridge)
    if not chamber_body:
        return sosfilt(butter(2, [90, 1420], fs=RATE, btype="bandpass", output="sos"), signal)

    # Preserve the broad bridge hill as well as the low body modes. Each desk
    # uses the same transfer function throughout the take, including attacks.
    from scipy.signal import bilinear

    signal = 1.6 * sosfilt(butter(2, [90, 6500], fs=RATE, btype="bandpass", output="sos"), signal)
    b, a = iirpeak(800, 5, fs=RATE)
    signal += 8.0 * lfilter(b, a, bridge)
    for frequency, quality, coupling in ((295, 5, 0.45), (354, 4, 1.0), (425, 4.2, 0.65), (505, 4.5, 0.15)):
        omega = 2 * np.pi * frequency
        b, a = bilinear([coupling * omega**2], [1, omega / quality, omega**2], fs=RATE)
        signal += lfilter(b, a, bridge)
    return signal
