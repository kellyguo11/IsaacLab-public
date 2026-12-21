# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play the Newton grand from a local browser. The only audio source is the running simulation."""

import argparse
import base64
import io
import json
import os
import queue
import threading
import time
from contextlib import suppress
from http import HTTPStatus
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from live_action import DT, FIRST, RATE, Grand, N, config
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from isaaclab.app import launch_simulation

ASSETS = {
    "": ("index.html", "text/html"),
    "piano.js": ("piano.js", "text/javascript"),
    "receiver.js": ("receiver.js", "text/javascript"),
    "xr.js": ("xr.js", "text/javascript"),
}


def request(connection, req):
    if req.path == "/play":
        return None
    entry = ASSETS.get(req.path.partition("?")[0][1:])
    if not entry:
        return connection.respond(HTTPStatus.NOT_FOUND, "Unknown asset")
    name, mime = entry
    data = (Path(__file__).with_name("console") / name).read_bytes()
    response = connection.respond(HTTPStatus.OK, "")
    del response.headers["Content-Type"]
    del response.headers["Content-Length"]
    response.headers["Content-Type"] = f"{mime}; charset=utf-8"
    response.headers["Content-Length"] = str(len(data))
    response.headers["Cache-Control"] = "no-store"
    response.body = data
    return response


def controls(message):
    """Accept force requests only. Neither mechanism state nor audio is writable by a client."""
    values = json.loads(message)
    result = np.zeros(N + 2, dtype=np.float32)
    for midi, force in values["keys"].items():
        index = int(midi) - FIRST
        if not 0 <= index < N or not 0 <= float(force) <= 8:
            raise ValueError("Invalid key command")
        result[index] = float(force)
    left, right = values["pedals"]
    if not (0 <= left <= 12 and 0 <= right <= 12):
        raise ValueError("Invalid pedal command")
    result[-2:] = left, right
    return result


class Player:
    """Exclusive input lease, with independent, bounded audio delivery."""

    def __init__(self):
        self.lock = threading.Lock()
        self.client = None
        self.last = (0.0, np.zeros(N + 2, np.float32))

    def connect(self, connection):
        with self.lock:
            busy = self.client is not None
            if not busy:
                self.client = frames = queue.Queue(maxsize=12)
        if busy:
            connection.close(1013, "The piano is in use")
            return
        done = threading.Event()

        def receive():
            try:
                for message in connection:
                    self.last = (time.monotonic(), controls(message))
            except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
                connection.close(1008, "Invalid control data")
            except ConnectionClosed:
                pass
            finally:
                done.set()

        reader = threading.Thread(target=receive, daemon=True)
        reader.start()
        try:
            while not done.is_set():
                try:
                    pcm, state = frames.get(timeout=0.2)
                except queue.Empty:
                    continue
                connection.send(pcm)
                if state:
                    connection.send(state)
        except ConnectionClosed:
            pass
        finally:
            connection.close()
            reader.join()
            with self.lock:
                self.last = (0.0, np.zeros(N + 2, np.float32))
                self.client = None


class Camera:
    """Render the latest measured pose off the audio thread. Never queue stale views."""

    def __init__(self, arm):
        self.frames = queue.Queue(maxsize=1)
        self.jpeg = None
        self.ready = threading.Event()
        self.error = None
        self.worker = threading.Thread(target=self.render, args=(arm,), daemon=True)
        self.worker.start()
        self.ready.wait()
        if self.error:
            raise RuntimeError("Could not launch the Agile camera") from self.error

    def render(self, arm):
        try:
            from motor_camera import Closeup

            view = Closeup(arm.xml, "piano", live_arm=arm)
            view.cam.lookat[:] = [0.406, 0.527, 0.752]
            view.cam.distance = 0.39
            self.bodies = list(view.bodies)
            self.ready.set()
            while True:
                snapshot = self.frames.get()
                if snapshot is None:
                    break
                image = view.render_poses(*snapshot)
                with io.BytesIO() as buffer:
                    image.save(buffer, format="JPEG", quality=86)
                    self.jpeg = base64.b64encode(buffer.getvalue()).decode("ascii")
            view.renderer.close()
        except Exception as exc:
            self.error = exc
            self.ready.set()

    def submit(self, grand, q):
        if self.error:
            raise RuntimeError("Agile camera failed") from self.error
        if not self.frames.full():
            self.frames.put_nowait((q[grand.arm.start :].copy(), grand.be.state_0.body_q.numpy()[self.bodies]))

    def close(self):
        if not self.error:
            self.frames.put(None, timeout=2)
            self.worker.join(timeout=3)


class Scope:
    """Keep peak transients between status frames even when hammer contact lasts a single solver tick."""

    def __init__(self, grand, camera):
        self.grand = grand
        self.camera = camera
        self.focus = 60 - FIRST
        self.loads = np.zeros(5 * N + 2)
        self.loads[4 * N + 2 :] = -np.inf
        self.skin = np.zeros((N + 2, 25))
        self.fault = np.zeros(N + 2, dtype=bool)
        self.frame = 0
        self.seconds = 0.0
        self.rtf = 0.0
        self.arms = np.array([54 if "#" in v.name else 124 for v in grand.voices])
        self.previous = np.zeros(N)

    def update(self, command):
        g = self.grand
        changed = np.flatnonzero((command[:N] > 0) & (self.previous == 0))
        if len(changed):
            self.focus = int(changed[-1])
        self.previous[:] = command[:N]
        np.maximum(self.loads, g.history.numpy().max(axis=0), out=self.loads)
        readings = [(g.sensor, slice(-2, None) if g.arm else slice(None))]
        if g.arm:
            readings.append((g.arm.sensor, slice(self.focus, self.focus + 1)))
        for sensor, region in readings:
            status = sensor.status.numpy()
            np.maximum(
                self.skin[region], np.where(status == 1, sensor.deformation.numpy() * 1e6, 0), out=self.skin[region]
            )
            self.fault[region] |= (status > 1).any(axis=1)
        self.frame += 1
        if self.frame > 1 and self.frame % 100 == 1:
            self.rtf = 100 * DT / self.seconds
            self.seconds = 0
        if self.frame % 4:
            return None
        q = g.be.state_0.joint_q.numpy()
        flags = g.flags.numpy()
        i = self.focus
        dip = self.arms * (np.sin(q[: 4 * N : 4]) + np.sin(0.003))
        out = dict(
            name=g.voices[i].name,
            focus=i + FIRST,
            rate=RATE,
            rtf=round(self.rtf, 2),
            dip=dip.round(2).tolist(),
            open=np.flatnonzero(flags[:, 4] == 0).tolist(),
            jack=float(q[4 * i + 1]),
            hammer=float(292 * np.sin(q[4 * i + 2])),
            wire=float(self.loads[3 * N + 2 + i] * 1e6),
            peakHammer=float(292 * np.sin(self.loads[2 * N + 2 + i])),
            peakDip=float(self.arms[i] * (np.sin(self.loads[4 * N + 2 + i]) + np.sin(0.003))),
            robot=g.arm.position.tolist() if g.arm else None,
            touch=round(self.loads[i], 3),
            impact=round(self.loads[N + 2 + i], 3),
            taxels=self.skin[i].round(1).tolist(),
            fault=bool(self.fault[i]),
            pedals=(q[4 * N : 4 * N + 2] / 0.16).astype(float).round(3).tolist(),
            engaged=flags[0, 1:3].tolist(),
            latched=int(flags[:, 3].sum()),
            foot=self.loads[N : N + 2].round(2).tolist(),
            footDepth=self.skin[N:].max(axis=1).round(1).tolist(),
            request=float(command[i]),
        )
        if self.camera:
            if self.frame % 12 == 0:
                self.camera.submit(g, q)
            if self.camera.jpeg is not None:
                out["jpeg"], self.camera.jpeg = self.camera.jpeg, None
        self.loads.fill(0)
        self.loads[4 * N + 2 :] = -np.inf
        self.skin.fill(0)
        self.fault.fill(False)
        return json.dumps(out, separators=(",", ":"), allow_nan=False)


def stream(grand, player, camera):
    scope = Scope(grand, camera)
    idle = np.zeros(N + 2, np.float32)
    deadline = time.monotonic()
    tail = 0
    while True:
        frames = player.client
        if frames is None and tail <= 0:
            time.sleep(0.02)
            deadline = time.monotonic()
            continue
        tail = int(4 / DT) if frames is not None else tail - 1
        stamp, command = player.last
        now = time.monotonic()
        if grand.arm:
            command = command.copy()
            command[: 60 - FIRST] = 0
            command[73 - FIRST : N] = 0
            command[:N] = np.minimum(command[:N], 5.5)
        if frames is None or now - stamp > 0.6:
            command = idle
        sound = grand.step(command)
        if not np.isfinite(sound).all():
            raise RuntimeError("Non-finite microphone signal")
        state = scope.update(command)
        scope.seconds += time.monotonic() - now
        if frames is not None:
            # An overwhelmed client must never stall the physics clock.
            with suppress(queue.Full):
                frames.put_nowait((sound.tobytes(), state))
        deadline = max(deadline + DT, now - 6 * DT)
        delay = deadline - time.monotonic()
        if delay > 0:
            time.sleep(delay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--agile-mjcf", type=Path, help="Use an Agile ONE SN with Wuji Hand 2 instead of the 88 plungers"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    cfg = config(args.device)
    with launch_simulation(cfg, dict(viz="none")):
        grand = Grand(cfg, args.agile_mjcf)
        camera = None
        try:
            camera = Camera(grand.arm) if grand.arm else None
            for _ in range(80):
                grand.step(np.zeros(N + 2, np.float32))
            player = Player()
            origins = [f"http://{host}:{args.port}" for host in ("localhost", "127.0.0.1")]
            with serve(
                player.connect,
                "127.0.0.1",
                args.port,
                process_request=request,
                origins=origins,
                compression=None,
                max_size=4096,
                close_timeout=1,
            ) as server:
                threading.Thread(target=server.serve_forever, daemon=True).start()
                print(f"Grand ready at {origins[0]}/", flush=True)
                stream(grand, player, camera)
        except KeyboardInterrupt:
            pass
        finally:
            if camera:
                camera.close()
            grand.sim.clear_instance()


if __name__ == "__main__":
    main()
