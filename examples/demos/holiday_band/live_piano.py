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
from functools import partial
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
    "stage.jpg": ("stage.jpg", "image/jpeg"),
    "concert.js": ("concert.js", "text/javascript"),
    "receiver.js": ("receiver.js", "text/javascript"),
    "xr.js": ("xr.js", "text/javascript"),
}


def request(connection, req, *, stage=None):
    if req.path == "/play":
        return None
    entry = ASSETS.get(req.path.partition("?")[0][1:])
    if not entry:
        return connection.respond(HTTPStatus.NOT_FOUND, "Unknown asset")
    name, mime = entry
    if name == "index.html" and stage:
        name = "concert.html"
    if name == "stage.jpg":
        if not stage:
            return connection.respond(HTTPStatus.NOT_FOUND, "No stage")
        data = stage
    else:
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
    values = json.loads(message) if isinstance(message, (str, bytes)) else message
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


DEFAULT_CAMERA = ("stage", 0.0, 0.0, 1.0)


def directions(values):
    """A hovering hand moves to a key without applying a stroke."""
    view, yaw, pitch, zoom = values.get("camera", DEFAULT_CAMERA)
    if view not in ("stage", "keys", "player", "pedals") or not (
        -360 <= yaw <= 360 and -85 <= pitch <= 85 and 0.6 <= zoom <= 2.5
    ):
        raise ValueError("Invalid viewpoint")
    left, right = values.get("aim", (None, None))
    if (left is not None and left not in range(21, 60)) or (right is not None and right not in range(60, 109)):
        raise ValueError("Invalid hand reach")
    return (view, yaw, pitch, zoom), tuple(int(k) - FIRST if k is not None else None for k in (left, right))


class Player:
    """Exclusive input lease, with independent, bounded audio delivery."""

    def __init__(self):
        self.lock = threading.Lock()
        self.client = None
        self.last = (0.0, np.zeros(N + 2, np.float32), DEFAULT_CAMERA, (None, None))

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
                    values = json.loads(message)
                    self.last = (time.monotonic(), controls(values), *directions(values))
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
                self.last = (0.0, np.zeros(N + 2, np.float32), DEFAULT_CAMERA, (None, None))
                self.client = None


class Camera:
    """Render the latest measured pose off the audio thread. Never queue stale views."""

    def __init__(self, arm, *, concert=False):
        self.concert = concert
        self.view = DEFAULT_CAMERA
        self.first = threading.Event()
        self.start = arm.start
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
            if self.concert:
                from concert_view import ConcertView

                view = ConcertView(arm)
            else:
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
                    self.jpeg = (base64.b64encode(buffer.getvalue()).decode("ascii"), getattr(view, "projection", None))
                    self.first.set()
            view.renderer.close()
        except Exception as exc:
            self.error = exc
            self.ready.set()

    def submit(self, grand, q):
        if self.error:
            raise RuntimeError("Agile camera failed") from self.error
        if not self.frames.full():
            poses = grand.be.state_0.body_q.numpy()[self.bodies]
            self.frames.put_nowait((q[self.start :].copy(), poses, *(self.view if self.concert else ())))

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
        if g.pianist:
            readings = [
                (s, slice(h.index, h.index + 1)) for h, s in zip(g.pianist.hands, g.pianist.sensors, strict=True)
            ]
        else:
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
        if g.pianist:
            out["hands"] = [
                dict(
                    midi=h.index + FIRST,
                    pressing=h.pressing,
                    force=round(self.loads[h.index], 2),
                    depth=round(float(self.skin[h.index].max()), 1),
                    fault=bool(self.fault[h.index]),
                    taxels=self.skin[h.index].round(1).tolist(),
                )
                for h in g.pianist.hands
            ]
            out["hits"] = {
                str(j + FIRST): round(self.loads[N + 2 + j], 3)
                for j in np.flatnonzero(self.loads[N + 2 : 2 * N + 2] > 0.01)
            }
        if self.camera:
            if self.frame % (8 if g.pianist else 12) == 0:
                self.camera.submit(g, q)
            if self.camera.jpeg is not None:
                (out["jpeg"], out["projection"]), self.camera.jpeg = self.camera.jpeg, None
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
        stamp, command, view, aim = player.last
        now = time.monotonic()
        if grand.arm:
            command = command.copy()
            command[: 60 - FIRST] = 0
            command[73 - FIRST : N] = 0
            command[:N] = np.minimum(command[:N], 5.5)
        if frames is None or now - stamp > 0.6:
            command = idle
            aim = (None, None)
        if grand.pianist:
            camera.view = view
            for hand, index in zip(grand.pianist.hands, aim, strict=True):
                hand.aim = index
            command = command.copy()
            command[:N] = np.minimum(command[:N], 4.5)
            command[-2:] = np.minimum(command[-2:], 10)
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
    robot = parser.add_mutually_exclusive_group()
    robot.add_argument(
        "--concert-mjcf",
        type=Path,
        help="Teleoperate both hands and feet of the seated Agile ONE SN on the full band grand",
    )
    robot.add_argument(
        "--agile-mjcf", type=Path, help="Use an Agile ONE SN with Wuji Hand 2 instead of the 88 plungers"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    cfg = config(args.device, concert=bool(args.concert_mjcf))
    with launch_simulation(cfg, dict(viz="none")):
        grand = Grand(cfg, args.agile_mjcf, concert_mjcf=args.concert_mjcf)
        camera = None
        try:
            if grand.pianist:
                camera = Camera(grand.pianist, concert=True)
            elif grand.arm:
                camera = Camera(grand.arm)
            for _ in range(80):
                grand.step(np.zeros(N + 2, np.float32))
            stage = None
            if grand.pianist:
                camera.submit(grand, grand.be.state_0.joint_q.numpy())
                if not camera.first.wait(5):
                    raise RuntimeError("No stage preview") from camera.error
                stage = base64.b64decode(camera.jpeg[0])
            player = Player()
            origins = [f"http://{host}:{args.port}" for host in ("localhost", "127.0.0.1")]
            with serve(
                player.connect,
                "127.0.0.1",
                args.port,
                process_request=partial(request, stage=stage),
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
