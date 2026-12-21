# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Close views of the same Agile hand, drumstick, strings and grand action simulated in practice."""

import os
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import newton
import numpy as np
from agile_practice import HEAD
from motor_practice import PRACTICE_KIT, setup
from PIL import Image
from posture import QUARTET, SCALES, string_frame
from scipy.spatial.transform import Rotation
from violin_scene import text

WIDTH, HEIGHT = 800, 456
VIEWS = {
    "violin": ([0.155, 0.13, 1.169], -96, -46, 0.23),
    "viola": ([0.155, 0.13, 1.169], -96, -46, 0.25),
    "cello": ([0.229, 0.026, 0.614], 221, -6, 0.29),
    "piano": ([0.421, 0.56, 0.735], -66, -39, 0.315),
    "drums": ([0.44, -0.146, 0.65], 125, -43, 0.80),
}


def add_geom(root, parent, b, i):
    kind = newton.GeoType(b.shape_type[i]).name.lower()
    pose = np.asarray(b.shape_transform[i])
    attrs = dict(
        type=kind,
        pos=text(pose[:3]),
        quat=text(pose[[6, 3, 4, 5]]),
        rgba=text([*b.shape_color[i], 1]),
        contype="0",
        conaffinity="0",
        group="2",
    )
    if kind == "mesh":
        mesh = b.shape_source[i]
        name = f"instrument_{i}"
        ET.SubElement(
            root.find("asset"),
            "mesh",
            name=name,
            vertex=text(np.asarray(mesh.vertices).ravel()),
            face=" ".join(map(str, np.asarray(mesh.indices).ravel())),
            inertia="shell",
        )
        attrs["mesh"] = name
    elif kind == "cone":
        return
    else:
        count = {"sphere": 1, "cylinder": 2, "capsule": 2, "box": 3, "ellipsoid": 3}[kind]
        attrs["size"] = text(np.asarray(b.shape_scale[i])[:count])
    ET.SubElement(parent, "geom", **attrs)


class Closeup:
    def __init__(self, xml, role, *, live_arm=None):
        if live_arm is None:
            b, self.home, self.ids, self.pitches, self.voices, _, _ = setup(xml, role)
        else:
            b = live_arm.builder
            self.home, self.ids = live_arm.home, live_arm.qids
        self.role = role
        root = ET.parse(xml).getroot()
        # Isolate the simulated arm for the close-up. The rest of the body is welded to its fixture.
        visible = set(root.find(".//body[@name='right_shoulder_pitch_link']").iter("body"))
        for body in root.iter("body"):
            if body not in visible:
                for geom in body.findall("geom"):
                    body.remove(geom)
        compiler = root.find("compiler")
        compiler.set("meshdir", str((xml.parent / compiler.get("meshdir")).resolve()))
        world = root.find("worldbody")
        ET.SubElement(
            root.find("asset"),
            "texture",
            type="skybox",
            builtin="gradient",
            rgb1=".24 .30 .39",
            rgb2=".05 .08 .13",
            width="256",
            height="1024",
        )
        ET.SubElement(world, "light", pos="1 -1.4 2.4", dir="-.5 .7 -.7", diffuse=".5 .46 .42", castshadow="false")
        ET.SubElement(world, "light", pos="-.6 .9 1.85", dir=".5 -.7 -.5", diffuse=".21 .24 .28", castshadow="false")
        ET.SubElement(world, "geom", type="plane", size="4 4 .05", rgba=".10 .14 .19 1", group="1")
        self.bodies = {}
        self.wires = []
        for i, flags in enumerate(b.shape_flags):
            body = b.shape_body[i]
            if not flags & int(newton.ShapeFlags.VISIBLE) or (body >= 0 and "/worldbody/" in b.body_label[body]):
                continue
            if role == "piano" and (body == -1 or not b.body_label[body].startswith("key_")):
                continue
            if "speaking_string" in b.shape_label[i]:
                self.wires.append(int(b.shape_label[i].split("_")[-3]))
                continue
            if body >= 0 and body not in self.bodies:
                self.bodies[body] = ET.SubElement(world, "body", mocap="true", name=f"part_{body}")
            add_geom(root, self.bodies.get(body, world), b, i)
        if role == "piano":
            for x, z, dx, dz in [(0.535, 0.73, 0.015, 0.045), (0.46, 0.676, 0.115, 0.015)]:
                ET.SubElement(
                    world,
                    "geom",
                    type="box",
                    size=text([dx, 0.75, dz]),
                    pos=text([x, 0.55, z]),
                    rgba=".045 .036 .034 1",
                    group="1",
                )
        if live_arm is None:
            self.physics = b.finalize(device="cpu")
            self.state = self.physics.state()
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        for i, rgba in enumerate(self.model.geom_rgba):
            if self.model.geom_group[i] == 1 and rgba[:3].max() < 0.07:
                rgba[:3] = [0.105, 0.122, 0.145]
        self.model.vis.global_.offwidth = WIDTH
        self.model.vis.global_.offheight = HEIGHT
        self.model.vis.map.znear = 0.001
        self.model.vis.headlight.ambient[:] = [0.41, 0.43, 0.46]
        self.model.vis.headlight.diffuse[:] = [0.38, 0.36, 0.34]
        self.data = mujoco.MjData(self.model)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:], self.cam.azimuth, self.cam.elevation, self.cam.distance = VIEWS[role]
        self.renderer = mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self.options.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = False
        self.mocap = [self.model.body(f"part_{i}").mocapid[0] for i in self.bodies]

    def project(self, xyz):
        cam = self.renderer.scene.camera
        position = (cam[0].pos + cam[1].pos) / 2
        up, forward = cam[0].up, cam[0].forward
        ray = xyz - position
        scale = HEIGHT / (2 * np.tan(np.deg2rad(self.model.vis.global_.fovy) / 2) * (ray @ forward))
        return WIDTH / 2 + scale * (ray @ np.cross(forward, up)), HEIGHT / 2 - scale * (ray @ up)

    def image(self, q):
        self.state.joint_q.assign(q)
        newton.eval_fk(self.physics, self.state.joint_q, self.state.joint_qd, self.state)
        poses = self.state.body_q.numpy()[list(self.bodies)]
        return self.render_poses(q, poses)

    def render_poses(self, q, poses):
        """Render the supplied robot coordinates and measured instrument body transforms."""
        self.data.qpos[:] = self.home
        self.data.qpos[self.ids] = q[: len(self.ids)]
        self.data.mocap_pos[self.mocap] = poses[:, :3]
        self.data.mocap_quat[self.mocap] = poses[:, [6, 3, 4, 5]]
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.cam, scene_option=self.options)
        if self.wires:
            scene = self.renderer.scene
            desk = 0 if self.role == "violin" else QUARTET.index(self.role)
            _, axes = string_frame(desk)
            for i, voice in enumerate(self.voices):
                for length in (-0.78, 0.22):
                    geom = scene.geoms[scene.ngeom]
                    scene.ngeom += 1
                    mujoco.mjv_initGeom(
                        geom,
                        mujoco.mjtGeom.mjGEOM_CAPSULE,
                        np.zeros(3),
                        np.zeros(3),
                        np.eye(3).ravel(),
                        np.array([0.91, 0.89, 0.79, 1], np.float32),
                    )
                    mujoco.mjv_connector(
                        geom,
                        mujoco.mjtGeom.mjGEOM_CAPSULE,
                        0.00072 if desk == 3 else 0.00044,
                        np.asarray(voice.target) + axes[:, 2] * q[7 + i],
                        np.asarray(voice.target) + length * SCALES[desk] * axes[:, 0],
                    )
        return Image.fromarray(self.renderer.render())

    def point(self, pitch, q):
        if self.role == "drums":
            tip = q[27:30] + Rotation.from_quat(q[30:34]).apply(HEAD)
            point = np.r_[tip[:2], PRACTICE_KIT[pitch][1][2]]
        else:
            point = self.voices[self.pitches.index(pitch)].target
        return self.project(np.asarray(point))
