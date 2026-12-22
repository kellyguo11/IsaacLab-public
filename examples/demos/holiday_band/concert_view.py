# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Render the seated player and the original concert grand directly from the live Newton state."""

import xml.etree.ElementTree as ET

import mujoco
import newton
import numpy as np
from instruments import PIANO_Y
from motor_camera import add_geom
from PIL import Image

WIDTH, HEIGHT = 1152, 576
VIEWS = {
    "stage": ((0.80, PIANO_Y, 0.80), 62, -16, 3.12),
    "player": ((0.435, PIANO_Y, 0.78), 0, -52, 0.64),
    "keys": ((0.385, PIANO_Y, 0.72), 0, -78, 0.83),
    "pedals": ((0.304, PIANO_Y, 0.131), 113, -17, 0.67),
}


class ConcertView:
    """The renderer has no simulation clock. Its entire pose comes from the solver."""

    def __init__(self, player):
        b = player.builder
        self.player = player
        root = ET.parse(player.xml).getroot()
        compiler = root.find("compiler")
        compiler.set("meshdir", str((player.xml.parent / compiler.get("meshdir")).resolve()))
        for body in root.iter("body"):
            if body.get("name", "").startswith("head_"):
                for geom in body.findall("geom"):
                    if geom.get("group", "0") in ("0", "1"):
                        geom.set("group", "4")
        assets = root.find("asset")
        world = root.find("worldbody")
        ET.SubElement(
            assets,
            "texture",
            type="skybox",
            builtin="gradient",
            width="256",
            height="1024",
            rgb1=".13 .21 .28",
            rgb2=".025 .043 .067",
        )
        ET.SubElement(
            assets, "material", name="black_lacquer", rgba=".045 .054 .069 1", specular=".85", shininess=".64"
        )
        ET.SubElement(assets, "material", name="brass", rgba=".87 .56 .19 1", specular=".8", shininess=".65")
        for pos, direction, color, shadow in (
            ("-.7 -.6 2.9", ".4 .45 -.9", ".52 .46 .40", "true"),
            ("1.2 2.0 2.4", "-.4 -.6 -.7", ".34 .39 .43", "false"),
            ("2 -1 1.8", "-.65 .3 -.35", ".22 .23 .27", "false"),
        ):
            ET.SubElement(world, "light", pos=pos, dir=direction, diffuse=color, castshadow=shadow, cutoff="66")
        self.bodies = {}
        for i, flags in enumerate(b.shape_flags):
            body = b.shape_body[i]
            if not flags & int(newton.ShapeFlags.VISIBLE) or b.shape_type[i] == newton.GeoType.PLANE:
                continue
            if body >= 0:
                if "/worldbody/" in b.body_label[body]:
                    continue
                if body not in self.bodies:
                    self.bodies[body] = ET.SubElement(world, "body", mocap="true", name=f"part_{body}")
            parent = self.bodies.get(body, world)
            add_geom(root, parent, b, i)
            # Keep the rear stage wall out of the sight line during an orbit.
            if body < 0 and b.shape_transform[i][0] < -1.2:
                parent[-1].set("group", "5")
            label = b.shape_label[i]
            if label in (
                "bent_rim",
                "lacquered_inner_rim",
                "fallboard",
                "grand_cheek",
                "key_slip",
                "music_desk",
                "desk_lip",
                "raised_grand_lid",
                "grand_leg",
                "fallboard_cap",
            ):
                parent[-1].attrib.pop("rgba", None)
                parent[-1].set("material", "black_lacquer")
            elif label in ("caster_ferrule", "fallboard_hinge"):
                parent[-1].attrib.pop("rgba", None)
                parent[-1].set("material", "brass")
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.mocap = [self.model.body(f"part_{i}").mocapid[0] for i in self.bodies]
        self.model.vis.global_.offwidth = WIDTH
        self.model.vis.global_.offheight = HEIGHT
        self.model.vis.global_.fovy = 43.0
        self.model.vis.quality.offsamples = 2
        self.model.vis.quality.shadowsize = 1536
        self.model.vis.map.znear = 0.002
        self.model.stat.extent = 3.5
        for i, rgba in enumerate(self.model.geom_rgba):
            if self.model.geom_group[i] == 1 and rgba[:3].max() < 0.07:
                rgba[:3] = [0.125, 0.14, 0.17]
        self.model.vis.headlight.ambient[:] = [0.42, 0.46, 0.50]
        self.model.vis.headlight.diffuse[:] = [0.39, 0.38, 0.36]
        self.data = mujoco.MjData(self.model)
        self.cam = mujoco.MjvCamera()
        self.renderer = mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH, max_geom=6000)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self.options.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = False

    def render_poses(self, q, poses, view="stage", azimuth=0.0, elevation=0.0, zoom=1.0):
        self.data.qpos[:] = self.player.home
        self.data.qpos[self.player.qids] = q
        self.data.mocap_pos[self.mocap] = poses[:, :3]
        self.data.mocap_quat[self.mocap] = poses[:, [6, 3, 4, 5]]
        mujoco.mj_fwdPosition(self.model, self.data)
        look, yaw, pitch, dist = VIEWS[view]
        self.cam.lookat[:] = look
        self.cam.azimuth = yaw + azimuth
        self.cam.elevation = np.clip(pitch + elevation, -88, -3)
        self.cam.distance = dist / zoom
        self.options.geomgroup[4] = int(view != "player")
        eye_x = look[0] - self.cam.distance * np.cos(np.deg2rad(self.cam.elevation)) * np.cos(
            np.deg2rad(self.cam.azimuth)
        )
        self.options.geomgroup[5] = int(eye_x > -1.20)
        self.renderer.update_scene(self.data, camera=self.cam, scene_option=self.options)
        eyes = self.renderer.scene.camera
        self.projection = [
            ((eyes[0].pos + eyes[1].pos) / 2).tolist(),
            eyes[0].forward.tolist(),
            eyes[0].up.tolist(),
            float(np.tan(np.deg2rad(self.model.vis.global_.fovy) / 2)),
        ]
        return Image.fromarray(self.renderer.render())
