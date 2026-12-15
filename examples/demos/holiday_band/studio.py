# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Photograph measured Newton geometry with Blender Cycles. Invoked by photograph.py."""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector


def matrix(pose):
    x, y, z, qx, qy, qz, qw = pose
    return Matrix.LocRotScale((x, y, z), Quaternion((qw, qx, qy, qz)), (1, 1, 1))


def material(name, color, roughness, metal=0, coat=0, grain=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    shader = nodes.get("Principled BSDF")
    for pin, val in (
        ("Base Color", (*color, 1)),
        ("Roughness", roughness),
        ("Metallic", metal),
        ("Coat Weight", coat),
        ("Coat Roughness", 0.13),
    ):
        shader.inputs[pin].default_value = val
    if grain:
        tc = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeVectorMath")
        mapping.operation = "MULTIPLY"
        mapping.inputs[1].default_value = (1.9, 34, 17)
        links.new(tc.outputs["Object"], mapping.inputs[0])
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 6
        noise.inputs["Detail"].default_value = 4.0
        links.new(mapping.outputs[0], noise.inputs["Vector"])
        ramp = nodes.new("ShaderNodeValToRGB")
        for el, where, v in zip(ramp.color_ramp.elements, (0.24, 0.78), (0.43, 1.42)):
            el.position = where
            el.color = (*[min(0.99, a * v) for a in color], 1)
        links.new(noise.outputs["Fac"], ramp.inputs[0])
        links.new(ramp.outputs[0], shader.inputs["Base Color"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.13
        bump.inputs["Distance"].default_value = 0.00012
        links.new(noise.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs[0], shader.inputs["Normal"])
    return m


def primitive(kind, scale):
    x, y, z = scale
    if kind == "BOX":
        verts = [
            (sx * x, sy * y, sz * z)
            for sx, sy, sz in (
                (-1, -1, -1),
                (1, -1, -1),
                (1, 1, -1),
                (-1, 1, -1),
                (-1, -1, 1),
                (1, -1, 1),
                (1, 1, 1),
                (-1, 1, 1),
            )
        ]
        return verts, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    if kind in ("CYLINDER", "CONE"):
        rings = [(x, x, -y), (x if kind == "CYLINDER" else 0.0001, x if kind == "CYLINDER" else 0.0001, y)]
    elif kind == "CAPSULE":
        rings = [
            (x * math.cos(t), x * math.cos(t), x * math.sin(t) + sign * y)
            for sign in (-1, 1)
            for t in np.linspace(-math.pi / 2, 0, 9) + (math.pi / 2 if sign == 1 else 0)
        ]
    else:
        if kind == "SPHERE":
            y = z = x
        rings = [
            (x * math.cos(t), y * math.cos(t), z * math.sin(t)) for t in np.linspace(-math.pi / 2, math.pi / 2, 19)
        ]
    segments = 48 if x > 0.019 else 16
    verts = [
        (rx * math.cos(a * 2 * math.pi / segments), ry * math.sin(a * 2 * math.pi / segments), h)
        for rx, ry, h in rings
        for a in range(segments)
    ]
    faces = [
        (
            i * segments + j,
            i * segments + (j + 1) % segments,
            (i + 1) * segments + (j + 1) % segments,
            (i + 1) * segments + j,
        )
        for i in range(len(rings) - 1)
        for j in range(segments)
    ]
    faces.extend([tuple(range(segments - 1, -1, -1)), tuple(range((len(rings) - 1) * segments, len(rings) * segments))])
    return verts, faces


class Stage:
    def __init__(self, args):
        self.args = args
        self.scene = bpy.context.scene
        self.layout = json.loads((args.take / "stage.json").read_text())
        with np.load(args.take / "body-poses.npz") as recording:
            self.poses = recording["world_xyzw"]
            self.pose_fps = float(recording["fps"])
            self.string_bodies = {}
            if "string_bodies" in recording:
                self.string_bodies = {int(b): i for i, b in enumerate(recording["string_bodies"])}
                self.string_motion = recording["string_world_xyzw"]
                self.string_fps = float(recording["string_fps"])
            self.piano_bodies = {}
            if "piano_bodies" in recording:
                self.piano_bodies = {int(body): i for i, body in enumerate(recording["piano_bodies"])}
                self.piano_motion = recording["piano_world_xyzw"]
                self.piano_fps = float(recording["piano_fps"])
        self.middle_e = float(self.poses[0, self.layout["bodies"].index("key_64"), 1])
        self.surfaces = {}
        recording = args.take / "surface-motion.npz"
        if recording.exists():
            with np.load(recording) as data:
                self.wave_time = float(data["fps"])
                self.wave_q = data["modes_m"]
                self.wave_names, self.wave_orders = data["voices"], data["orders"]
        self.tilt = None
        self.keys = {}
        if (args.take / "telemetry.npz").exists():
            with np.load(args.take / "telemetry.npz") as telemetry:
                names = list(telemetry["instrument_joints"])
                coordinates = telemetry["instrument_q"]
                self.tilt_dt = float(telemetry["dt"])
                for i, name in enumerate(names):
                    if name.startswith("key_hinge_"):
                        # A key hinge turns about local -Y. Row zero is the first completed step.
                        midi = 21 + int(name.removeprefix("key_hinge_"))
                        self.keys[f"key_{midi}"] = np.r_[0, coordinates[:, i]]
                if args.detail in ("ride", "hi_hat"):
                    axes = [names.index(args.detail + suffix) for suffix in ("_tilt_0", "_tilt_1", "_displacement")]
                    self.tilt = coordinates[:, axes]
        self.meshes = {}
        self.materials = {}
        for key, color, r, metal, coat, grain in (
            ("lacquer", (0.008, 0.009, 0.010), 0.19, 0.08, 0.43, False),
            ("ebony", (0.015, 0.011, 0.008), 0.39, 0, 0.12, False),
            ("ivory", (0.83, 0.79, 0.65), 0.29, 0, 0.17, False),
            ("varnished spruce", (0.27, 0.078, 0.019), 0.32, 0, 0.27, False),
            ("maple", (0.225, 0.055, 0.013), 0.27, 0, 0.43, True),
            ("walnut", (0.135, 0.064, 0.028), 0.34, 0, 0.21, True),
            ("spruce", (0.53, 0.31, 0.13), 0.37, 0, 0.14, True),
            ("brass", (0.64, 0.39, 0.115), 0.24, 0.87, 0.18, False),
            ("bronze", (0.55, 0.347, 0.125), 0.31, 0.88, 0.14, False),
            ("chrome", (0.64, 0.69, 0.73), 0.19, 0.94, 0.16, False),
            ("steel", (0.34, 0.39, 0.41), 0.29, 0.82, 0, False),
            ("machined aluminum", (0.52, 0.55, 0.58), 0.31, 0.84, 0.10, False),
            ("link bearings", (0.12, 0.13, 0.14), 0.28, 0.72, 0.03, False),
            ("ceramic", (0.40, 0.43, 0.45), 0.39, 0.20, 0.09, False),
            ("polymer", (0.025, 0.029, 0.031), 0.42, 0.08, 0.07, False),
            ("graphite shell", (0.030, 0.037, 0.043), 0.35, 0.37, 0.12, False),
            ("visor", (0.009, 0.021, 0.035), 0.19, 0.26, 0.31, False),
            ("leather", (0.021, 0.019, 0.017), 0.45, 0.02, 0.07, False),
            ("drumskin", (0.60, 0.59, 0.54), 0.63, 0.01, 0.05, False),
            ("burgundy", (0.205, 0.026, 0.019), 0.24, 0.05, 0.61, True),
            ("smoked oak", (0.058, 0.033, 0.021), 0.55, 0, 0.04, True),
            ("velour", (0.072, 0.012, 0.019), 0.89, 0, 0, False),
            ("rubber", (0.023, 0.024, 0.022), 0.70, 0, 0, False),
            ("felt", (0.29, 0.041, 0.034), 0.76, 0, 0, False),
            ("hole", (0.007, 0.003, 0.002), 0.9, 0, 0, False),
        ):
            self.materials[key] = material(key, color, r, metal, coat, grain)
        self.finish_materials()
        self.parents = []
        for name in self.layout["bodies"]:
            obj = bpy.data.objects.new(name, None)
            self.scene.collection.objects.link(obj)
            self.parents.append(obj)
        with np.load(args.take / "geometry.npz") as data:
            for shape in self.layout["shapes"]:
                self.shape(shape, data)
        drummer = next(
            i for i, n in enumerate(self.layout["bodies"]) if n.startswith("drums/") and n.endswith("/pelvis")
        )
        self.drum_y = float(self.poses[0, drummer, 1])
        self.room()
        self.grand_harp()
        before_score = set(self.scene.objects)
        self.music_pages()
        if "grand_cabinet" in self.layout["bodies"]:
            desk = self.parents[self.layout["bodies"].index("grand_cabinet")]
            for obj in set(self.scene.objects) - before_score:
                obj.parent = desk
        self.camera = bpy.data.objects.new("Concert camera", bpy.data.cameras.new("Concert lens"))
        self.scene.collection.objects.link(self.camera)
        self.scene.camera = self.camera
        if not args.detail:
            self.place_concert_cameras()

    def finish_materials(self):
        photograph = bpy.data.images.load(str(self.args.assets / "wood_table_001_diff_2k.jpg"))
        for key, vertical in (("maple", False), ("walnut", True), ("smoked oak", True)):
            m = self.materials[key]
            nodes = m.node_tree.nodes
            links = m.node_tree.links
            coords = nodes.new("ShaderNodeTexCoord")
            separate = nodes.new("ShaderNodeSeparateXYZ")
            links.new(coords.outputs["Object"], separate.inputs[0])
            offset = nodes.new("ShaderNodeMath")
            offset.operation = "ADD"
            links.new(separate.outputs["Y"], offset.inputs[0])
            links.new(nodes.new("ShaderNodeObjectInfo").outputs["Random"], offset.inputs[1])
            planar = nodes.new("ShaderNodeCombineXYZ")
            links.new(offset.outputs[0], planar.inputs[0])
            links.new(separate.outputs["Z" if vertical else "X"], planar.inputs[1])
            photo = nodes.new("ShaderNodeTexImage")
            photo.image = photograph
            links.new(planar.outputs[0], photo.inputs[0])
            tone = nodes.new("ShaderNodeValToRGB")
            links.new(photo.outputs["Color"], tone.inputs[0])
            for el, at, value in zip(tone.color_ramp.elements, (0.012, 0.15), (0.56, 1.0)):
                el.position = at
                el.color = (value, value, value, 1)
            socket = nodes.get("Principled BSDF").inputs["Base Color"]
            previous = socket.links[0].from_socket
            mix = nodes.new("ShaderNodeMixRGB")
            mix.blend_type = "MULTIPLY"
            mix.inputs[0].default_value = 0.80
            links.new(previous, mix.inputs[1])
            links.new(tone.outputs[0], mix.inputs[2])
            links.new(mix.outputs[0], socket)
        # Bookmatch a straight-grained strip from the wood photograph across the center seam.
        top = self.materials["varnished spruce"].node_tree
        coords = top.nodes.new("ShaderNodeTexCoord")
        xyz = top.nodes.new("ShaderNodeSeparateXYZ")
        top.links.new(coords.outputs["Generated"], xyz.inputs[0])
        mirror = top.nodes.new("ShaderNodeMath")
        mirror.operation = "SUBTRACT"
        top.links.new(xyz.outputs["Y"], mirror.inputs[0])
        mirror.inputs[1].default_value = 0.5
        absolute = top.nodes.new("ShaderNodeMath")
        absolute.operation = "ABSOLUTE"
        top.links.new(mirror.outputs[0], absolute.inputs[0])
        across = top.nodes.new("ShaderNodeMath")
        across.operation = "MULTIPLY_ADD"
        across.inputs[1].default_value = 0.17
        across.inputs[2].default_value = 0.715
        top.links.new(absolute.outputs[0], across.inputs[0])
        uv = top.nodes.new("ShaderNodeCombineXYZ")
        top.links.new(across.outputs[0], uv.inputs["X"])
        top.links.new(xyz.outputs["X"], uv.inputs["Y"])
        spruce_photo = top.nodes.new("ShaderNodeTexImage")
        spruce_photo.image = photograph
        top.links.new(uv.outputs[0], spruce_photo.inputs["Vector"])
        varnish = top.nodes.new("ShaderNodeValToRGB")
        for element, position, shade in zip(
            varnish.color_ramp.elements, (0.009, 0.095), ((0.20, 0.055, 0.013, 1), (0.36, 0.121, 0.031, 1))
        ):
            element.position = position
            element.color = shade
        top.links.new(spruce_photo.outputs["Color"], varnish.inputs[0])
        top.links.new(varnish.outputs["Color"], top.nodes.get("Principled BSDF").inputs["Base Color"])
        for key, scale, depth in (
            ("leather", 1100, 0.00016),
            ("drumskin", 1800, 0.000065),
            ("bronze", 680, 0.000027),
            ("ceramic", 1050, 0.000024),
        ):
            m = self.materials[key]
            nodes = m.node_tree.nodes
            links = m.node_tree.links
            coordinates = nodes.new("ShaderNodeTexCoord")
            if key == "bronze":
                texture = nodes.new("ShaderNodeTexWave")
                texture.wave_type = "RINGS"
                texture.rings_direction = "Z"
            else:
                texture = nodes.new("ShaderNodeTexNoise")
                texture.inputs["Detail"].default_value = 2.0
            texture.inputs["Scale"].default_value = scale
            links.new(coordinates.outputs["Object"], texture.inputs["Vector"])
            bump = nodes.new("ShaderNodeBump")
            bump.inputs["Distance"].default_value = depth
            bump.inputs["Strength"].default_value = 0.18
            links.new(texture.outputs["Fac"], bump.inputs["Height"])
            links.new(bump.outputs["Normal"], nodes.get("Principled BSDF").inputs["Normal"])

    def object(self, name, kind, scale, pose, mat, body=-1, mesh_id=None, data=None):
        # Share geometry and material between the six identical robot bodies.
        key = (mesh_id or kind, tuple(scale), mat)
        if key not in self.meshes:
            if mesh_id:
                verts = data[mesh_id + "_v"] * np.asarray(scale)
                faces = data[mesh_id + "_f"]
            else:
                verts, faces = primitive(kind, scale)
            mesh = bpy.data.meshes.new(name)
            mesh.from_pydata(verts, [], faces)
            mesh.update()
            if kind != "BOX":
                # Keep the planar lid, desk and keybed flat across their hard perimeter edges.
                mesh.set_sharp_from_angle(angle=math.radians(38))
                mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
                if kind in ("CYLINDER", "CONE"):
                    for p in mesh.polygons[-2:]:
                        p.use_smooth = False
            mesh.materials.append(self.materials[mat])
            self.meshes[key] = mesh
        obj = bpy.data.objects.new(name, self.meshes[key])
        self.scene.collection.objects.link(obj)
        if body >= 0:
            obj.parent = self.parents[body]
        obj.matrix_basis = matrix(pose)
        if kind == "BOX" and min(scale) > 0.001:
            b = obj.modifiers.new("Rounded edge", "BEVEL")
            b.width = min(scale) * 0.75 if mat in ("velour", "leather") else min(0.003, min(scale) * 0.23)
            b.segments = 3
            obj.modifiers.new("Corner normals", "WEIGHTED_NORMAL")
        if "throne_cushion" in name:
            bevel = obj.modifiers.new("Upholstered edge", "BEVEL")
            bevel.width = 0.012
            bevel.segments = 4
            obj.modifiers.new("Cushion normals", "WEIGHTED_NORMAL")
        if name == "white_key_face":
            edge = obj.modifiers.new("Keytop edges", "BEVEL")
            edge.width = 0.00045
            edge.segments = 3
            obj.modifiers.new("Keytop normals", "WEIGHTED_NORMAL")
        return obj

    @staticmethod
    def player_material(name, leaf, kind, color, scale):
        """Assign the robot and hand-tool finishes to the recorded collision and visual geometry."""
        if "head_sensor_enclosure" in name:
            mat = "polymer"
        elif "head_optical_window" in name:
            mat = "visor"
        elif "tactile_mallet" in name or "mallet_core" in name:
            mat = "leather"
        elif "_grip_collar" in name:
            mat = "rubber"
        elif "_wooden_" in name:
            mat = "maple"
        elif "finger_pick" in name:
            mat = "brass"
        elif kind == "CAPSULE":
            mat = "spruce" if max(scale) > 0.06 else "brass"
        elif "_finger" in leaf and "_link" in leaf:
            if leaf.endswith("_link4") and "geom_1_visual" in name:
                mat = "rubber"
            elif leaf.endswith("_link2"):
                mat = "link bearings"
            else:
                mat = "machined aluminum"
        elif leaf.endswith("_palm_link"):
            mat = "machined aluminum"
        elif kind in ("MESH", "CONVEX_MESH"):
            mat = (
                "graphite shell"
                if "torso_link" in leaf and color.mean() < 0.24
                else "ceramic"
                if color.mean() > 0.38
                else "polymer"
            )
        else:
            mat = "felt" if color[0] > 2 * color[1] else "brass"
        return mat

    def shape(self, s, data):
        name = s["label"]
        body = s["body"]
        kind = s["kind"]
        color = np.array(s["color"])
        x, y, z = s["pose"][:3]
        parent = self.layout["bodies"][body] if body >= 0 else ""
        leaf = parent.rsplit("/", 1)[-1]
        if kind not in ("BOX", "SPHERE", "ELLIPSOID", "MESH", "CYLINDER", "CONE", "CAPSULE", "CONVEX_MESH"):
            return
        if body < 0 and ((z < 0 and kind != "MESH") or x < -0.88):
            return
        if "/agile_one_sn/" in parent:
            mat = "Agile ONE SN " + " ".join(f"{channel:.2f}" for channel in color)
            if mat not in self.materials:
                self.materials[mat] = material(mat, tuple(color), 0.34 if color.max() > 0.1 else 0.43, 0.12)
        elif leaf == "free_bow":
            mat = (
                "ivory"
                if color.min() > 0.55
                else "leather"
                if kind == "CYLINDER"
                else "ebony"
                if color.max() < 0.16
                else "maple"
            )
        elif name.endswith("_bowed_D"):
            mat = "steel"
        elif parent and "/" in parent and "instrument_case" not in parent:
            mat = self.player_material(name, leaf, kind, color, s["scale"])
        elif "instrument_case" in parent:
            mat = (
                "varnished spruce"
                if name.endswith("_spruce_table")
                else "maple"
                if "varnished" in name or np.allclose(color, (0.43, 0.147, 0.054), atol=0.015)
                else "hole"
                if "soundhole" in name or "eye" in name
                else "ebony"
                if color.max() < 0.17
                else "spruce"
                if color[0] > 0.72 and color[2] < 0.4
                else "steel"
                if abs(color[0] - color[1]) < 0.11
                else "walnut"
            )
        elif "stand_foot" in name or "cymbal_felt" in name or "hi_hat_lower_felt" in name:
            mat = "rubber"
        elif "felt" in name:
            mat = "felt"
        elif "kick_resonant_head" in name:
            mat = "rubber"
        elif "drum_bottom_head" in name:
            mat = "drumskin"
        elif "drum_shell" in name:
            mat = "burgundy"
        elif (
            "chrome" in name or "tension_lug" in name or name in ("hi_hat_clutch", "hi_hat_pullrod", "hi_hat_seat_cup")
        ):
            mat = "chrome"
        elif "cushion" in name:
            mat = "leather"
        elif "chair" in name or "riser" in name:
            mat = "walnut"
        elif name.endswith("_surface") and leaf in ("snare", "floor_tom", "rack_tom"):
            mat = "drumskin"
        elif leaf in ("ride", "hi_hat") or "closed_bottom_hat" in name:
            mat = "bronze"
        elif body < 0 and kind == "BOX" and np.allclose(s["scale"][1:], (0.00075, 0.00075), atol=0.00002):
            mat = "brass" if y > 0.50 else "steel"
        elif "soundboard" in name:
            mat = "spruce"
        elif any(k in name for k in ("rim", "lid", "grand_leg", "fallboard", "grand_cheek", "desk", "key_slip")):
            mat = "brass" if "hinge" in name else "lacquer"
        elif color.min() > 0.57:
            mat = "ivory" if leaf.startswith("key_") else "drumskin"
        elif "caster_wheel" in name or (color[0] > 0.73 and color[1] > 0.39):
            mat = "brass"
        elif color[0] > 0.45 and color[1] < 0.12:
            mat = "burgundy"
        elif color[0] > 1.6 * color[1]:
            mat = "walnut"
        elif color[1] > 2 * color[0]:
            mat = "polymer"
        elif color.max() < 0.13:
            mat = "lacquer"
        else:
            mat = "steel"
        obj = self.object(name, kind, s["scale"], s["pose"], mat, body, s.get("mesh"), data)
        self.register_surface(obj, s, data, body)

    def register_surface(self, obj, s, data, body):
        if voice := s.get("vibrating_voice"):
            if not hasattr(self, "wave_q"):
                raise ValueError("Vibrating instrument geometry needs its Newton surface-motion recording.")
            cols = np.flatnonzero(self.wave_names == voice)
            rest = data[s["mesh"] + "_v"].copy()
            basis = data[voice + "_basis"][:, self.wave_orders[cols]]
            self.surfaces[voice] = (obj, rest, basis, cols, body)

    def shutter_frames(self):
        frames = np.arange(self.args.first_frame - 1, self.args.frames + 2, dtype=float)
        if self.args.proof:
            frames = np.r_[frames, 1 + np.asarray(self.args.proof) * self.args.fps]
        return np.unique((frames[:, None] + np.array([-0.225, -0.1125, 0.0, 0.1125, 0.225])).ravel())

    def animate_surfaces(self):
        """Sample physical mode weights across the camera shutter, including exact exposure centers."""
        if not self.surfaces:
            return
        frames = self.shutter_frames()
        times = self.args.at + (frames - 1) / (self.args.fps * self.args.slowdown)
        ticks = np.clip(times * self.wave_time - 1, 0, len(self.wave_q) - 1)
        first = ticks.astype(int)
        frac = ticks - first
        values = (1 - frac[:, None]) * self.wave_q[first] + frac[:, None] * self.wave_q[
            np.minimum(first + 1, len(self.wave_q) - 1)
        ]
        values[times <= 0] = 0
        linear = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
        for name, (obj, rest, basis, cols, _) in self.surfaces.items():
            obj.shape_key_add(name="Rest")
            keys = obj.data.shape_keys
            action = bpy.data.actions.new(name + " Newton surface")
            slot = action.slots.new(id_type="KEY", name=name)
            strip = action.layers.new("Newton vibrations").strips.new(type="KEYFRAME")
            curves = strip.channelbag(slot, ensure=True).fcurves
            animation = keys.animation_data_create()
            animation.action = action
            animation.action_slot = slot
            for mode, col in enumerate(cols):
                channel = values[:, col]
                if np.abs(channel).max() < 1e-10:
                    continue
                key = obj.shape_key_add(name=f"Mode {mode + 1}")
                key.slider_min = -10.0
                key.slider_max = 10.0
                vertices = rest.copy()
                vertices[:, 2] += 0.01 * basis[:, mode]
                key.data.foreach_set("co", vertices.ravel())
                samples = np.column_stack((frames, channel / 0.01)).astype(np.float32)
                curve = curves.new(key.path_from_id("value"))
                curve.keyframe_points.add(len(samples))
                curve.keyframe_points.foreach_set("co", samples.ravel())
                curve.keyframe_points.foreach_set("interpolation", np.full(len(samples), linear, dtype=np.int32))
                curve.update()

    def verify_surfaces(self):
        if not self.surfaces:
            return
        frame = (self.args.first_frame + self.args.frames) // 2
        self.scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        time = self.args.at + (frame - 1) / (self.args.fps * self.args.slowdown)
        tick = np.clip(time * self.wave_time - 1, 0, len(self.wave_q) - 1)
        i = int(tick)
        q = (1 - (tick - i)) * self.wave_q[i] + (tick - i) * self.wave_q[min(i + 1, len(self.wave_q) - 1)]
        if time <= 0:
            q = np.zeros_like(q)
        for name, (obj, rest, basis, cols, _) in self.surfaces.items():
            verts = np.empty_like(rest)
            obj.evaluated_get(graph).data.vertices.foreach_get("co", verts.ravel())
            expected = basis @ q[cols]
            if np.max(np.abs(verts[:, 2] - rest[:, 2] - expected)) > 1e-6:
                raise RuntimeError(f"{name} surface differs from the Newton capture at frame {frame}")
        self.scene.frame_set(self.scene.frame_start)

    def solid(self, name, pos, half, mat):
        return self.object(name, "BOX", half, (*pos, 0, 0, 0, 1), mat)

    def rod(self, name, a, b, r, mat):
        a, b = Vector(a), Vector(b)
        delta = b - a
        q = delta.to_track_quat("Z", "Y")
        p = (a + b) / 2
        return self.object(name, "CYLINDER", (r, delta.length / 2, 0), (*p, q.x, q.y, q.z, q.w), mat)

    def light(self, name, pos, target, watts, size, color):
        light = bpy.data.lights.new(name, "AREA")
        light.energy = watts
        light.shape = "DISK"
        light.size = size
        light.color = color
        obj = bpy.data.objects.new(name, light)
        self.scene.collection.objects.link(obj)
        obj.location = pos
        obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()

    def grand_harp(self):
        """Case finish around the measured string anchors and hammer strike line."""
        anchors = {}
        for s in self.layout["shapes"]:
            named = s["label"].startswith(("front_bearing_", "hitch_bearing_"))
            legacy = (
                s["body"] == -1 and s["kind"] == "BOX" and np.allclose(s["scale"], (0.003, 0.005, 0.038), atol=0.0001)
            )
            if named or legacy:
                x, y, z = s["pose"][:3]
                anchors.setdefault(y, []).append(x)
                string_z = z + s["scale"][2]
        centers = sorted((y, min(xs), max(xs)) for y, xs in anchors.items() if len(xs) == 2)
        if len(centers) != 88:
            return
        self.materials["cast iron"] = material("Bronzed plate", (0.37, 0.218, 0.069), 0.39, 0.62, 0.06)

        def rail(label, points, half, z0, z1, mat):
            verts = []
            faces = []
            for i, (x, y) in enumerate(points):
                verts.extend(((x - half, y, z0), (x + half, y, z0), (x + half * 0.78, y, z1), (x - half * 0.78, y, z1)))
                if i:
                    for j in range(4):
                        a = (i - 1) * 4 + j
                        b = (i - 1) * 4 + (j + 1) % 4
                        faces.append((a, b, b + 4, a + 4))
            end = len(verts) - 4
            faces.extend(((3, 2, 1, 0), (end, end + 1, end + 2, end + 3)))
            mesh = bpy.data.meshes.new(label)
            mesh.from_pydata(verts, [], faces)
            mesh.materials.append(self.materials[mat])
            obj = bpy.data.objects.new(label, mesh)
            self.scene.collection.objects.link(obj)
            edge = obj.modifiers.new("Cast fillets", "BEVEL")
            edge.width = 0.002
            edge.segments = 2
            obj.modifiers.new("Face normals", "WEIGHTED_NORMAL")

        rail(
            "Hitch pin plate", [(end + 0.011, y) for y, _, end in centers], 0.021, 0.682, string_z - 0.005, "cast iron"
        )
        rail(
            "Continuous bridge cap",
            [(end - 0.016, y) for y, _, end in centers],
            0.009,
            0.682,
            string_z - 0.003,
            "walnut",
        )
        rail("Front pinblock", [(start, y) for y, start, _ in centers], 0.011, 0.699, string_z - 0.006, "walnut")
        rail(
            "Plate flange",
            [(start - 0.030, y) for y, start, _ in centers],
            0.016,
            string_z - 0.016,
            string_z + 0.006,
            "cast iron",
        )
        for index in (8, 32, 54, 75):
            y, start, end = centers[index]
            if end - start < 0.14:
                continue
            self.rod(
                "Cast plate strut",
                (start - 0.030, y, string_z + 0.009),
                (end - 0.025, y + 0.007, string_z + 0.007),
                0.011,
                "cast iron",
            )
            self.object(
                "Plate bolt", "CYLINDER", (0.006, 0.003, 0), (start - 0.030, y, string_z + 0.018, 0, 0, 0, 1), "steel"
            )

    def music_pages(self):
        """Two printed pages on the grand's sloping desk, engraved from the played melody."""
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from score import arrangement

        if not any(s["label"] == "music_desk" for s in self.layout["shapes"]):
            return
        title = "Jingle Bells"
        melody = arrangement(60)[0][0]
        beat0 = melody[0].time
        report_path = self.args.take / "performance.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        if report.get("score_file", "").endswith(".mid"):
            from score import Stroke

            name = Path(report["score_file"]).stem
            title = {"ode": "Ode to Joy", "mary": "Mary Had a Little Lamb"}.get(name, name.replace("-", " ").title())
            parts = report.get("piano_notation")
            if parts is None:
                plan = json.loads((self.args.take / "controller.json").read_text())
                parts = plan["hands"]["piano_right"]["strokes"]
            changes = report["tempo_map"]
            seconds = np.array([c["score_s"] for c in changes])
            rates = np.array([c["bpm"] / 60 for c in changes])
            beats = np.r_[0.0, np.cumsum(np.diff(seconds) * rates[:-1])]
            melody = []
            for stroke in parts:
                t = stroke["time"] - 0.8
                k = max(0, np.searchsorted(seconds, t, side="right") - 1)
                melody.append(Stroke(float(beats[k] + (t - seconds[k]) * rates[k]), stroke["voice"], stroke["accent"]))
            beat0 = 0.0
        origin = Vector((0.548, self.middle_e + 0.150, 0.792))
        right = Vector((0, -1, 0))
        up = Vector((0.402, 0, 0.916))
        front = right.cross(up)
        width = 0.164

        def point(x, y, z=0.0):
            curl = 0.0014 * (1 - math.cos(2 * math.pi * x / width))
            return origin + x * right + y * up + (z + curl) * front

        def surface(label, vertices, faces, mat):
            mesh = bpy.data.meshes.new(label)
            mesh.from_pydata(vertices, [], faces)
            mesh.materials.append(mat)
            obj = bpy.data.objects.new(label, mesh)
            self.scene.collection.objects.link(obj)

        paper = material("Uncoated score stock", (0.75, 0.69, 0.55), 0.78)
        vertices = []
        faces = []
        for page in range(2):
            for i in range(17):
                x = page * width + i * width / 16
                vertices.extend((point(x, 0.002), point(x, 0.218)))
                if i:
                    j = len(vertices) - 4
                    faces.append((j, j + 2, j + 3, j + 1))
        surface("Score leaves", vertices, faces, paper)
        ink = material("Printed graphite", (0.014, 0.014, 0.014), 0.84)
        vertices = []
        faces = []

        def ink_polygon(coords):
            j = len(vertices)
            vertices.extend(point(x, y, 0.00032) for x, y in coords)
            faces.append(tuple(range(j, len(vertices))))

        def line(x, y, x1, y1, weight):
            dx = x1 - x
            dy = y1 - y
            length = math.hypot(dx, dy)
            a = -dy * weight / (2 * length)
            b = dx * weight / (2 * length)
            # Long staff lines must bend with the sheet between their endpoints.
            steps = max(1, math.ceil(abs(dx) / (width / 16)))
            for i in range(steps):
                start = (x + dx * i / steps, y + dy * i / steps)
                end = (x + dx * (i + 1) / steps, y + dy * (i + 1) / steps)
                ink_polygon(
                    (
                        (start[0] + a, start[1] + b),
                        (start[0] - a, start[1] - b),
                        (end[0] - a, end[1] - b),
                        (end[0] + a, end[1] + b),
                    )
                )

        spacing = 0.0026
        for page in range(2):
            x0 = page * width + 0.010
            x1 = (page + 1) * width - 0.009
            for row in range(4):
                y = 0.162 - row * 0.0415
                for k in range(5):
                    line(x0, y + k * spacing, x1, y + k * spacing, 0.00026)
                for x in (x0, x0 + 0.5 * (x1 - x0), x1):
                    line(x, y, x, y + 4 * spacing, 0.00027)
                start = page * 32 + row * 8
                for j, stroke in enumerate(melody):
                    t = stroke.time - beat0 - start
                    if not 0 <= t < 8:
                        continue
                    x = x0 + 0.005 + t / 8 * (x1 - x0 - 0.007)
                    dy = {60: -2, 62: -1, 64: 0, 65: 1, 67: 2}[stroke.voice + 21]
                    sy = y + dy * spacing / 2
                    duration = melody[j + 1].time - stroke.time if j + 1 < len(melody) else 4
                    angles = np.linspace(0, 2 * math.pi, 13)
                    ellipse = [
                        (x + 0.0020 * math.cos(a), sy + 0.00125 * math.sin(a) + 0.00035 * math.cos(a)) for a in angles
                    ]
                    if duration < 1.6:
                        ink_polygon(ellipse[:-1])
                    else:
                        for a, b in zip(ellipse, ellipse[1:]):
                            line(*a, *b, 0.00052)
                    if duration < 3.5:
                        line(x + 0.00185, sy, x + 0.00185, sy + 0.0094, 0.00030)
                    if duration < 0.8:
                        ink_polygon(
                            (
                                (x + 0.00185, sy + 0.0094),
                                (x + 0.0046, sy + 0.0073),
                                (x + 0.0048, sy + 0.0054),
                                (x + 0.002, sy + 0.007),
                            )
                        )
                    if dy <= -2:
                        line(x - 0.003, sy, x + 0.003, sy, 0.00025)
        surface("Score engraving", vertices, faces, ink)
        for page, title in enumerate((title, title + "   ·   2")):
            font = bpy.data.curves.new(title, "FONT")
            font.body = title
            font.align_x = "CENTER"
            font.size = 0.009
            font.materials.append(ink)
            obj = bpy.data.objects.new(title, font)
            self.scene.collection.objects.link(obj)
            obj.rotation_euler = Matrix((right, up, front)).transposed().to_euler()
            obj.location = point((page + 0.5) * width, 0.193, 0.00036)

    def garland(self):
        # One mesh for the evergreen needles, with real depth and individual shadows.
        pine = material("Fir needles", (0.020, 0.078, 0.044), 0.55)
        lamp = material("Warm filament", (0.95, 0.6, 0.22), 0.3)
        shader = lamp.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Emission Color"].default_value = (1, 0.51, 0.18, 1)
        shader.inputs["Emission Strength"].default_value = 5
        self.materials["lamp"] = lamp
        self.materials["ornament"] = material("Oxide red glass", (0.23, 0.009, 0.012), 0.17, 0.48, 0.43)
        rng = np.random.default_rng(23)
        verts = []
        faces = []

        def center(y):
            return np.array([-1.26, y, 1.72 + 0.23 * np.cos(y * np.pi / 1.4)])

        for y in np.arange(-4.02, 4.03, 0.055):
            a = center(y)
            b = center(y + 0.057)
            self.rod("Fir stem", a, b, 0.003, "walnut")
            for _ in range(32):
                angle = rng.uniform(0, 2 * np.pi)
                direction = np.array([np.cos(angle), -0.67, np.sin(angle)])
                length = rng.uniform(0.025, 0.084)
                root = a + np.array([0, rng.uniform(-0.025, 0.025), 0])
                mid = root + direction * length * 0.58
                spread = np.array([-np.sin(angle), 0, np.cos(angle)]) * 0.0017
                k = len(verts)
                verts.extend((root, mid - spread, root + direction * length, mid + spread))
                faces.append((k, k + 1, k + 2, k + 3))
        mesh = bpy.data.meshes.new("Fir needles")
        mesh.from_pydata(verts, [], faces)
        mesh.materials.append(pine)
        obj = bpy.data.objects.new("Holiday garland", mesh)
        self.scene.collection.objects.link(obj)
        for i, y in enumerate(np.arange(-3.95, 4.01, 0.143)):
            p = center(y)
            p[0] += 0.035
            p[2] -= rng.uniform(0.018, 0.048)
            self.object("Fairy light", "SPHERE", (0.006,) * 3, (*p, 0, 0, 0, 1), "lamp")
            if i % 4 == 1:
                p[2] -= 0.044
                self.rod("Ornament wire", p, p + [0, 0, 0.058], 0.0007, "brass")
                self.object("Glass bauble", "SPHERE", (0.022,) * 3, (*p, 0, 0, 0, 1), "ornament" if i % 3 else "brass")

    def room(self):
        world = bpy.data.worlds.new("Studio reflections")
        world.use_nodes = True
        self.scene.world = world
        n = world.node_tree.nodes
        bg = n.get("Background")
        env = n.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(self.args.assets / "studio_small_09_2k.hdr"))
        world.node_tree.links.new(env.outputs[0], bg.inputs[0])
        bg.inputs[1].default_value = 0.12
        floor = material("Oiled boards", (0.2, 0.1, 0.04), 0.37)
        nodes = floor.node_tree.nodes
        links = floor.node_tree.links
        tc = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeVectorMath")
        mapping.operation = "MULTIPLY"
        mapping.inputs[1].default_value = (0.53, 0.53, 1)
        links.new(tc.outputs["Object"], mapping.inputs[0])
        tx = nodes.new("ShaderNodeTexImage")
        tx.image = bpy.data.images.load(str(self.args.assets / "wood_floor_worn_diff_2k.jpg"))
        links.new(mapping.outputs[0], tx.inputs[0])
        floor_tint = nodes.new("ShaderNodeMixRGB")
        floor_tint.blend_type = "MULTIPLY"
        floor_tint.inputs[0].default_value = 1.0
        floor_tint.inputs[2].default_value = (0.62, 0.69, 0.77, 1)
        links.new(tx.outputs[0], floor_tint.inputs[1])
        links.new(floor_tint.outputs[0], nodes.get("Principled BSDF").inputs["Base Color"])
        normals = nodes.new("ShaderNodeTexImage")
        normals.image = bpy.data.images.load(str(self.args.assets / "wood_floor_worn_nor_gl_2k.jpg"))
        normals.image.colorspace_settings.name = "Non-Color"
        links.new(mapping.outputs[0], normals.inputs[0])
        bump = nodes.new("ShaderNodeNormalMap")
        bump.inputs["Strength"].default_value = 0.34
        links.new(normals.outputs[0], bump.inputs["Color"])
        links.new(bump.outputs[0], nodes.get("Principled BSDF").inputs["Normal"])
        self.materials["floor"] = floor
        self.solid("Stage boards", (0, 0, -0.020), (8, 9, 0.02), "floor")
        self.solid("Rear wall", (-1.44, 0, 2.05), (0.12, 8, 2.06), "polymer")
        for j in range(-55, 56):
            self.solid("Acoustic oak fin", (-1.318, j * 0.105, 1.97), (0.027, 0.039, 1.98), "smoked oak")
        self.garland()
        report = self.args.take / "performance.json"
        listener = json.loads(report.read_text())["listener_xyz_m"] if report.exists() else (2.3, 0, 1.3)
        center = Vector(listener)
        base = Vector((center.x, center.y, 0))
        for angle in (0, 2.09, 4.19):
            self.rod(
                "Recording tripod",
                base + Vector((0, 0, 0.15)),
                base + Vector((0.19 * math.cos(angle), 0.19 * math.sin(angle), 0.012)),
                0.005,
                "polymer",
            )
        self.rod("Recording mast", base, center - Vector((0, 0, 0.045)), 0.006, "polymer")
        self.rod("Stereo bar", center + Vector((0, -0.09, -0.045)), center + Vector((0, 0.09, -0.045)), 0.004, "steel")
        for side in (-1, 1):
            capsule = center + Vector((0, 0.09 * side, 0))
            barrel = Vector((0.064, 0.032 * side, -0.030))
            self.rod("Condenser barrel", capsule + barrel * 0.20, capsule + barrel, 0.009, "polymer")
            self.rod("Condenser grille", capsule, capsule + barrel * 0.21, 0.009, "steel")
            self.rod("Mic clip", capsule + barrel * 0.60, capsule - Vector((0, 0, 0.045)), 0.003, "polymer")
        # The reverse camera sees the seating beyond the stage and microphone pair.
        self.solid("House rear", (7.2, 0, 1.7), (0.12, 5.2, 1.85), "polymer")
        for row in range(4):
            x = 3.15 + row * 0.87
            level = 0.115 * row
            self.solid("House riser", (x + 0.17, 0, level / 2 - 0.004), (0.435, 4.10, max(0.008, level / 2)), "walnut")
            for side in (-1, 1):
                for seat in range(6):
                    y = side * (0.61 + 0.53 * seat)
                    self.solid("Seat support", (x + 0.04, y, level + 0.18), (0.027, 0.065, 0.18), "polymer")
                    self.solid("House seat", (x, y, level + 0.375), (0.18, 0.218, 0.035), "velour")
                    back = self.solid(
                        "Upholstered seat back", (x + 0.179, y, level + 0.55), (0.043, 0.219, 0.199), "velour"
                    )
                    back.rotation_euler.y = 0.091
                    for sign in (-1, 1):
                        self.rod(
                            "Arm rest",
                            (x - 0.11, y + sign * 0.226, level + 0.52),
                            (x + 0.17, y + sign * 0.226, level + 0.53),
                            0.013,
                            "walnut",
                        )
        # Pleated side curtains across tall, dark wings.
        for y in (-4.35, 4.25):
            verts = []
            faces = []
            for i in range(129):
                x = -2.3 + i * 0.030
                for z in (0.007, 4.2):
                    verts.append((x, y + 0.064 * math.cos(i * 0.33) + 0.011 * math.sin(i * 0.63), z))
                if i:
                    faces.append((2 * i - 2, 2 * i, 2 * i + 1, 2 * i - 1))
            m = bpy.data.meshes.new("Velvet folds")
            m.from_pydata(verts, [], faces)
            m.materials.append(self.materials["velour"])
            obj = bpy.data.objects.new("Theatre velvet", m)
            self.scene.collection.objects.link(obj)
            for p in m.polygons:
                p.use_smooth = True
        self.light("Amber overhead", (1.4, -2.0, 4.0), (0, 0, 0.6), 255, 1.65, (1, 0.80, 0.62))
        self.light("Cool fill", (2.8, 3.4, 2.9), (0.1, 0.7, 0.8), 160, 2.9, (0.73, 0.84, 1))
        self.light("Warm rim", (-1.3, -1.8, 3.2), (0, 0, 0.85), 190, 1.6, (1, 0.72, 0.46))
        self.light("Piano lid strip", (-0.8, 2.5, 2.8), (0.8, 0.5, 0.8), 160, 1.15, (1, 0.83, 0.60))

    def animate(self):
        """Expose recorded poses to Cycles at subframes for a finite camera shutter."""
        frames = 1 + (np.arange(len(self.poses)) / self.pose_fps - self.args.at) * self.args.fps * self.args.slowdown
        shutter = self.shutter_frames()
        playback_rate = self.args.fps * self.args.slowdown
        if self.args.detail == "keyboard" and self.keys:
            # Blender merges nearly coincident F-curve keys. In a cropped shot a shutter
            # sample can land beside a 30 Hz frame. Use the actual solver ticks throughout.
            first, last = self.args.at + (shutter[[0, -1]] - 1) / playback_rate
            end_tick = len(next(iter(self.keys.values()))) - 1
            start, end = np.clip(
                [math.floor(first / self.tilt_dt) - 1, math.ceil(last / self.tilt_dt) + 1], 0, end_tick
            )
            times = np.arange(start, end + 1) * self.tilt_dt
            detail_frames = 1 + (times - self.args.at) * playback_rate
        else:
            detail_frames = np.unique(np.r_[frames, shutter])
            times = self.args.at + (detail_frames - 1) / playback_rate
        for j, obj in enumerate(self.parents):
            motion = self.poses[:, j].copy()
            frames_for_body = frames
            name = self.layout["bodies"][j]
            if name in self.keys:
                angles = self.keys[name]
                q = np.interp(times / self.tilt_dt, np.arange(len(angles)), angles)
                motion = np.tile(motion[0], (len(q), 1))
                motion[:, 4], motion[:, 6] = -np.sin(q / 2), np.cos(q / 2)
                frames_for_body = detail_frames
            elif j in self.string_bodies:
                motion = self.string_motion[:, self.string_bodies[j]].copy()
                frames_for_body = 1 + (np.arange(len(motion)) / self.string_fps - self.args.at) * playback_rate
            elif j in self.piano_bodies:
                motion = self.piano_motion[:, self.piano_bodies[j]].copy()
                frames_for_body = 1 + (np.arange(len(motion)) / self.piano_fps - self.args.at) * playback_rate
            elif self.tilt is not None and name == self.args.detail:
                # Resolve the washer hinges at their native 1,200 Hz for slow motion.
                # At rest both hinge frames coincide with the original plate center.
                motion_time = np.arange(len(self.tilt) + 1) * self.tilt_dt
                lo = max(0, int(self.args.at / self.tilt_dt) - 2)
                stop = self.args.at + self.args.frames / (self.args.fps * self.args.slowdown)
                hi = min(len(motion_time), math.ceil(stop / self.tilt_dt) + 2)
                center = Vector(motion[0, :3])
                moving = []
                for n in range(lo, hi):
                    x, y, z = self.tilt[n - 1] if n else (0, 0, 0)
                    rot = Quaternion((1, 0, 0), x) @ Quaternion((0, 1, 0), y)
                    location = center + rot @ Vector((0, 0, z))
                    moving.append((*location, rot.x, rot.y, rot.z, rot.w))
                motion = np.asarray(moving)
                frames_for_body = 1 + (motion_time[lo:hi] - self.args.at) * self.args.fps * self.args.slowdown
            quaternion = motion[:, 3:]
            signs = np.where(np.sum(quaternion[1:] * quaternion[:-1], axis=1) < 0, -1, 1)
            quaternion[1:] *= np.cumprod(signs)[:, None]
            obj.rotation_mode = "QUATERNION"
            # Assign the stored hemisphere explicitly. Matrix decomposition may negate
            # a quaternion, which breaks a rotation when only some channels have curves.
            obj.location = motion[0, :3]
            obj.rotation_quaternion = quaternion[0, [3, 0, 1, 2]]
            curves = None
            for path, values in (("location", motion[:, :3]), ("rotation_quaternion", quaternion[:, [3, 0, 1, 2]])):
                for axis, channel in enumerate(values.T):
                    if np.ptp(channel) < 1e-6:
                        continue
                    if curves is None:
                        action = bpy.data.actions.new(obj.name + " measured")
                        slot = action.slots.new(id_type="OBJECT", name=obj.name)
                        strip = action.layers.new("Newton poses").strips.new(type="KEYFRAME")
                        curves = strip.channelbag(slot, ensure=True).fcurves
                        animation = obj.animation_data_create()
                        animation.action = action
                        animation.action_slot = slot
                    changed = np.diff(channel) != 0
                    keep = np.r_[True, changed] | np.r_[changed, True]
                    keep[[0, -1]] = True
                    curve = curves.new(path, index=axis)
                    samples = np.column_stack((frames_for_body[keep], channel[keep])).astype(np.float32)
                    curve.keyframe_points.add(len(samples))
                    curve.keyframe_points.foreach_set("co", samples.ravel())
                    linear = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
                    curve.keyframe_points.foreach_set("interpolation", np.full(len(samples), linear, dtype=np.int32))
                    curve.update()
        self.animate_surfaces()
        self.scene.render.use_motion_blur = True
        self.scene.render.motion_blur_shutter = 0.45

    def verify_playback(self):
        """Check evaluated movie transforms against Newton at three interior capture times."""
        lo = min(len(self.poses) - 1, math.ceil(self.args.at * self.pose_fps))
        hi = len(self.poses) - 1
        if self.args.detail:
            hi = min(
                hi,
                max(lo, int((self.args.at + self.args.frames / (self.args.fps * self.args.slowdown)) * self.pose_fps)),
            )
        for sample in np.unique(np.linspace(lo, hi, 7, dtype=int)[1::2]):
            frame = 1 + (sample / self.pose_fps - self.args.at) * self.args.fps * self.args.slowdown
            self.scene.frame_set(math.floor(frame), subframe=frame % 1)
            graph = bpy.context.evaluated_depsgraph_get()
            for obj, pose in zip(self.parents, self.poses[sample], strict=True):
                actual = obj.evaluated_get(graph).matrix_world
                if np.max(np.abs(np.asarray(actual) - np.asarray(matrix(pose)))) > 0.00005:
                    raise RuntimeError(f"{obj.name} does not follow its Newton recording at sample {sample}")
        self.scene.frame_set(self.scene.frame_start)

    def drum_grip_view(self):
        """Frame both native hands, the snare and the hi-hat from the audience side."""
        y = self.drum_y
        return (0.98, y + 0.17, 1.54), (0.28, y + 0.08, 0.69), 42, 11

    def keyboard_view(self):
        y = self.middle_e
        return (0.255, y + 0.165, 0.789), (0.393, y, 0.717), 44, 14

    def place_concert_cameras(self):
        """Bind each cut to a stationary camera so the shutter stays within a shot."""
        y = self.drum_y
        free_sticks = "drums/left_stick" in self.layout["bodies"]
        wide = ((5.65, -1.05, 2.77), (0.32, -0.18, 0.70), 30)
        shots = [
            (0, *wide),
            (32.70, *wide),
            (0.98, *self.keyboard_view()),
            (3.78, (-1.13, self.middle_e + 0.11, 1.54), (0.28, self.middle_e, 0.68), 31),
            (8.65 if free_sticks else 7.25, (1.28, 0.67, 1.54), (0.15, 1.72, 1.08), 44),
            (7.62 if free_sticks else 9.25, (2.45, -1.74, 0.46), (1.07, 0.32, 0.43), 32),
            (10.7, (0.305, self.middle_e - 0.208, 0.815), (0.385, self.middle_e - 0.005, 0.719), 44, 11),
            (13.30, (1.94, y - 0.55, 1.15), (0.19, y, 0.54), 29),
            (14.8, (-0.44, y + 0.02, 1.94), (0.36, y - 0.015, 0.54), 34),
            (16.4, (1.82, y - 2.28, 1.06), (0.14, y - 1.73, 0.59), 27),
            (19.0, (0.58, y - 2.42, 0.90), (0.25, y - 1.72, 0.636), 55),
            (20.8, (-0.81, 0.17, 5.35), (0.34, -0.13, 0.65), 24),
            (26.25, (0.74, -0.05, 0.245), (0.31, 0.54, 0.17), 34),
            (27.6, (0.98, y - 1.71, 1.37), (0.18, y - 0.72, 1.07), 37),
            (29.3, (-0.24, self.middle_e + 0.86, 1.37), (0.39, self.middle_e + 0.02, 0.68), 43),
        ]
        if free_sticks:
            # Let the first snare-to-ride transfer play through before cutting to the quartet.
            shots.append((6.50, *self.drum_grip_view()))
            shots.append((9.12, (0.37, y + 0.88, 0.703), (0.24, y + 0.365, 0.684), 47, 11))
        if "violin_1/free_bow" in self.layout["bodies"]:

            def violin_view(desk, eye, target, lens):
                body = self.layout["bodies"].index(desk + "/free_bow")
                station = self.poses[0, body, 1]
                return (eye[0], station + eye[1], eye[2]), (target[0], station + target[1], target[2]), lens

            case = next(
                i
                for i, n in enumerate(self.layout["bodies"])
                if n.startswith("violin_2/") and n.endswith("/instrument_case")
            )
            violin = matrix(self.poses[0, case])
            shots.extend(
                [
                    (2.28, *violin_view("violin_1", (2.25, 0.30, 1.48), (0.11, 0.45, 1.21), 34)),
                    (5.20, *violin_view("violin_2", (0.84, -0.47, 1.48), (0.15, 0.07, 1.15), 46)),
                    (11.82, *violin_view("violin_1", (0.87, -0.24, 1.45), (0.14, 0.12, 1.15), 43)),
                    (21.9, *violin_view("violin_2", (1.65, -0.45, 1.37), (0.14, -0.27, 1.11), 37)),
                    (24.4, violin @ Vector((-0.12, -0.13, 0.53)), violin @ Vector((0.046, 0, -0.02)), 45, 11),
                    (30.27, *violin_view("violin_1", (2.05, 0.20, 1.43), (0.14, 0.46, 1.18), 34)),
                ]
            )
        else:
            shots.append((24.4, (0.97, 3.47, 1.42), (0.15, 2.54, 1.08), 41))
        report_path = self.args.take / "performance.json"
        report = json.loads(report_path.read_text()) if report_path.is_file() else {}
        if report.get("score_file", "").endswith(".mid") and report["duration_s"] < 18:
            duration = report["duration_s"]
            views = {at: shot for at, *shot in shots}
            # Give a short score a full-band opening and cadence and one view of each section.
            shots = [
                (0.0, *wide),
                (0.13 * duration, *views[0.98]),
                (0.29 * duration, *views.get(2.28, wide)),
                (0.45 * duration, *self.drum_grip_view()),
                (0.60 * duration, *views[16.4]),
                (0.74 * duration, *views.get(5.20, wide)),
                (0.88 * duration, *wide),
            ]
        for i, (at, *view) in enumerate(sorted(shots, key=lambda shot: shot[0])):
            cam = (
                self.camera if i == 0 else bpy.data.objects.new(f"Camera {i + 1}", bpy.data.cameras.new("Concert lens"))
            )
            if i:
                self.scene.collection.objects.link(cam)
            self.aim(cam, *view)
            frame = 1 + math.ceil((at - self.args.at) * self.args.fps * self.args.slowdown - 1e-8)
            self.scene.timeline_markers.new(cam.name, frame=frame).camera = cam

    def frame(self, scene, *_):
        if not self.args.detail:
            return
        if self.args.detail == "keyboard":
            self.aim(self.camera, *self.keyboard_view())
        elif self.args.detail == "drum_grips":
            self.aim(self.camera, *self.drum_grip_view())
        else:
            time = max(0.0, self.args.at + (scene.frame_current_final - 1) / (self.args.fps * self.args.slowdown))
            _, rest, _, _, body = self.surfaces[self.args.detail]
            anchor = matrix(self.poses[min(round(time * self.pose_fps), len(self.poses) - 1), body])
            if self.args.detail in ("ride", "hi_hat"):
                local = Vector((-0.035, 0.01, 0.0))
                look = Vector(self.poses[0, body, :3]) + local
                eye = look + Vector((0.46, -0.31, 0.14))
                lens = 44
            else:
                local = Vector((0, float(rest[:, 1].mean()), 0))
                look = anchor @ local
                eye = anchor @ (local + Vector((0.15, -0.095, 0.07)))
                lens = 58
            self.aim(self.camera, eye, look, lens)

    @staticmethod
    def aim(cam, eye, look, lens, fstop=5.6):
        eye = Vector(eye)
        look = Vector(look)
        cam.location = eye
        cam.rotation_euler = (look - eye).to_track_quat("-Z", "Y").to_euler()
        cam.data.lens = lens
        cam.data.dof.use_dof = True
        cam.data.dof.focus_distance = (look - eye).length
        cam.data.dof.aperture_fstop = fstop
        cam.data.clip_start = 0.015


def set_renderer(scene, engine, samples):
    """Photograph the same recorded poses with Cycles or Eevee."""
    if engine == "eevee":
        scene.render.engine = "BLENDER_EEVEE_NEXT"
        scene.eevee.taa_render_samples = samples
        return
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for mode in ("OPTIX", "CUDA", "HIP", "METAL"):
        try:
            prefs.compute_device_type = mode
            prefs.refresh_devices()
        except TypeError:
            continue
        if any(d.type == mode for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == mode
            scene.cycles.device = "GPU"
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
            scene.cycles.denoising_use_gpu = prefs.has_oidn_gpu_devices()
            break


def main():
    p = argparse.ArgumentParser()
    p.add_argument("take", type=Path)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--proof", nargs="+", type=float, help="Photograph these camera times as individual JPEGs.")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--time", type=float)
    p.add_argument("--detail", help="Watch the keyboard or follow one recorded vibrating voice.")
    p.add_argument("--at", type=float, default=0.0)
    p.add_argument("--slowdown", type=float, default=1.0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--engine", choices=("cycles", "eevee"), default="cycles")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--frames", type=int, required=True)
    p.add_argument("--first-frame", type=int, default=1)
    args = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    stage = Stage(args)
    scene = stage.scene
    set_renderer(scene, args.engine, args.samples)
    scene.render.resolution_x = args.width
    scene.render.resolution_y = max(2, 2 * round(args.width * 9 / 32))
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True
    scene.render.fps = args.fps
    scene.view_settings.view_transform = "AgX"
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 95
    scene.render.filepath = str(args.output.resolve())
    scene.frame_start = args.first_frame
    scene.frame_end = args.frames
    bpy.app.handlers.frame_change_pre.append(stage.frame)
    stage.animate()
    stage.verify_playback()
    stage.verify_surfaces()
    stage.frame(scene)
    if args.proof:
        args.output.mkdir(parents=True, exist_ok=True)
        for moment in args.proof:
            frame = 1 + moment * args.fps
            scene.frame_set(math.floor(frame), subframe=frame % 1)
            scene.render.filepath = str((args.output / f"at-{moment:05.2f}.jpg").resolve())
            bpy.ops.render.render(write_still=True)
    elif args.time is None:
        bpy.ops.render.render(animation=True)
    else:
        frame = 1 + args.time * args.fps
        scene.frame_set(math.floor(frame), subframe=frame % 1)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
