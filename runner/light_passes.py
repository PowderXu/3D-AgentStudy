"""Render modeling-only light-group responses and plate backgrounds for V9 fitting."""

import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector
import numpy as np

from room_render import configure_camera


def camera_pose(record):
    cv = np.asarray(record["c2w"]) @ np.diag([1, -1, -1, 1])
    up = Matrix([[1,0,0,0], [0,0,-1,0], [0,1,0,0], [0,0,0,1]])
    return up @ Matrix(cv)


def setup(draft, cameras):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(draft.resolve()), merge_vertices=False)
    scene = bpy.context.scene
    for obj in scene.objects:
        if obj.type in ("CAMERA", "LIGHT"):
            obj.hide_render = True
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 3
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 2
    scene.cycles.sample_clamp_indirect = 0
    scene.render.resolution_percentage = 100
    scene.render.resolution_x, scene.render.resolution_y = 384, 288
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.82
    scene.world = bpy.data.worlds.new("Dome")
    scene.world.color = (0.44, 0.46, 0.51)
    sources = {"Dome": scene.world}
    train = list(cameras)
    for slot, i in enumerate(np.linspace(0, len(train)-1, 3, dtype=int)):
        origin = camera_pose(cameras[train[i]]).translation
        bpy.ops.object.light_add(type="AREA", location=origin)
        lamp = bpy.context.object
        lamp.name = f"StudyLamp{slot}"
        lamp.data.shape = "DISK"
        lamp.data.size, lamp.data.energy = 1.9, 62
        lamp.rotation_euler = Vector((0, 0, -1)).to_track_quat("-Z", "Y").to_euler()
        sources[lamp.name] = lamp
    for name, source in sources.items():
        scene.view_layers[0].lightgroups.add(name=name)
        source.lightgroup = name
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    camera.data.clip_start, camera.data.clip_end = 0.02, 35
    camera.data.sensor_fit, camera.data.sensor_width = "HORIZONTAL", 36
    scene.camera = camera
    return scene, sources


def render(root):
    work = root / "modeling/jobs/room/work"
    cameras = json.loads((work / "cameras.json").read_text())
    info = json.loads((root / "passes.json").read_text())
    directory = root / "plates"
    directory.mkdir(exist_ok=True)
    scene, sources = setup(root / "modeling/draft.glb", cameras)
    image = scene.render.image_settings

    def expose(i, path):
        rec = cameras[str(i)]
        scene.camera.matrix_world = camera_pose(rec)
        configure_camera(scene, scene.camera, dict(rec, intrinsics=rec["K"]))
        scene.render.filepath = str(path.resolve())
        render = scene.render
        aspect = render.pixel_aspect_x, render.pixel_aspect_y
        if path.suffix != ".exr" or aspect == (1.0, 1.0):
            bpy.ops.render.render(write_still=True)
            return
        # Non-square pixels break Blender's multilayer EXR writer. Preserve the
        # calibrated projection during rendering. Only the stored array uses
        # square pixel metadata, as the fitter indexes it by row and column.
        bpy.ops.render.render()
        try:
            render.pixel_aspect_x = render.pixel_aspect_y = 1.0
            bpy.data.images["Render Result"].save_render(render.filepath, scene=scene)
        finally:
            render.pixel_aspect_x, render.pixel_aspect_y = aspect

    powers = directory / "powers.json"
    if not powers.exists():
        for i in info["lights"]:
            image.media_type = "MULTI_LAYER_IMAGE"
            expose(i, directory / f"{i}.exr")
            image.media_type = "IMAGE"
            image.file_format = "PNG"
            bpy.data.images["Render Result"].save_render(str((directory / f"{i}.png").resolve()))
        return

    values = json.loads(powers.read_text())["powers"]
    for name, source in sources.items():
        if name == "Dome":
            source.color = tuple(c * values[name] for c in source.color)
        else:
            source.data.energy *= values[name]
    image.media_type = "IMAGE"
    image.file_format = "PNG"
    for i in info["lights"]:
        expose(i, directory / f"solved-{i}.png")
    for key, pane in info["panes"].items():
        folder = directory / key
        folder.mkdir(exist_ok=True)
        obj = bpy.data.objects[pane["name"]]
        material = obj.material_slots[pane["material"]]
        original = material.material
        void = bpy.data.materials.new("Unobstructed")
        void.use_nodes = True
        nodes = void.node_tree.nodes
        clear = nodes.new("ShaderNodeBsdfTransparent")
        void.node_tree.links.new(clear.outputs[0], nodes.get("Material Output").inputs["Surface"])
        material.material = void
        for i in pane["frames"]:
            expose(i, folder / f"bare-{i}.png")
        material.material = original


if __name__ == "__main__":
    render(Path(sys.argv[-1]))
