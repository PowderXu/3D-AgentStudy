"""Same fixed lighting and scanner cameras for every frozen submission."""

import json, bpy
from mathutils import Matrix, Vector
from pathlib import Path
import numpy as np


def configure_camera(scene, camera, record):
    k = np.array(record["intrinsics"], dtype=float).reshape(3, 3)
    aspect = 1.0
    if "valid_rect_depth" in record:
        # For converted scans K describes integer depth samples times 7.5.
        # Blender's projection starts at the image boundary, not the first sample.
        x, y, width, height = record["valid_rect_depth"]
        for axis, offset, size in ((0, x, width), (1, y, height)):
            scale = round(size * 7.5) / size
            k[axis, axis] *= scale / 7.5
            k[axis, 2] = (k[axis, 2] / 7.5 - offset + 0.5) * scale + round(offset * 7.5)
        aspect = k[0, 0] / k[1, 1]
    scene.render.pixel_aspect_x = max(1.0, 1.0 / aspect)
    scene.render.pixel_aspect_y = max(1.0, aspect)
    camera.data.lens = k[0, 0] * 36 / 1920
    camera.data.shift_x = (960 - k[0, 2]) / 1920
    camera.data.shift_y = (k[1, 2] - 720) * aspect / 1920


def scan_camera(frame):
    return json.loads(Path(f"raw/frame_{frame:05}.json").read_text())


def render(output, views, train, lighting_frames=None, load_camera=scan_camera):
    scene = bpy.context.scene
    # Measured cameras use the landscape ARKit axes, rotate images clockwise for presentation.
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 8
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 2
    try:
        pref = bpy.context.preferences.addons["cycles"].preferences
        pref.compute_device_type = "CUDA"
        pref.get_devices()
        for d in pref.devices:
            d.use = d.type == "CUDA"
        if any(d.use for d in pref.devices):
            scene.cycles.device = "GPU"
    except Exception as e:
        print("CPU fallback", str(e))
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.82
    scene.world = bpy.data.worlds.new("Diffuse environment")
    scene.world.color = (0.44, 0.46, 0.51)

    def light(loc, target, size, power, color):
        bpy.ops.object.light_add(type="AREA", location=loc)
        ob = bpy.context.object
        ob.data.shape = "DISK"
        ob.data.energy = power
        ob.data.size = size
        ob.data.color = color
        ob.rotation_euler = (Vector(target) - ob.location).to_track_quat("-Z", "Y").to_euler()

    # Derive the same area lights from training cameras for every arm of a room.
    if lighting_frames is None:
        lighting_frames = [train[i] for i in np.linspace(0, len(train) - 1, 3, dtype=int)]
    if len(lighting_frames) != 3 or not set(lighting_frames).issubset(train):
        raise ValueError("Expected three retained training cameras to fix the illumination")
    for frame in lighting_frames:
        data = load_camera(frame)
        pose = np.array(data["cameraPoseARFrame"]).reshape(4, 4)
        x, y, z = pose[:3, 3]
        origin = Vector((x, -z, y))
        light(origin, origin + Vector((0, 0, -1)), 1.9, 62, (1.0, 1.0, 1.0))
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    scene.camera = camera
    camera.data.clip_start = 0.02
    camera.data.clip_end = 35
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.sensor_width = 36.0
    for f in views:
        record = load_camera(f)
        t = np.array(record["cameraPoseARFrame"]).reshape(4, 4)
        t[3] = [0, 0, 0, 1]
        camera.matrix_world = Matrix(
            [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
        ) @ Matrix(t)
        configure_camera(scene, camera, record)
        scene.render.resolution_x = 1152
        scene.render.resolution_y = 864
        scene.render.filepath = str((output / f"frame-{f}.png").resolve())
        bpy.ops.render.render(write_still=True)
        print("FRAME", f, flush=True)


def preview(asset, directory, frames):
    """Use the editor's authorized camera table only. No access to evaluation inputs."""
    table = json.loads(Path("cameras.json").read_text())
    train = list(map(int, table))
    if not frames or not set(frames).issubset(train):
        raise ValueError("Select frames from cameras.json")

    def load_camera(i):
        row = table[str(i)]
        pose = np.asarray(row["c2w"]) @ np.diag([1, -1, -1, 1])
        return {**row, "cameraPoseARFrame": pose, "intrinsics": row["K"]}

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(asset.resolve()), merge_vertices=False)
    for obj in bpy.context.scene.objects:
        if obj.type in ("CAMERA", "LIGHT"):
            obj.hide_render = True
    directory.mkdir(exist_ok=True)
    render(directory, frames, train, load_camera=load_camera)


if __name__ == "__main__":
    import sys

    file, destination, *numbers = sys.argv[sys.argv.index("--") + 1 :]
    preview(Path(file), Path(destination), list(map(int, numbers)))
