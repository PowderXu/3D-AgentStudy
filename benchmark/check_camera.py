"""Check projected control points in Blender's own camera against the resized sensor pixels."""

import sys
import json
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runner"))
from room_render import configure_camera


def verify(camera, scene, record):
    configure_camera(scene, camera, record)
    bpy.context.view_layer.update()
    x, y, w, h = record["valid_rect_depth"]
    k = np.array(record["intrinsics"]).reshape(3, 3)
    k[:2] /= 7.5
    residuals = []
    for u, v in ((x, y), (x + w - 1, y + h - 1), (x + w / 3, y + h / 4)):
        p = Vector(((u - k[0, 2]) / k[0, 0], (k[1, 2] - v) / k[1, 1], -1))
        t = world_to_camera_view(scene, camera, p)
        expected = [
            round(x * 7.5) + (u - x + 0.5) * round(w * 7.5) / w,
            round(y * 7.5) + (v - y + 0.5) * round(h * 7.5) / h,
        ]
        actual = np.array([t.x * 1920, (1 - t.y) * 1440])
        residuals.append(float(np.max(np.abs(expected - actual))))
    if max(residuals) > 0.002:
        raise ValueError(f"Camera reprojection changed by {max(residuals)} pixels")
    return max(residuals)


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.object.camera_add()
camera = bpy.context.object
camera.data.sensor_fit = "HORIZONTAL"
camera.data.sensor_width = 36
scene = bpy.context.scene
scene.render.resolution_x = 1152
scene.render.resolution_y = 864
folder = Path(sys.argv[sys.argv.index("--") + 1])
errors = []
for p in sorted(folder.glob("*/*/frame_*.json")):
    errors.append(verify(camera, scene, json.loads(p.read_text())))
print("Verified", len(errors), "cameras, max error at 1920px", max(errors))
