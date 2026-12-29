"""Measure all authorized cameras against the frozen GLB, in raw scan coordinates."""

import json
from pathlib import Path

from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np


def projected_scene(objects):
    vertices, faces, owners = [], [], []
    for key, obj in objects.items():
        data = obj.data
        start = len(vertices)
        vertices.extend(obj.matrix_world @ v.co for v in data.vertices)
        data.calc_loop_triangles()
        triangles = np.empty((len(data.loop_triangles), 3), dtype=np.int32)
        data.loop_triangles.foreach_get("vertices", triangles.ravel())
        faces.extend((triangles + start).tolist())
        instance = 1000 + int(key[1:]) if key.startswith("S") else int(key)
        owners.extend([instance] * len(triangles))
    return BVHTree.FromPolygons(vertices, faces, all_triangles=True), owners


def project(tree, owners, frame):
    record = json.loads(Path(f"raw/frame_{frame:05}.json").read_text())
    k = np.array(record["intrinsics"]).reshape(3, 3)
    pose = np.array(record["cameraPoseARFrame"]).reshape(4, 4)
    v, u = np.indices((192, 256))
    rays = np.stack(
        ((u * 7.5 - k[0, 2]) / k[0, 0], (k[1, 2] - v * 7.5) / k[1, 1], -np.ones_like(v)), axis=-1
    )
    # glTF's +Y is Blender's +Z. Use axial sensor depth, not distance along a ray.
    convert = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    eye = Vector(convert @ pose[:3, 3])
    rays = rays.reshape(-1, 3) @ (convert @ pose[:3, :3]).T
    lengths = np.linalg.norm(rays, axis=1)
    hits = np.zeros(len(rays), dtype=np.uint16)
    depths = np.full(len(rays), 65535, dtype=np.uint16)
    for i, direction in enumerate((rays / lengths[:, None]).tolist()):
        _, _, face, length = tree.ray_cast(eye, Vector(direction), 15)
        if face is not None:
            hits[i] = owners[face]
            depths[i] = length * 1000 / lengths[i]
    return [np.rot90(x.reshape(192, 256), -1) for x in (hits, depths)]
