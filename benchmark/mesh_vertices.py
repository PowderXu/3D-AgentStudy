"""Read GLB mesh nodes at rest in Blender world coordinates for external instance evaluation."""

import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np

asset, evidence, dest = map(Path, sys.argv[sys.argv.index("--") + 1 :])
record = json.loads(evidence.read_text())
sha = hashlib.sha256(asset.read_bytes()).hexdigest()
stamp = evidence.with_name("evidence.json")
inputs = json.loads(stamp.read_text())
if (
    sha != record["sha"]
    or sha != inputs["inputs"]["model"]
    or hashlib.sha256(evidence.read_bytes()).hexdigest()
    != inputs["files"]["verified.json"]
):
    raise ValueError("Wrong GLB for readback")
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(asset.resolve()), merge_vertices=False)
bpy.context.view_layer.update()
nodes = {obj.name: obj for obj in bpy.context.scene.objects if obj.type == "MESH"}
if set(nodes) != {obj["name"] for obj in record["objects"].values()}:
    raise ValueError("Unexpected mesh identities")
points, ends = [], [0]
for key, row in record["objects"].items():
    node = nodes[row["name"]]
    transform = np.array(node.matrix_world)
    p = np.empty((len(node.data.vertices), 3), dtype=np.float32)
    node.data.vertices.foreach_get("co", p.ravel())
    xyz = p @ transform[:3, :3].T + transform[:3, 3]
    if not np.allclose([xyz.min(0), xyz.max(0)], row["bounds"], atol=0.0001, rtol=0):
        raise ValueError(f"Geometry changed for {node.name}")
    points.append(xyz.astype(np.float32))
    ends.append(ends[-1] + len(xyz))
np.savez(
    dest,
    sha=sha,
    split=inputs["inputs"]["split"],
    evidence=hashlib.sha256(stamp.read_bytes()).hexdigest(),
    nodes=list(record["objects"]),
    points=np.concatenate(points),
    ends=ends,
)
