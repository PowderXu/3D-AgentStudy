"""Read-only measurement of frozen whole-room exports, independent of the editor."""

from pathlib import Path
import hashlib
import json
import sys
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rays import projected_scene, project
from room_render import render

job = sys.argv[sys.argv.index("--") + 1]
base = Path("jobs", job)
out = Path("run/results", job)
out.mkdir(exist_ok=True, parents=True)
file = base / "work/scene.glb"
sha = hashlib.sha256(file.read_bytes()).hexdigest()
assert json.loads((base / "receipt.json").read_text())["artifacts"]["scene.glb"] == sha
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(file.resolve()), merge_vertices=False)
bpy.context.view_layer.update()
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes or len(meshes) > 65534:
    raise ValueError("Expected 1 to 65534 mesh IDs")
objects = {str(i): obj for i, obj in enumerate(meshes, 1)}
before = {o: np.array(o.matrix_world) for o in meshes}
info = {}
for k, obj in objects.items():
    positions = np.empty(len(obj.data.vertices) * 3, dtype="f")
    obj.data.vertices.foreach_get("co", positions)
    world = positions.reshape(-1, 3) @ before[obj][:3, :3].T + before[obj][:3, 3]
    assert len(world) and np.isfinite(world).all() and len(obj.data.polygons)
    shift = Vector((0.09, 0.02, 0.04))
    old = obj.matrix_basis.copy()
    moved = obj.matrix_world.copy()
    moved.translation += shift
    obj.matrix_world = moved
    bpy.context.view_layer.update()
    carried = [
        p.name
        for p in meshes
        if p != obj and np.max(abs(np.array(p.matrix_world) - before[p])) > 0.0001
    ]
    err = (obj.matrix_world.translation - moved.translation).length
    obj.matrix_basis = old
    bpy.context.view_layer.update()
    assert err < 0.0001 and np.max(abs(np.array(obj.matrix_world) - before[obj])) < 0.0001
    info[k] = dict(
        name=obj.name,
        center=world.mean(axis=0).round(4).tolist(),
        bounds=[world.min(0).round(4).tolist(), world.max(0).round(4).tolist()],
        materials=len(obj.data.materials),
        faces=len(obj.data.polygons),
        carried=carried,
    )
for o in meshes:
    assert np.max(abs(np.array(o.matrix_world) - before[o])) < 0.0001
images = [im for im in bpy.data.images if im.type == "IMAGE"]
assert all(im.size[0] and im.size[1] for im in images)
# Check the explicit rigid families as well as individual nodes. Unlisted
# neighbors must remain fixed even if they happen to share mesh data.
by_name = {obj.name: obj for obj in meshes}
families = []
for group in json.loads(Path("jobs/room/work/groups.json").read_text()):
    names = [group["root"], *group["members"]]
    missing = sorted(set(names) - by_name.keys())
    record = dict(root=names[0], missing=missing, moved=False)
    if not missing and len(set(names)) == len(names):
        targets = {by_name[name] for name in names}
        old = {obj: obj.matrix_basis.copy() for obj in targets}
        for obj in targets:
            matrix = obj.matrix_world.copy()
            matrix.translation += shift
            obj.matrix_world = matrix
        bpy.context.view_layer.update()
        for obj in meshes:
            expected = before[obj].copy()
            if obj in targets:
                expected[:3, 3] += np.array(shift)
            if np.max(abs(np.array(obj.matrix_world) - expected)) > 0.0001:
                raise ValueError(f"Unexpected group motion {obj.name}")
        for obj in targets:
            obj.matrix_basis = old[obj]
        bpy.context.view_layer.update()
        if any(np.max(abs(np.array(obj.matrix_world) - before[obj])) > 0.0001 for obj in meshes):
            raise ValueError("Could not restore original transforms")
        record["moved"] = True
    families.append(record)
tree, owners = projected_scene(objects)
split = json.loads(Path("split.json").read_text())
train, held = split["model_frames"], split["review_frames"]
frames = sorted(train + held)
ids, depth = zip(*(project(tree, owners, f) for f in frames))
np.savez_compressed(out / "rays.npz", sha256=sha, frames=frames, ids=ids, depth=depth)
report = dict(
    sha=sha, objects=info, families=families, images=len(images), materials=len(bpy.data.materials)
)
(out / "verified.json").write_text(json.dumps(report, indent=2))
for o in bpy.context.scene.objects:
    if o.type in ("CAMERA", "LIGHT"):
        o.hide_render = True
# Sample views across the training trajectory for qualitative coverage only.
views = held + [train[i] for i in np.linspace(0, len(train) - 1, 5, dtype=int)]
render(out, list(dict.fromkeys(views)), train, split.get("lighting_frames"))
assert hashlib.sha256(file.read_bytes()).hexdigest() == sha
