"""Read-only supplemental geometry, same camera renderer, and non-gating movement tests."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import bpy
from mathutils import Vector
import numpy as np

runner, role, *patch_views = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, runner)
from rays import project, projected_scene
from room_render import render

model = Path("jobs") / role / "work/scene.glb"
out = Path("run/results") / role
sha = hashlib.sha256(model.read_bytes()).hexdigest()
if sha != json.loads(Path("frozen.json").read_text())["sha256"]:
    raise ValueError("The selected export changed")
split = json.loads(Path("split.json").read_text())
groups = json.loads(Path("jobs/room/work/groups.json").read_text())


def load():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(model.resolve()), merge_vertices=False)
    bpy.context.view_layer.update()
    return {obj.name: obj for obj in bpy.context.scene.objects if obj.type == "MESH"}


def move(objects, targets):
    """Measure deviations of both intended targets and neighbors, including reset."""
    if not targets or len(set(targets)) != len(targets) or not set(targets) <= objects.keys():
        return dict(moved=False, missing=sorted(set(targets) - objects.keys()), reset=None)
    initial = {name: np.array(obj.matrix_world) for name, obj in objects.items()}
    saved = {k: objects[k].matrix_basis.copy() for k in targets}
    expected = {k: v.copy() for k, v in initial.items()}
    shift = Vector((0.09, 0.02, 0.04))
    try:
        for key in targets:
            obj = objects[key]
            mat = obj.matrix_world.copy()
            mat.translation += shift
            obj.matrix_world = mat
            expected[key][:3, 3] += np.array(shift)
        bpy.context.view_layer.update()
        errors = {k: float(abs(np.array(o.matrix_world) - expected[k]).max())
                  for k, o in objects.items()}
    finally:
        for key in targets:
            objects[key].matrix_basis = saved[key]
        bpy.context.view_layer.update()
    residual = max(float(abs(np.array(o.matrix_world) - initial[k]).max()) for k, o in objects.items())
    return dict(moved=max(errors.values()) <= 1e-4 and residual <= 1e-4, reset=residual <= 1e-4,
                reset_error=residual, shift_error=max(errors[k] for k in targets),
                carried=[k for k, err in errors.items() if k not in targets and err > 1e-4])


def render_views(views):
    """Commit one complete image at a time. Leave the original renderer and lights unchanged."""
    scene = bpy.context.scene
    for obj in scene.objects:
        if obj.type in ("CAMERA", "LIGHT"):
            obj.hide_render = True
    original = set(scene.objects)
    failures = {}
    with TemporaryDirectory(dir=out) as scratch:
        for frame in views:
            path = Path(scratch) / f"frame-{frame}.png"
            if (out / path.name).exists():
                raise FileExistsError("View already measured")
            try:
                render(Path(scratch), [frame], train, split.get("lighting_frames"))
                path.rename(out / path.name)
            except (OSError, RuntimeError) as exc:
                failures[str(frame)] = f"{type(exc).__name__}: {exc}"
            finally:
                # Each renderer invocation adds lights and a camera.
                for obj in set(scene.objects) - original:
                    bpy.data.objects.remove(obj, do_unlink=True)
    (out / "render-errors.json").write_text(json.dumps(failures, indent=2))


train, held = split["model_frames"], split["review_frames"]
if patch_views:
    load()
    requested = list(map(int, patch_views))
    if not set(requested).issubset(held):
        raise ValueError("Wrong supplemental view")
    render_views(requested)
    sys.exit(0)

meshes = load()
if not meshes or len(meshes) > 65534:
    raise ValueError("Expected a scene within the uint16 object-ID range")
names = list(meshes)
info = {}
for i, obj in enumerate(meshes.values(), 1):
    xyz = np.empty(3 * len(obj.data.vertices), dtype="f")
    obj.data.vertices.foreach_get("co", xyz)
    matrix = np.array(obj.matrix_world)
    points = xyz.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Unprojectable mesh")
    info[str(i)] = dict(name=obj.name, center=points.mean(0).round(4).tolist(),
                        bounds=[points.min(0).round(4).tolist(), points.max(0).round(4).tolist()],
                        materials=len(obj.data.materials), faces=len(obj.data.polygons))

# Acquire all image and depth evidence before touching a single transform.
materials = len(bpy.data.materials)
images = [im for im in bpy.data.images if im.type == "IMAGE"]
missing_images = [im.name for im in images if not all(im.size)]
tree, owners = projected_scene({str(i): o for i, o in enumerate(meshes.values(), 1)})
frames = sorted(train + held)
ids, depth = zip(*(project(tree, owners, i) for i in frames))
np.savez_compressed(out / "rays.npz", sha256=sha, frames=frames, ids=ids, depth=depth)
views = held + [train[i] for i in np.linspace(0, len(train) - 1, 5, dtype=int)]
render_views(list(dict.fromkeys(views)))

# Reopen after rendering so lights, renderer setup and failed resets cannot affect later probes.
meshes = load()
families = [dict(root=g["root"]) for g in groups]
tests = [(item, [item["name"]]) for item in info.values()]
tests += [(item, [g["root"], *g["members"]]) for item, g in zip(families, groups, strict=True)]
for item, targets in tests:
    try:
        item.update(move(meshes, targets))
    except (RuntimeError, TypeError, ValueError) as exc:
        item.update(moved=None, reset=None, error=str(exc))
    if item["reset"] is False or item["moved"] is None:
        meshes = load()
        if list(meshes) != names:
            raise ValueError("Unstable mesh identity after reopen")
record = dict(sha=sha, objects=info, families=families, materials=materials,
              images=len(images), missing_images=missing_images)
(out / "verified.json").write_text(json.dumps(record, indent=2, allow_nan=False))
