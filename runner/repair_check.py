"""Reapply immutable calibration and guard edits against measured training geometry."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "fit"))
from scene_io import Scene, scan


def calibrate():
    model = Scene("scene.glb")
    motions = json.loads(Path("motions.json").read_text())
    if not set(motions).issubset(model.meshes):
        raise ValueError("Missing calibrated mesh")
    model.write(
        "candidate.glb", {key: np.asarray(motions.get(key, np.eye(4))) for key in model.meshes}
    )


def compare(base, proposed, work, train):
    from depth_fit import compile_renderer

    original, changed = Scene(base), Scene(proposed)
    missing = original.meshes.keys() - changed.meshes.keys()
    if missing:
        raise ValueError(f"Missing meshes {sorted(missing)}")
    if any(n.get("children") for n in changed.doc["nodes"]):
        raise ValueError("Nested transforms invalidate the independent motion test")
    ids, projections, depth, confidence = scan(work)
    if sorted(ids) != sorted(train):
        raise ValueError("Repair check requires only training cameras")
    projections = np.ascontiguousarray(projections)
    valid = (confidence >= 2) & (depth > 0.1) & (depth < 5)
    if not np.any(valid):
        raise ValueError("Insufficient depth evidence")
    lib = compile_renderer()

    def agreement(scene):
        z = np.full_like(depth, np.inf, dtype=np.float32)
        for mesh in scene.meshes.values():
            if not np.isfinite(mesh.v).all() or not mesh.area.sum() > 0:
                raise ValueError("Empty or nonfinite mesh")
            lib.layers(
                len(mesh.v),
                mesh.v.ctypes.data,
                len(mesh.f),
                mesh.f.ctypes.data,
                len(ids),
                projections.ctypes.data,
                z.ctypes.data,
            )
        hits = (np.abs(depth - z) <= 0.05) & valid
        return float(hits.sum() / valid.sum())

    before, after = agreement(original), agreement(changed)
    errors = []
    if before - after > 0.01:
        errors.append("Modeling depth fell by more than one percentage point")
    contacts = []
    for group in json.loads((work / "groups.json").read_text()):
        item, support = group["root"], group["support"]
        if not support:
            continue

        def gap(scene):
            return float(
                1000 * (scene.meshes[item].v[:, 2].min() - scene.meshes[support].v[:, 2].max())
            )

        a, b = gap(original), gap(changed)
        contacts.append([item, support, a, b])
        if abs(b) > max(5, abs(a) + 3):
            errors.append(item + " support gap")
    return dict(
        depth_before=before,
        depth_after=after,
        contacts_mm=contacts,
        errors=errors,
        new_nodes=sorted(changed.meshes.keys() - original.meshes.keys()),
    )


if __name__ == "__main__":
    calibrate()
