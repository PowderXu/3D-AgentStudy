"""Vertical bounds diagnostics for every declared support, including groups excluded from fitting."""

import math
import numpy as np


def local_gap(subject, base):
    """Closest upward surface at a sampled foot. This does not establish stability."""
    bottom = subject.v[subject.v[:, 2] <= subject.v[:, 2].min() + 0.002]
    bottom = np.unique(bottom, axis=0)
    if len(bottom) > 64:
        bottom = bottom[np.linspace(0, len(bottom) - 1, 64, dtype=int)]
    faces = base.f[(base.normals[:, 2] >= 0.85) & (base.area > 1e-12)]
    if not len(faces):
        return None
    a, b, c = base.v[faces].transpose(1, 0, 2)
    u, v = b - a, c - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    distances = []
    for foot in bottom:
        x, y, _ = (foot - a).T
        p = (x * v[:, 1] - y * v[:, 0]) / det
        q = (y * u[:, 0] - x * u[:, 1]) / det
        inside = (p >= -1e-7) & (q >= -1e-7) & (p + q <= 1 + 1e-7)
        heights = a[:, 2] + p * u[:, 2] + q * v[:, 2]
        distances.extend(foot[2] - heights[inside])
    if not distances:
        return None
    return round(1000 * float(min(distances, key=abs)), 3)


def contacts(groups, meshes):
    boxes = {k: (v.v.min(0), v.v.max(0)) for k, v in meshes.items()}
    rows = []
    for index, group in enumerate(groups):
        if not isinstance(group, dict) or group.get("support") is None:
            continue
        root, base = group.get("root"), group["support"]
        record = dict(
            row=index,
            root=root,
            support=base,
            root_mm=None,
            family_mm=None,
            nearest_surface_mm=None,
        )
        rows.append(record)
        if not all(isinstance(n, str) and n in boxes for n in (root, base)):
            continue
        top = boxes[base][1][2]

        def gap(name):
            dz = float(boxes[name][0][2] - top)
            if not math.isfinite(dz):
                raise ValueError("Nonfinite contact bounds")
            return round(1000 * dz, 3)

        record["root_mm"] = gap(root)
        record["nearest_surface_mm"] = local_gap(meshes[root], meshes[base])
        members = group.get("members")
        if isinstance(members, list) and all(
            isinstance(n, str) and n in boxes and n != base for n in members
        ):
            record["family_mm"] = min(map(gap, [root, *members]))
    return rows
