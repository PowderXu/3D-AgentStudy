"""Offline layout diagnostics on the failed LR checkpoints. No scene export."""

import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from checkpoint import digest
from finish import read
from recovery import source

MANIFESTS = {
    "upstream": "fd45b75b0f993e02c463ff9c546df61fe38d6534044eb7251f4023475fcb15de",
    "room2": "431dd4ef012d22e18898cd2064ab725055d7cbb235dcc87d54ea07b567b27143",
    "kokko": "e031e69591fe99460379c703b968b088148ebc7b3da794e5ecf14409880c318d",
}
UP = np.array([0.0, 0.0, 1.0])
Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def verified(folder):
    path = folder / "source.json"
    if digest(path) != MANIFESTS[folder.name]:
        raise ValueError("Different layout export")
    manifest = read(path)
    for name, sha in manifest["files"].items():
        if digest(folder / name) != sha:
            raise ValueError(f"Different file {name}")
    return manifest


def plane(points):
    center = points.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(points.T))
    if values[1] < 1e-10:
        raise ValueError("Degenerate plane")
    normal = vectors[:, 0]
    if normal[2] < 0:
        normal = -normal
    return normal, float(normal @ center)


def angle(a, b):
    return float(np.rad2deg(np.arccos(np.clip(a @ b, -1.0, 1.0))))


def observation(raw, f):
    """Invert the scan projection from runner/rays.py, before display rotation."""
    frame = read(raw / f"frame_{f:05}.json")
    k = np.array(frame["intrinsics"]).reshape(3, 3)
    pose = np.array(frame["cameraPoseARFrame"]).reshape(4, 4)
    with Image.open(raw / f"depth_{f:05}.png") as depth, Image.open(
        raw / f"conf_{f:05}.png"
    ) as conf:
        mm = np.asarray(depth)
        y, x = np.indices(mm.shape)
        left, top, width, height = frame["valid_rect_depth"]
        valid = (mm > 100) & (mm < 5000) & (np.asarray(conf) >= 2)
        valid &= (left <= x) & (x < left + width) & (top <= y) & (y < top + height)
        uv = np.column_stack((x[valid], y[valid])) * 7.5
        xy = (uv - k[:2, 2]) / k.diagonal()[:2]
        local = np.column_stack((xy[:, 0], -xy[:, 1], -np.ones(len(xy)))) * mm[valid, None] / 1000.0
    axes, eye = Z_UP @ pose[:3, :3], Z_UP @ pose[:3, 3]
    return local @ axes.T + eye, axes, eye, k, uv


def project_error(view, rotation, translation):
    points, axes, eye, k, uv = view
    world = points @ rotation.T + translation
    camera = rotation @ axes
    origin = rotation @ eye + translation
    xyz = (world - origin) @ np.linalg.inv(camera).T
    predicted = xyz[:, :2] / xyz[:, 2:] * [-k[0, 0], k[1, 1]] + k[:2, 2]
    return float(np.linalg.norm(predicted - uv, axis=1).max())


def probe_support(obj, rotation, translation, floor_z, native):
    """Rotate all five witnesses, including the vertical component of the footprint."""
    center = np.array(obj["center"])
    xy = np.vstack([center[:2], native.object_footprint(obj)])
    base = np.column_stack([xy, np.full(len(xy), center[2] - obj["size"][2] / 2)])
    bottom = base @ rotation.T + translation
    gaps = bottom[:, 2] - floor_z
    outside = (gaps < -native.SUNK_TOL) | (gaps > native.FLOAT_TOL)
    return dict(
        center_m=float(gaps[0]), corners_m=gaps[1:].tolist(), beyond_tolerance=int(outside.sum())
    )


def level_check(folder, raw, shell, native):
    data = source(raw)
    if data["dispatch"] != read(folder / "source.json")["dispatch"] or digest(
        raw / "layout.json"
    ) != digest(folder / "layout.json"):
        raise ValueError("Different layout and depth checkpoints")
    layout = read(raw / "layout.json")
    vertices = np.asarray(layout["Floor0"]["points"])
    initial, offset = plane(vertices)
    frames = data["model_frames"][::10]
    views = [observation(raw / "raw", f) for f in frames]
    samples = [p[abs(p @ initial - offset) <= 0.10] for p, *_ in views]
    points = np.concatenate(samples)
    if sum(len(p) > 0 for p in samples) < 3 or len(points) < 1000 or angle(initial, UP) <= 1:
        raise ValueError("Insufficient floor evidence")
    normal, height = plane(points)
    residual = float(np.percentile(abs(points @ normal - height), 95))
    result = dict(
        frames=frames,
        points_by_frame=list(map(len, samples)),
        points=len(points),
        layout_height_range_m=float(np.ptp(vertices[:, 2])),
        layout_deg=angle(initial, UP),
        depth_deg=angle(normal, UP),
        disagreement_deg=angle(normal, initial),
        p95_m=residual,
    )
    # The following projections are diagnostic only. They do not override the plane gate.
    depth_confirmed = residual <= 0.03 and result["disagreement_deg"] <= 1
    rotation, _ = Rotation.align_vectors(UP, normal)
    matrix = rotation.as_matrix()
    translation = -height * UP
    floor = vertices @ matrix.T + translation
    floor_z = float(floor[:, 2].min())
    probes = {
        name: probe_support(obj, matrix, translation, floor_z, native)
        for name, obj in shell["objects"].items()
    }
    all_points = np.vstack(
        [
            vertices,
            [obj["center"] for obj in layout.values()],
            *[x[0] for x in views],
            [x[2] for x in views],
        ]
    )
    back = ((all_points @ matrix.T + translation) - translation) @ matrix
    result.update(
        rotation=matrix.tolist(),
        translation=translation.tolist(),
        max_inverse_m=float(np.linalg.norm(back - all_points, axis=1).max()),
        max_reprojection_px=max(project_error(v, matrix, translation) for v in views),
        supports=probes,
        leveled_floor_min_m=floor_z,
        leveled_floor_range_m=float(np.ptp(floor[:, 2])),
    )
    if not depth_confirmed:
        return result, "depth did not confirm the layout plane"
    if result["max_inverse_m"] > 0.0001 or result["max_reprojection_px"] > 0.01:
        return result, "round trip or projection failed"
    failed = [name for name, p in probes.items() if p["beyond_tolerance"]]
    # The native adapter retains yaw only. Dropping pitch and roll here would rotate
    # each object independently and erase the very corner errors we need to measure.
    if failed:
        return result, "rigid support probes out of tolerance: " + ", ".join(failed)
    return result, "unverified 3D orientation in yaw-only native adapter"


def support_parents(shell):
    from layout.graph import build_graph

    graph = build_graph(shell)
    return {key: graph.support_parent(key) for key in shell["objects"]}


def separate(shell, baseline, violation, native):
    """Solve the last footprint constraint along the native separating axis.

    Start with equal motion and vary only its allocation, nearest to equal first.
    The only free parameters are the two horizontal displacements. Stop at the
    first feasible split. No scoring cameras or other method enter the solver.
    """
    from layout.converge import fidelity_errors

    names = (violation["object"], violation["other"])
    objects = shell["objects"]
    depth, direction = native.obb_mtv(*(native._obb(objects[k]) for k in names))
    parents = support_parents(shell)
    required = depth + native.CLASH_TOL
    if required > 2 * native.MAX_NUDGE:
        return dict(depth_m=depth, iterations=0), "exceeds joint displacement limit"
    bound = min(0.5, native.MAX_NUDGE / required - 0.5)
    offsets = sorted(range(-15, 16), key=abs)
    trace = []
    result = dict(depth_m=depth, axis=list(direction), trace=trace, count=len(objects))
    for i in offsets:
        fraction = 0.5 + bound * i / 15
        candidate = copy.deepcopy(shell)
        moves = {}
        for key, ratio in zip(names, (-fraction, 1 - fraction)):
            old = np.asarray(objects[key]["center"][:2])
            xy = np.round(old + ratio * required * np.asarray(direction), 4)
            candidate["objects"][key]["center"][:2] = xy.tolist()
            moves[key] = (xy - old).tolist()
        errors = [asdict(v) for v in native.check(candidate) if v.severity == "error"]
        fidelity = fidelity_errors(candidate, baseline)
        moved_too_far = any(np.linalg.norm(delta) > native.MAX_NUDGE for delta in moves.values())
        supported = parents == support_parents(candidate)
        trace.append(
            dict(
                share=fraction,
                errors=errors,
                fidelity=fidelity,
                over_limit=moved_too_far,
                support_unchanged=supported,
            )
        )
        result["iterations"] = len(trace)
        if not errors and not fidelity and supported and not moved_too_far:
            result.update(displacements_xy_m=moves, support={k: parents[k] for k in names})
            return result, None
    return result, "no feasible displacement along the native separating axis"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path)
    parser.add_argument("case", choices=["room2", "kokko"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--preview", action="store_true", help="Pin the last native boxes for v3")
    args = parser.parse_args()
    start = time.monotonic()
    folder = args.exports / "cases" / args.case
    manifest = verified(folder)
    upstream = folder.parent / "upstream"
    verified(upstream)
    sys.path.insert(0, str(upstream))
    from layout import adjust

    baseline = read(folder / "layout_baseline.json")["shell"]
    report = read(folder / "layout_report.json")
    before = sum(v.severity == "error" for v in adjust.check(baseline))
    shell = copy.deepcopy(baseline)
    shell["objects"] = read(folder / "layout_shell.json")["objects"]
    errors = [asdict(v) for v in adjust.check(shell) if v.severity == "error"]
    if not errors or errors != read(folder / "layout_validation.json")["violations"]:
        raise ValueError("Original violations not reproduced")
    if (before, len(errors)) != (report["before"], report["after"]):
        raise ValueError("Inconsistent native repair counts")
    if args.preview:
        # The same decision for both rooms. Keep the solver's last boxes, including every defect.
        prior = read(Path(__file__).with_name("recovery-evidence.json"))["cases"][manifest["job"]]
        if prior["dispatch"] != manifest["dispatch"] or prior["export"] != MANIFESTS[args.case]:
            raise ValueError("Wrong failed layout")
        files = {k: v for k, v in manifest["files"].items() if k.startswith("layout_")}
        result = dict(
            protocol="v3", job=manifest["job"], dispatch=manifest["dispatch"],
            training_only=True, native_passed=False, files=files, objects=len(shell["objects"]),
            native_before=before, native_after=len(errors), violations=errors,
            previous_stop=prior["stop"], next_stage="crop_objects", changed_boxes=0,
            local_seconds=time.monotonic() - start,
        )
        with args.output.open("x") as out:
            json.dump(result, out, indent=2, allow_nan=False)
            out.write("\n")
        return
    if args.case == "room2" and all(e["kind"] == "floating" for e in errors):
        evidence, stop = level_check(folder, args.exports / args.case, shell, adjust)
    elif args.case == "kokko" and len(errors) == 1 and errors[0]["kind"] == "object_clash":
        evidence, stop = separate(shell, baseline, errors[0], adjust)
    else:
        raise ValueError("Unexpected first obstruction")
    result = dict(
        job=manifest["job"],
        dispatch=manifest["dispatch"],
        training_only=True,
        export=MANIFESTS[args.case],
        upstream=MANIFESTS["upstream"],
        native_report=manifest["files"]["layout_report.json"],
        native_before=before,
        native_after=len(errors),
        native_errors=errors,
        evidence=evidence,
        stop=stop,
        offline_diagnostic_pass=stop is None,
        local_seconds=time.monotonic() - start,
    )
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
