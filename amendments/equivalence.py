"""Versioned post-registration replay checks on read-only exports."""

import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from checkpoint import digest, valid_index
from finish import read
from fit.scene_io import Scene
from recovery import ROOT, VERIFY, compare_images, compare_rays, compare_views, source, uv_difference

ARCHIVE = "f5d5e0f3529fe688f511cd62ff6e724dd01a391fb7263aedcc0e8317d2844500"
LOCAL = 1e-6
WORLD = 1e-5
V1_UV = 1e-7
HONKA_ARCHIVE = "8f20ddd37e968e4979ccb6337e2ed28ee81c60358e6bca1fe1ef71690cef1fad"
HONKA_CAMERAS = "fe1e816503f12b8b20bb6142239d810ea347695445a9531d033084334eb39ee0"
HONKA_GROUPS = "615aee58f796e2003430731daf99b545b02559024c8f07fe501af3acd9908076"


def bounded(left, right, limit, quantity):
    x, y = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if x.shape != y.shape or not x.size:
        raise ValueError(f"Incompatible {quantity}")
    delta = float(np.abs(x - y).max())
    if not np.isfinite(delta) or delta > limit:
        raise ValueError(f"{quantity} difference {delta} exceeds {limit}")
    return delta


def primitive_uses(doc):
    """Keep all uses so mixed-purpose accessors cannot be classified as UV-only."""
    uses = defaultdict(list)
    for mesh in doc["meshes"]:
        for p in mesh["primitives"]:
            if "targets" in p or "extensions" in p:
                raise ValueError("Unsupported primitive")
            for key, index in p["attributes"].items():
                uses[index].append((key, p.get("material")))
            if "indices" in p:
                uses[p["indices"]].append(("indices", None))
    return uses


def storage(scene):
    """Only the tightly packed, embedded layout of the static Blender exporter."""
    doc = scene.doc
    json.dumps(doc, allow_nan=False)
    if (
        doc["asset"]["version"] != "2.0"
        or len(doc["scenes"]) != 1
        or set(doc.get("extensionsUsed", [])) - {"KHR_materials_emissive_strength"}
        or any(doc.get(k) for k in ("skins", "animations", "extensionsRequired"))
        or any("extensions" in n for n in doc["nodes"])
    ):
        raise ValueError("Unsupported glTF feature")
    length = len(scene.bin)
    if len(doc["buffers"]) != 1 or struct.unpack("<I4s", scene.tail[:8]) != (length, b"BIN\0"):
        raise ValueError("Expected one embedded binary chunk")
    size = doc["buffers"][0]["byteLength"]
    if not 0 <= length - size <= 3:
        raise ValueError("Invalid buffer size")
    owners = set()
    for item in doc["buffers"] + doc.get("images", []) + doc["accessors"]:
        if "uri" in item or "sparse" in item:
            raise ValueError("External or sparse resource")
        if "bufferView" in item:
            key = item["bufferView"]
            if key in owners or not 0 <= key < len(doc["bufferViews"]):
                raise ValueError("Aliased or missing buffer view")
            owners.add(key)
    end = 0
    for view in sorted(doc["bufferViews"], key=lambda v: v.get("byteOffset", 0)):
        lo = view.get("byteOffset", 0)
        if view["buffer"] or lo < end or "extensions" in view:
            raise ValueError("Overlapping or unsupported buffer views")
        end = lo + view["byteLength"]
        if not lo < end <= size:
            raise ValueError("Out-of-range buffer view")
    # Check unchanged numbers too. Identical NaN bit patterns would evade a byte diff.
    for acc in doc["accessors"]:
        if acc["componentType"] != 5126:
            continue
        view = doc["bufferViews"][acc["bufferView"]]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        if (acc.get("byteOffset", 0) or view.get("byteStride", 4 * width) != 4 * width
                or view["byteLength"] != acc["count"] * width * 4):
            raise ValueError("Unexpected numerical accessor storage")
        values = np.frombuffer(scene.bin, "<f4", acc["count"] * width, view.get("byteOffset", 0))
        if not np.isfinite(values).all():
            raise ValueError("Non-finite floating-point attribute")


def compare_headers(left, right, uses):
    """Preserve every field except the declared numerical transforms and position bounds."""
    a, b = left.doc, deepcopy(right.doc)
    maximum = 0.0
    for x, y in zip(a["nodes"], b["nodes"], strict=True):
        for key in ("translation", "rotation", "scale", "matrix"):
            if key in x and key in y:
                maximum = max(maximum, bounded(x[key], y[key], LOCAL, key))
                y[key] = x[key]
    for i, refs in uses.items():
        if {name for name, _ in refs} != {"POSITION"}:
            continue
        x, y = a["accessors"][i], b["accessors"][i]
        for key in ("min", "max"):
            if key in x and key in y:
                bounded(x[key], y[key], LOCAL, "position bounds")
                y[key] = x[key]
    if a != b:
        raise ValueError("Different structure, material or non-tolerated metadata")
    return maximum


def compare_payload(left, right, uses, protocol):
    changed = np.frombuffer(left.bin, "u1") != np.frombuffer(right.bin, "u1")
    count = int(changed.sum())
    changes = []
    doc = left.doc
    for i, acc in enumerate(doc["accessors"]):
        view = doc["bufferViews"][acc["bufferView"]]
        start = view.get("byteOffset", 0)
        region = slice(start, start + view["byteLength"])
        if not changed[region].any():
            continue
        refs = uses.get(i, [])
        if refs and all(name == "POSITION" for name, _ in refs):
            width, limit = 3, LOCAL
        elif refs and all(name.startswith("TEXCOORD_") for name, _ in refs):
            textured = any(mat is not None and "texture" in json.dumps(doc["materials"][mat]).lower()
                           for _, mat in refs)
            if protocol == "v1" and (len(refs) != 1 or textured):
                raise ValueError("Changed texture coordinates on a textured material")
            width, limit = 2, V1_UV if protocol == "v1" else np.inf
        else:
            raise ValueError("Changed indices or non-tolerated attribute")
        if acc["componentType"] != 5126 or acc["type"] != f"VEC{width}":
            raise ValueError("Unexpected numerical accessor storage")
        x, y = [np.frombuffer(s.bin[region], "<f4") for s in (left, right)]
        delta = bounded(x, y, limit, refs[0][0])
        changes.append(dict(index=i, attribute=refs[0][0], max_abs=delta))
        if width == 2 and protocol == "v2":
            changes[-1]["textured"] = textured
        changed[region] = False
    if changed.any():
        raise ValueError("Changed image or unclassified binary bytes")
    return dict(changed_binary_bytes=count, changes=changes)


def compare_exports(original, rebuilt, *, protocol="v2"):
    """Static evidence only. V2 requires functional checks before any continuation."""
    if protocol not in ("v1", "v2"):
        raise ValueError("Unknown replay protocol")
    left, right = Scene(original), Scene(rebuilt)
    for scene in (left, right):
        storage(scene)
    uses = primitive_uses(left.doc)
    local = compare_headers(left, right, uses)
    result = compare_payload(left, right, uses, protocol)
    if not left.meshes or left.meshes.keys() != right.meshes.keys():
        raise ValueError("Different or empty mesh inventory")
    maximum = 0.0
    for name, mesh in left.meshes.items():
        other = right.meshes[name]
        distances = np.linalg.norm(mesh.v - other.v, axis=1)
        if not np.isfinite(distances).all() or distances.max() > WORLD:
            raise ValueError(f"World vertex displacement exceeds tolerance on {name}")
        maximum = max(maximum, float(distances.max()))
    if protocol == "v2":
        result.update(triangles=sum(len(m.f) for m in left.meshes.values()),
                      images=len(left.doc.get("images", [])))
    return dict(
        **result,
        max_world_m=maximum,
        max_local_transform=local,
        vertices=sum(len(m.v) for m in left.meshes.values()),
        exports=[dict(sha256=digest(p), bytes=p.stat().st_size) for p in (original, rebuilt)],
    )


def motion(results, sha, groups):
    """Keep movement failures as outcomes. Centroids in this report are rounded to 0.1 mm."""
    report = read(results / "verified.json")
    with np.load(results / "rays.npz") as rays:
        if rays["sha256"].item() != sha or report.pop("sha") != sha:
            raise ValueError("Readback is bound to a different scene")
    if not report["objects"] or [g["root"] for g in report["families"]] != [
        g["root"] for g in groups
    ]:
        raise ValueError("Incomplete movement report")
    for node in report["objects"].values():
        del node["bounds"], node["center"]
    return report


def functional(first, second, frames, *, all_rays=None):
    if first.resolve() == second.resolve():
        raise ValueError("Expected two independent evidence directories")
    if len(frames) != 5 or len(set(frames)) != 5:
        raise ValueError("Five distinct modeling views required")
    training = frames if all_rays is None else all_rays
    if frames != [training[i] for i in np.linspace(0, len(training) - 1, 5, dtype=int)]:
        raise ValueError("RGB cameras must uniformly sample the modeling views")
    reports = []
    views = []
    for scratch in (first, second):
        job = scratch / "jobs/room/work"
        split = read(scratch / "split.json")
        if split != dict(model_frames=training, review_frames=[]):
            raise ValueError("Invalid camera split")
        results = scratch / "run/results/room"
        groups = read(job / "groups.json")
        reports.append((groups, motion(results, digest(job / "scene.glb"), groups)))
        views.append(results)
    if reports[0] != reports[1]:
        raise ValueError("Different materials, groups or independent movement")
    for frame in training:
        path = f"raw/frame_{frame:05}.json"
        if digest(first / path) != digest(second / path):
            raise ValueError("Different camera records")
    info = reports[0][1]
    nodes = list(info["objects"].values())
    result = dict(
        nodes=len(nodes),
        independent=sum(not n["carried"] for n in nodes),
        groups=len(info["families"]),
        moved=sum(g["moved"] for g in info["families"]),
    )
    if all_rays is None:
        result["views"] = compare_views(*views, frames)
    else:
        result["ray_samples"] = compare_rays(*views, training)
        result["views"] = compare_images(*views, frames, count_pixels=True)
    result["identical_depth_and_ids"] = True
    return result


def audit_room1(folder):
    """Only this pinned archive has the two prior independent CPU verifier runs."""
    index = folder / "checksums.sha256"
    if digest(index) != ARCHIVE:
        raise ValueError("Unexpected cached evidence manifest")
    for line in index.read_text().splitlines():
        sha, name = line.split("  ", 1)
        if name.startswith(("room1/", "diagnostic1/")) and digest(folder / name) != sha:
            raise ValueError(f"Changed archived evidence: {name}")
    manifest = source(folder / "room1")
    train = manifest["model_frames"]
    frames = [train[i] for i in np.linspace(0, len(train) - 1, 5, dtype=int)]
    strict = uv_difference(folder / "room1")
    prior = read(ROOT / "amendments/recovery-evidence.json")["cases"]["replica-room1-release"]
    if (
        prior["dispatch"] != manifest["dispatch"]
        or prior["split"] != manifest["split"]
        or prior["export"] != digest(folder / "room1/source.json")
    ):
        raise ValueError("Different diagnostic dispatch or split")
    a, b = [folder / "diagnostic1" / name for name in ("room", "rebuild")]
    for scratch in (a, b):
        if digest(scratch / "jobs/room/work/groups.json") != strict["groups"]:
            raise ValueError("Different motion groups in verifier fixture")
        for frame in frames:
            camera = f"raw/frame_{frame:05}.json"
            if digest(scratch / camera) != manifest["files"][camera]:
                raise ValueError("Unrecognized modeling camera")
    static = compare_exports(a / "jobs/room/work/scene.glb", b / "jobs/room/work/scene.glb",
                             protocol="v1")
    if [x["sha256"] for x in static["exports"]] != [strict["source"], strict["rebuild"]]:
        raise ValueError("Verifier fixtures differ from original exports")
    behavior = functional(a, b, frames)
    if (
        digest(VERIFY) != prior["evidence"]["verifier"]
        or behavior["views"] != prior["evidence"]["views"]
    ):
        raise ValueError("Changed verifier or modeling-frame evidence")
    return dict(
        protocol="v1",
        dispatch=prior["dispatch"],
        split=prior["split"],
        archive=ARCHIVE,
        verifier=digest(VERIFY),
        groups_sha256=strict["groups"],
        static=static,
        functional=behavior,
    )


def audit_honka(folder):
    """Bind the two CPU readbacks to the original exports and all modeling cameras."""
    index = folder / "files.sha256.json"
    if digest(index) != HONKA_ARCHIVE or not valid_index(folder, read(index)):
        raise ValueError("Changed Honka archive")
    prior = read(ROOT / "amendments/observed-2146.json")["honka"]
    replay = prior["replay"]
    a, b = folder / "room", folder / "rebuild"
    training = list(range(56))
    cameras = [digest(a / f"raw/frame_{i:05}.json") for i in training]
    if hashlib.sha256(json.dumps(cameras).encode()).hexdigest() != HONKA_CAMERAS:
        raise ValueError("Cameras differ from the AWS training split")
    for scratch in (a, b):
        if digest(scratch / "jobs/room/work/groups.json") != HONKA_GROUPS:
            raise ValueError("Wrong support groups")
    static = compare_exports(a / "jobs/room/work/scene.glb", b / "jobs/room/work/scene.glb")
    changes = static["changes"]
    if ([x["sha256"] for x in static["exports"]] != [replay["source"], replay["rebuild"]]
            or static["changed_binary_bytes"] != replay["changed_bytes"]
            or len(changes) != replay["texcoord0_count"]
            or any(c["attribute"] != "TEXCOORD_0" for c in changes)
            or sum(c["textured"] for c in changes) != replay["texture_references"]
            or max(c["max_abs"] for c in changes) != replay["max_abs"]):
        raise ValueError("Wrong Honka exports or difference record")
    frames = [training[i] for i in np.linspace(0, len(training) - 1, 5, dtype=int)]
    behavior = functional(a, b, frames, all_rays=training)
    return dict(protocol="v2", dispatch=prior["dispatch"], archive=HONKA_ARCHIVE,
                split=read(ROOT / "benchmark/candidate-inputs.json")["rooms"]["mushroom-honka"]["split"],
                verifier=digest(VERIFY), groups_sha256=HONKA_GROUPS, cameras_sha256=HONKA_CAMERAS,
                static=static, functional=behavior)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--honka", action="store_true")
    args = parser.parse_args()
    verify = audit_honka if args.honka else audit_room1
    print(json.dumps(verify(args.archive), indent=2, allow_nan=False))
