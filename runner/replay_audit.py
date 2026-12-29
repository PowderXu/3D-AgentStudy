"""Measure non-identical exports after selection, without changing their scores."""

from contextlib import chdir
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

from checkpoint import atomic_json, digest
from finish import glb_parts, read, readback, transfer
from fit.scene_io import Scene


def geometry(a, b):
    left, right = Scene(a).meshes, Scene(b).meshes
    if not left or left.keys() != right.keys():
        return None
    maximum = 0.0
    for key, mesh in left.items():
        other = right[key]
        if mesh.v.shape != other.v.shape or not np.array_equal(mesh.f, other.f):
            return None
        delta = np.linalg.norm(mesh.v - other.v, axis=1).max()
        if not np.isfinite(delta):
            raise ValueError("Nonfinite geometry")
        maximum = max(maximum, float(delta))
    return maximum


def movement(report):
    follow = {obj["name"]: sorted(obj["carried"]) for obj in report["objects"].values()}
    return follow, report["families"]


def reopen(path, role):
    # Keep synthetic receipts outside the sealed job tree. Each export has its own groups.
    directory = Path("replay-audit", role)
    job = directory / "jobs/room"
    transfer(path, job / "work/scene.glb")
    transfer(path.with_name("groups.json"), job / "work/groups.json")
    transfer(Path("split.json"), directory / "split.json")
    raw = directory / "raw"
    if not raw.is_symlink():
        raw.symlink_to(Path("raw").resolve(strict=True))
    if raw.resolve() != Path("raw").resolve():
        raise ValueError("Audit input changed")
    atomic_json(job / "receipt.json", dict(artifacts={"scene.glb": digest(path)}))
    with chdir(directory):
        report = readback("room")
    return report, directory / "run/results/room"


def compare(source, replay):
    original, left = reopen(source, "source")
    rebuilt, right = reopen(replay, "rebuilt")
    split = read("split.json")
    train = split["model_frames"]
    frames = split["review_frames"] + [train[i] for i in np.linspace(0, len(train)-1, 5, dtype=int)]
    maximum, mae = 0, 0.0
    for frame in frames:
        name = f"frame-{frame}.png"
        with Image.open(left / name) as a, Image.open(right / name) as b:
            x, y = [np.asarray(im.convert("RGB"), dtype=np.int16) for im in (a, b)]
        if x.shape != y.shape or x.shape != (864, 1152, 3):
            raise ValueError("Different render dimensions")
        diff = np.abs(x - y)
        maximum = max(maximum, int(diff.max()))
        mae = max(mae, float(diff.mean(axis=(0, 1)).max()))
    return dict(
        vertex_max_m=geometry(source, replay), frames=frames, rgb_max=maximum,
        worst_channel_mae=mae, same_movement=movement(original) == movement(rebuilt)
    )


def routing_record(source):
    return source.with_name("routing-final.json" if source.name == "candidate.glb" else "routing-used.json")


def adoption(source):
    """Malformed routing metadata limits attribution, independently of scene readback."""
    try:
        return _adoption(source)
    except (OSError, KeyError, TypeError, AttributeError, ValueError) as error:
        return dict(unverified=str(error))


def _adoption(source):
    """Validate reported asset identities and node names, without inferring mesh provenance."""
    work = source.parent
    declarations = routing_record(source)
    if not declarations.is_file() or declarations.is_symlink():
        return {"unverified": f"Missing {declarations.name}"}
    records = read(declarations)
    graph = read(work / "graph.json")
    document, _ = glb_parts(source)
    names = {node.get("name") for node in document["nodes"] if "mesh" in node}
    result = {}
    for key, node in graph.items():
        if node["route"] == "parametric" and "fallback" not in node:
            continue
        row = records.get(key)
        meshes = row.get("meshes") if isinstance(row, dict) else None
        if not isinstance(meshes, list) or not meshes or not all(isinstance(n, str) and n in names for n in meshes):
            result[key] = "unverified node names"
            continue
        assets = {c["asset"]: c["sha256"] for c in node.get("candidates", {}).values() if "asset" in c}
        if node.get("fold"):
            assets[node["fold"]["asset"]] = node["fold"]["sha256"]
        asset = row.get("asset")
        if asset is None:
            result[key] = "no file declared"
        elif asset in assets and row.get("sha256") == assets[asset] == digest(work / asset):
            result[key] = dict(declared=asset, meshes=row["meshes"], sha256=assets[asset])
        else:
            result[key] = "unverified asset"
    return dict(record=digest(declarations), objects=result)


def audit(original, rebuilt):
    source, replay = Path(original), Path(rebuilt)
    record = dict(source=digest(source), rebuilt=digest(replay))
    path = Path("replay-audit.json")
    if path.exists():
        prior = read(path)
        if any(prior[k] != value for k, value in record.items()):
            raise ValueError("Previous audit belongs to another export")
        return
    record["start"] = time.time()
    record["adoption"] = adoption(source)
    record["exact"] = record["source"] == record["rebuilt"]
    try:
        original_groups = read(source.with_name("groups.json"))
        record["same_groups"] = original_groups == read(replay.with_name("groups.json"))
        if not record["exact"]:
            record.update(compare(source, replay))
            if not record["same_groups"]:
                record["same_movement"] = False
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        record["unverified"] = str(error)
    record["end"] = time.time()
    atomic_json(path, record)
