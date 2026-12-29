"""Read-only, training-only checks for the two Replica recovery candidates."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from checkpoint import digest
from finish import check_motion, glb_parts, read

ROOT = Path(__file__).resolve().parents[1]
VERIFY = ROOT / "runner/verify_room.py"
# Hash the exact exports, including dispatch, split, training IDs and per-file hashes.
EXPORTS = {
    "replica-room1-release": "cfa68dc46a31a9a273e4dadd45057af02e0a8e63fe7b18664bf5abe359fea21d",
    "lr-replica-room2": "823007344e22a32652076a227cd76db0aed0ca5c8073f6c685ef74d3cd430a32",
}


def source(directory):
    manifest = directory / "source.json"
    data = read(manifest)
    if digest(manifest) != EXPORTS[data["job"]]:
        raise ValueError("Unrecognized recovery export")
    for name, expected in data["files"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Changed input {name}")
    return data


def uv_difference(directory):
    """Verify the two reported UV accessors and compare every remaining byte."""
    original, replay = [directory / variant for variant in ("room", "rebuild")]
    if digest(original / "groups.json") != digest(replay / "groups.json"):
        raise ValueError("Different motion groups")
    record = read(ROOT / "amendments/interim.json")["failure_evidence"]["replica-room1-release"]
    a, b = original / "scene.glb", replay / "scene.glb"
    if (digest(a), digest(b)) != (record["source_glb"], record["rebuilt_glb"]):
        raise ValueError("Different checkpoint")
    model, left = glb_parts(a)
    other, right = glb_parts(b)
    if model != other or a.read_bytes()[: -len(left)] != b.read_bytes()[: -len(right)]:
        raise ValueError("Changed glTF header or scene")
    if left[4:8] != b"BIN\0" or model["extensionsUsed"] != ["KHR_materials_emissive_strength"]:
        raise ValueError("Unexpected GLB storage")
    diff = np.frombuffer(left, "u1") != np.frombuffer(right, "u1")
    count = int(diff.sum())
    stats = []
    for expected in record["accessors"]:
        index = expected["index"]
        uses = []
        for m, mesh in enumerate(model["meshes"]):
            for primitive in mesh["primitives"]:
                attrs = dict(primitive["attributes"], indices=primitive.get("indices"))
                for key, i in attrs.items():
                    if index == i:
                        uses.append((m, key, primitive["material"]))
        material = model["materials"][expected["material"]]
        if (
            uses != [(48, "TEXCOORD_0", expected["material"])]
            or "texture" in json.dumps(material).lower()
        ):
            raise ValueError("UV is not exclusive to an untextured primitive")
        accessor = model["accessors"][index]
        vid = accessor["bufferView"]
        view = model["bufferViews"][vid]
        if (
            accessor["componentType"] != 5126
            or accessor["type"] != "VEC2"
            or accessor.get("byteOffset", 0)
            or "sparse" in accessor
            or view.get("byteStride", 8) != 8
            or view["byteLength"] != accessor["count"] * 8
            or view["buffer"] != 0
            or sum(v.get("bufferView") == vid for v in model["accessors"] + model["images"]) != 1
        ):
            raise ValueError("Unexpected UV storage")
        lo = view["byteOffset"]
        hi = lo + view["byteLength"]
        for j, v in enumerate(model["bufferViews"]):
            start = v.get("byteOffset", 0)
            if j != vid and start < hi and start + v["byteLength"] > lo:
                raise ValueError("Overlapping buffer views")
        region = slice(8 + lo, 8 + hi)
        x, y = [np.frombuffer(buf[region], "<f4").astype(float) for buf in (left, right)]
        delta = abs(x - y)
        if not np.isfinite(delta).all() or delta.max() > 1e-7:
            raise ValueError("Out-of-tolerance UV difference")
        stats.append(
            dict(index=index, max_abs=float(delta.max()), changed=int(np.count_nonzero(delta)))
        )
        diff[region] = False
    if diff.any() or count != record["changed_bytes"]:
        raise ValueError("Unexpected binary changes")
    return dict(
        changed_bytes=count,
        accessors=stats,
        source=digest(a),
        rebuild=digest(b),
        groups=digest(original / "groups.json"),
    )


def verify_copy(directory, variant, work, frames, timeout):
    """Build a local verifier fixture. No job or receipt is written to the source."""
    scratch = work / variant
    job = scratch / "jobs/room"
    job.mkdir(parents=True)
    shutil.copytree(directory / variant, job / "work")
    sha = digest(job / "work/scene.glb")
    receipt = dict(local_verifier_fixture=True, artifacts={"scene.glb": sha})
    (job / "receipt.json").write_text(json.dumps(receipt))
    (scratch / "split.json").write_text(json.dumps(dict(model_frames=frames, review_frames=[])))
    (scratch / "raw").mkdir()
    for frame in frames:
        shutil.copy(directory / f"raw/frame_{frame:05}.json", scratch / "raw")
    with (scratch / "verify.log").open("x") as log:
        subprocess.run(
            [sys.executable, "-B", str(VERIFY), "--", "room"],
            cwd=scratch,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=timeout,
        )
    results = scratch / "run/results/room"
    info = read(results / "verified.json")
    if info.pop("sha") != sha or not info["objects"] or not info["families"]:
        raise ValueError("Missing or unrelated readback")
    check_motion(info)
    return results, info


def compare_rays(a, b, frames):
    with np.load(a / "rays.npz") as x, np.load(b / "rays.npz") as y:
        if not np.array_equal(x["frames"], frames):
            raise ValueError("Unexpected cameras")
        if x["ids"].shape != (len(frames), 256, 192) or x["depth"].shape != x["ids"].shape:
            raise ValueError("Incomplete ray maps")
        if not x["ids"].any(axis=(1, 2)).all():
            raise ValueError("Camera without hits")
        for key in ("frames", "depth", "ids"):
            if not np.array_equal(x[key], y[key]):
                raise ValueError(f"Different projected {key}")
        return int(x["depth"].size)


def compare_views(a, b, frames):
    compare_rays(a, b, frames)
    return compare_images(a, b, frames)


def compare_images(a, b, frames, *, count_pixels=False):
    views = []
    for frame in frames:
        files = [p / f"frame-{frame}.png" for p in (a, b)]
        with Image.open(files[0]) as left, Image.open(files[1]) as right:
            x, y = [np.asarray(im.convert("RGB"), dtype=np.int16) for im in (left, right)]
        if x.shape != (864, 1152, 3) or x.shape != y.shape:
            raise ValueError("Unexpected render dimensions")
        delta = abs(x - y)
        mae = delta.mean(axis=(0, 1))
        if x.max() == x.min() or y.max() == y.min() or delta.max() > 1 or mae.max() > 0.01:
            raise ValueError("Visible differences")
        views.append(
            dict(
                frame=frame,
                max_abs=int(delta.max()),
                mean_abs=mae.tolist(),
                png_sha256=list(map(digest, files)),
            )
        )
        if count_pixels:
            views[-1]["changed_pixels"] = int(np.count_nonzero(delta.any(axis=2)))
    return views


def replay_check(directory, work, data, deadline):
    result = uv_difference(directory)
    train = data["model_frames"]
    frames = [train[i] for i in np.linspace(0, len(train) - 1, 5, dtype=int)]
    a, left = verify_copy(directory, "room", work, frames, deadline - time.monotonic())
    b, right = verify_copy(directory, "rebuild", work, frames, deadline - time.monotonic())
    if left != right:
        raise ValueError("Readback or motion differs")
    if time.monotonic() >= deadline:
        raise TimeoutError("Diagnostic time limit")
    result.update(
        verifier=digest(VERIFY),
        nodes=len(left["objects"]),
        families=len(left["families"]),
        views=compare_views(a, b, frames),
        identical_depth_and_ids=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    data = source(args.directory)
    args.work.mkdir()
    report = dict(
        job=data["job"],
        export=EXPORTS[data["job"]],
        dispatch=data["dispatch"],
        split=data["split"],
        training_only=True,
        offline_diagnostic_pass=False,
    )
    try:
        if data["job"] != "replica-room1-release":
            raise ValueError("Expected room1 export")
        # Reserve the shared transfer duration in full on each side for the time guard.
        report["evidence"] = replay_check(args.directory, args.work, data, start + 7470)
        report["offline_diagnostic_pass"] = time.monotonic() < start + 7470
    finally:
        report["local_seconds"] = time.monotonic() - start
        (args.work / "diagnostic.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
