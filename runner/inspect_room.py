"""Offline measurements and fixed-camera comparisons for an editor's own GLB."""

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "fit"))
from constraints import bounds, overlap
from depth_fit import compile_renderer
from refine import validate_groups
from scene_io import Scene, scan
from paired_image import pair
from contacts import contacts


def measure(asset, work):
    model = Scene(asset)
    meshes = model.meshes
    if not meshes or any(
        not np.all(np.isfinite(m.v)) or m.area.sum() <= 0 for m in meshes.values()
    ):
        raise ValueError("Missing, empty or nonfinite geometry")
    if any(n.get("children") for n in model.doc["nodes"]):
        raise ValueError("Export each movable mesh as a top-level node")
    groups = json.loads((work / "groups.json").read_text())
    accepted, errors = validate_groups(groups, meshes)
    boxes = {n: bounds(m.v) for n, m in meshes.items()}
    ids, projections, depth, confidence = scan(work)
    projections = np.ascontiguousarray(projections, dtype=np.float64)
    if (
        depth.shape != (len(ids), 192, 256)
        or confidence.shape != depth.shape
        or projections.shape != (len(ids), 3, 4)
        or not np.isfinite(projections).all()
    ):
        raise ValueError("Unexpected camera or depth array")
    lib = compile_renderer()
    z = np.full_like(depth, np.inf, dtype=np.float32)
    for m in meshes.values():
        lib.layers(
            len(m.v),
            m.v.ctypes.data,
            len(m.f),
            m.f.ctypes.data,
            len(ids),
            projections.ctypes.data,
            z.ctypes.data,
        )
    valid = (confidence >= 2) & (depth > 0.1) & (depth < 5)
    hits = valid & (np.abs(depth - z) <= 0.05)
    agreement = {
        i: round(float(h.sum() / v.sum()), 4)
        for i, h, v in zip(ids, hits, valid)
        if v.any()
    }
    crossings = []
    for a, b in combinations(meshes, 2):
        if overlap(boxes[a], boxes[b]) < 0.0001:
            continue
        x, y = meshes[a], meshes[b]
        count = lib.collisions(
            x.v.ctypes.data,
            x.f.ctypes.data,
            len(x.f),
            y.v.ctypes.data,
            y.f.ctypes.data,
            len(y.f),
        )
        if count:
            crossings.append([a, b, count])
    inventory = work / "observations.json"
    unmapped = repeated = None
    if inventory.exists():
        candidates = set(map(int, json.loads(inventory.read_text())))
        named = Counter(
            int(k) for n in meshes for k in re.findall(r"(?<![A-Za-z0-9])I(\d+)", n)
        )
        unmapped = sorted(candidates - named.keys())
        repeated = sorted(i for i in named if named[i] > 1)
    return dict(
        sha=hashlib.sha256(asset.read_bytes()).hexdigest(),
        meshes=len(meshes),
        materials=len(model.doc.get("materials", [])),
        groups_valid=len(accepted),
        rejected_groups=errors,
        unmapped_ids=unmapped,
        repeated_ids=repeated,
        training_depth_agreement=agreement,
        contacts_mm=contacts(groups, meshes),
        triangle_crossings=sorted(crossings, key=lambda row: -row[2]),
    )


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("asset", type=Path)
    parser.add_argument("frames", nargs="*", type=int)
    args = parser.parse_args()
    work = Path.cwd()
    if not set(map(str, args.frames)).issubset(
        json.loads(Path("cameras.json").read_text())
    ):
        raise ValueError("Choose frames from cameras.json only")
    data = measure(args.asset, work)
    output = Path("checks")
    output.mkdir(exist_ok=True)
    (output / "measurements.json").write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )
    table = data["training_depth_agreement"]
    gaps = sorted(
        (
            [r["root"], r["support"], r["nearest_surface_mm"]]
            for r in data["contacts_mm"]
            if r["nearest_surface_mm"] is not None
        ),
        key=lambda x: -abs(x[2]),
    )
    print(
        "Meshes, materials, valid groups:",
        data["meshes"],
        data["materials"],
        data["groups_valid"],
    )
    print("Rejected groups:", len(data["rejected_groups"]), data["rejected_groups"][:3])
    if data["unmapped_ids"] is not None:
        print(
            "Inventory IDs absent/repeated in mesh names:",
            data["unmapped_ids"][:20],
            data["repeated_ids"][:20],
        )
    print(
        "Lowest training depth agreement within 5 cm:",
        sorted(table.items(), key=lambda row: row[1])[:5],
    )
    print(
        "Sampled gaps exceeding 5 mm (inspect contact):",
        [row for row in gaps if abs(row[2]) > 5][:5],
    )
    print(
        "Triangle crossing pairs including intended intersections:",
        len(data["triangle_crossings"]),
        data["triangle_crossings"][:4],
    )
    if args.frames:
        with (output / "preview.log").open("w") as log:
            subprocess.run(
                [
                    "/blender/blender",
                    "-b",
                    "--factory-startup",
                    "--offline-mode",
                    "--disable-autoexec",
                    "-t",
                    "3",
                    "--python-exit-code",
                    "1",
                    "-P",
                    ROOT / "room_render.py",
                    "--",
                    args.asset,
                    output,
                    *map(str, args.frames),
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        for i in args.frames:
            dest = output / f"pair-{i}.jpg"
            pair(work / f"frame_{i:05}.jpg", output / f"frame-{i}.png", i, dest)
            print(dest)
    print(
        "Inspection completed",
        json.dumps(
            {
                "glb": data["sha"],
                "frames": args.frames,
                "seconds": time.monotonic() - start,
                "contacts": len(data["contacts_mm"]),
                "unverified": len(data["contacts_mm"]) - len(gaps),
                "over_5mm": sum(abs(row[2]) > 5 for row in gaps),
            }
        ),
    )


if __name__ == "__main__":
    main()
