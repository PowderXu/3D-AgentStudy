"""Read only the registered, complete TSDF outputs and print per-room measurements."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from checkpoint import digest
from cohort import registered_rooms


def read(path):
    return json.loads(path.read_text())


def verify_views(scan, meta, evaluation, views):
    """Recompute the depth statistics from saved projections, without calling the rasterizer."""
    ids = meta["review_frames"]
    with np.load(evaluation / "held.npz", allow_pickle=False) as archive:
        if archive["frames"].tolist() != ids:
            raise ValueError("Held camera order changed")
        depth = archive["depth_m"]
    if depth.shape != (len(ids), 192, 256) or np.isnan(depth).any() or (depth <= 0).any():
        raise ValueError("Invalid saved depth buffer")
    for frame, z in zip(ids, depth):
        for key, expected in meta["frame_files"][str(frame)].items():
            if digest(scan / key) != expected:
                raise ValueError(f"Changed observation {key}")
        with Image.open(scan / f"depth_{frame:05}.png") as image:
            sensor = np.asarray(image, dtype=float)
        with Image.open(scan / f"conf_{frame:05}.png") as mask:
            valid = (sensor > 100) & (sensor < 5000) & (np.asarray(mask) >= 2)
        hits = valid & (z < 15)
        error = np.abs(sensor[hits] - np.floor(1000 * z[hits]))
        recomputed = dict(
            valid=int(valid.sum()),
            hits=len(error),
            within_50mm=float(np.count_nonzero(error <= 50) / valid.sum()) if valid.any() else None,
            median_hit_mm=float(np.median(error)) if len(error) else None,
        )
        if views[str(frame)] != recomputed:
            raise ValueError(f"Depth statistics differ at {scan.name}/{frame}")


def summarize(folder, split, code_sha):
    meta = read(split)
    receipt = read(folder / "fusion.json")
    evaluation = folder / "evaluation"
    score = read(evaluation / "mesh-metrics.json")
    if (receipt["manifest"] != digest(split) or score["split"] != receipt["manifest"]
            or receipt["code"] != code_sha or receipt["frames"] != meta["model_frames"]
            or receipt["mesh"] != digest(folder / "surface.ply") or score["mesh"] != receipt["mesh"]
            or score["depth"] != digest(evaluation / "held.npz")):
        raise ValueError(f"Results do not match the registered inputs and surface in {folder}")
    views = score["held"]
    if set(views) != set(map(str, meta["review_frames"])) or set(receipt["frames"]) & set(meta["review_frames"]):
        raise ValueError("Unexpected evaluation cameras")
    verify_views(split.parent, meta, evaluation, views)
    usable = [v for v in views.values() if v["valid"]]
    if not usable:
        raise ValueError("Missing depth evidence")
    return dict(
        frames=len(receipt["frames"]),
        held=len(views),
        scorable=len(usable),
        depth_fraction=mean(v["within_50mm"] for v in usable),
        pixel_coverage=sum(v["hits"] for v in usable) / sum(v["valid"] for v in usable),
        fusion_seconds=receipt["seconds"],
        triangles=score["triangles"],
        mesh=receipt["mesh"],
        receipt=digest(folder / "fusion.json"),
        measurement=digest(evaluation / "mesh-metrics.json"),
    )


def report(data, results):
    code = "36f1ea88328762f5010c0d48e7a8b13d2ca334a63d9fff9d93f08578b9364c15"
    if digest(results / "tsdf.py") != code:
        raise ValueError("Wrong version of the fusion script")
    rooms = registered_rooms()["rooms"]
    rows = {}
    for key, row in sorted(rooms.items()):
        split = data / "converted" / row["location"] / "input-split.json"
        if digest(split) != row["manifest"]:
            raise ValueError(f"Unexpected split for {key}")
        record = summarize(results / "rooms" / key, split, code)
        rows[key] = dict(source=row["source"], **record)
    return dict(fusion_code=code, rooms=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.data, args.results), allow_nan=False))
