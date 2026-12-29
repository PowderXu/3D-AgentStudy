"""Score a sealed Pi3X cloud with no test-view pose fitting or hole filling."""
import argparse
from pathlib import Path
from statistics import mean
import time

import numpy as np

from checkpoint import atomic_json, digest
from cohort import registered_rooms
from finish import read
import tsdf
from tsdf_summary import verify_views


def splat(points, projection, z):
    """The benchmark raster indexes pixel centers at integers. Keep the nearest sample."""
    values = points @ projection[:, :3].T + projection[:, 3]
    front = values[(values[:, 2] > 0) & (values[:, 2] < 15)]
    xy = np.floor(front[:, :2] / front[:, 2:] + 0.5)
    ok = ((xy >= 0) & (xy < [256, 192])).all(axis=1)
    x, y = xy[ok].astype(int).T
    np.minimum.at(z, (y, x), front[ok, 2])


def measure(study, capture, receipt):
    from plyfile import PlyData
    import games_run

    start = time.monotonic()
    args = games_run.inputs(study, capture, receipt)
    games_run.reader(study, "games_readback.py", args)
    scene, _, output, _ = args
    name = read(scene.with_suffix(".json"))["room"]
    row = registered_rooms()["rooms"][name]
    scan = study / "inputs/converted" / row["location"]
    split = scan / "input-split.json"
    if digest(split) != row["manifest"]:
        raise ValueError("Changed camera registration")
    meta = read(split)
    frames = meta["review_frames"]
    if len(set(frames)) != 20 or set(frames).intersection(meta["model_frames"]):
        raise ValueError("Unexpected evaluation set")
    package = output / capture / "pi3"
    with np.load(package / "cameras.npz", allow_pickle=False) as data:
        world = data["prediction_to_dataset"]
    projections, targets = [], []
    for frame in frames:
        k, extrinsic, mm = tsdf.observation(scan, frame, meta["frame_files"][str(frame)])
        projections.append(k @ (extrinsic @ world)[:3])
        targets.append(mm)
    cloud = package / "result.ply"
    vertices = PlyData.read(str(cloud), mmap="r")["vertex"].data
    depth = np.full((len(frames), 192, 256), np.inf, np.float32)
    for i in range(0, len(vertices), 200000):
        points = np.column_stack([vertices[key][i:i+200000] for key in "xyz"])
        for p, z in zip(projections, depth):
            splat(points, p, z)
    views = {}
    for frame, z, mm in zip(frames, depth, targets):
        valid = mm > 0
        hit = valid & (z < 15)
        err = np.abs(np.floor(z[hit] * 1000) - mm[hit])
        views[str(frame)] = dict(valid=int(valid.sum()), hits=int(hit.sum()),
                                 within_50mm=float((err <= 50).sum() / valid.sum()) if valid.any() else None,
                                 median_hit_mm=float(np.median(err)) if hit.any() else None)
    result = study / "comparisons/trio-pi3x" / capture
    result.mkdir(parents=True)
    np.savez_compressed(result / "held.npz", frames=frames, depth_m=depth)
    verify_views(scan, meta, result, views)
    usable = [v for v in views.values() if v["valid"]]
    report = dict(room=name, split=digest(split), inference=receipt, points=len(vertices),
                  cloud=digest(cloud), depth=digest(result / "held.npz"), held=views, scorable=len(usable),
                  depth_fraction=mean(v["within_50mm"] for v in usable),
                  coverage=sum(v["hits"] for v in usable) / sum(v["valid"] for v in usable),
                  alignment=read(output / "geometry.json")["alignment"], evaluator=digest(__file__),
                  readback_s=time.monotonic() - start)
    atomic_json(result / "verified.json", report)
    print(name, report["scorable"], report["depth_fraction"], report["coverage"],
          digest(result / "verified.json"), flush=True)


if __name__ == "__main__":
    from pi3x_run import STUDY, INFERENCE_CAPTURES

    parser = argparse.ArgumentParser()
    parser.add_argument("capture", choices=INFERENCE_CAPTURES)
    parser.add_argument("receipt")
    args = parser.parse_args()
    measure(STUDY, args.capture, args.receipt)
