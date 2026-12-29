"""Evaluate visible surfaces on held-out rays in the common metric frame, with no pose fitting."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from prepare_arkit import atomic_json, digest, CV_TO_GL


def world_points(camera, depth, mask):
    k = np.asarray(camera["intrinsics"]).reshape(3, 3)
    c2w = np.asarray(camera["cameraPoseARFrame"]).reshape(4, 4) @ CV_TO_GL
    v, u = np.nonzero(mask)
    rays = np.column_stack(
        ((7.5 * u - k[0, 2]) / k[0, 0], (7.5 * v - k[1, 2]) / k[1, 1], np.ones(len(v)))
    )
    return (rays * (depth[mask, None] / 1000)) @ c2w[:3, :3].T + c2w[:3, 3]


def centroids(points):
    if not len(points):
        return points
    _, index = np.unique(
        np.floor(points / 0.02).astype(np.int32), axis=0, return_inverse=True
    )
    index = index.ravel()
    return (
        np.column_stack([np.bincount(index, weights=x) for x in points.T])
        / np.bincount(index)[:, None]
    )


def distances(reference, prediction):
    a, b = centroids(reference), centroids(prediction)
    row = dict(reference_centroids=len(a), predicted_centroids=len(b))
    if not len(a):
        raise ValueError("No observable reference")
    if not len(b):
        return dict(row, precision=None, recall=0, f1=0, chamfer_mm=None)
    to_a = cKDTree(a).query(b)[0]
    to_b = cKDTree(b).query(a)[0]
    p = float(np.mean(to_a <= 0.05))
    r = float(np.mean(to_b <= 0.05))
    return dict(
        row,
        precision=p,
        recall=r,
        f1=2 * p * r / (p + r) if p + r else 0.0,
        chamfer_mm=float(500 * (to_a.mean() + to_b.mean())),
    )


def evaluate(scan, split, results, model, faro=None):
    meta = json.loads(split.read_text())
    reference = json.loads((faro.parent / "index.json").read_text()) if faro else None
    name = "sensor"
    if faro:
        if (
            meta["dataset"] != "MuSHRoom"
            or faro.name + "_iphone.tar.gz" != meta["archive"]
            or meta["source_frames"] != reference["origins"][faro.name]
        ):
            raise ValueError("Different reference room")
        name = "FARO"
    sha = digest(model)
    evidence = json.loads((results / "evidence.json").read_text())
    if evidence["inputs"]["model"] != sha or evidence["inputs"]["split"] != digest(
        split
    ):
        raise ValueError("Projection is from another model or split")
    for file in ("verified.json", "rays.npz"):
        if digest(results / file) != evidence["files"][file]:
            raise ValueError(f"Modified readback file: {file}")
    if json.loads((results / "verified.json").read_text())["sha"] != sha:
        raise ValueError("Unverified mesh")
    with np.load(results / "rays.npz") as measurements:
        if str(measurements["sha256"]) != sha:
            raise ValueError("Rays refer to a different export")
        views = measurements["frames"]
        if sorted(views) != sorted(meta["review_frames"] + meta["model_frames"]):
            raise ValueError("Mismatched projection set")
        predictions = dict(zip(views, measurements["depth"], strict=True))

    summary = {}
    references, estimates = [], []
    for i in meta["review_frames"]:
        files = meta["frame_files"][str(i)]
        for key, checksum in files.items():
            if digest(scan / key) != checksum:
                raise ValueError("Scoring files changed")
        camera = json.loads((scan / f"frame_{i:05}.json").read_text())
        depth = f"depth_{i:05}.png"
        if faro:
            if digest(faro / depth) != reference["files"][faro.name][str(i)]:
                raise ValueError("Laser raster changed")
            gt = np.asarray(Image.open(faro / depth), float)
            valid = (gt > 100) & (gt < 5000)
        else:
            gt = np.asarray(Image.open(scan / depth), float)
            conf = np.asarray(Image.open(scan / f"conf_{i:05}.png"))
            valid = (gt > 100) & (gt < 5000) & (conf >= 2)
        pred = np.rot90(predictions[i])
        if gt.shape != (192, 256) or pred.shape != gt.shape:
            raise ValueError("Expected registered depth")
        hits = valid & (pred > 0) & (pred < 65535)
        good = hits & (np.abs(pred - gt) <= 50)
        summary[str(i)] = dict(
            valid=int(valid.sum()),
            hits=int(hits.sum()),
            within_50mm=float(good[valid].mean()) if valid.any() else None,
        )
        references.append(world_points(camera, gt, valid))
        estimates.append(world_points(camera, pred, hits))
    return dict(
        reference=name,
        model_sha256=sha,
        split_sha256=digest(split),
        rays_sha256=evidence["files"]["rays.npz"],
        evidence_sha256=digest(results / "evidence.json"),
        frames=summary,
        reference_archive=reference["archive"]["sha256"] if reference else None,
        visible_surface=distances(np.vstack(references), np.vstack(estimates)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scan", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("glb", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--faro", type=Path)
    args = parser.parse_args()
    atomic_json(
        args.output, evaluate(args.scan, args.split, args.results, args.glb, args.faro)
    )
