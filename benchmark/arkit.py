"""Audit a complete ARKitScenes validation visit without reading instance labels into the model."""

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from fetch import VISITS


def index(archive, suffix):
    result = {}
    for path in archive.namelist():
        if not path.endswith(suffix):
            continue
        key = float(Path(path).stem.rsplit("_", 1)[1])
        if key in result:
            raise ValueError("Duplicate frame timestamp")
        result[key] = path
    return result


def interpolate(trajectory, times):
    """ARKitScenes stores world-to-camera axis-angle + translation. Interpolate camera centers."""
    poses = np.loadtxt(trajectory)
    ts = poses[:, 0]
    if not np.all(np.diff(ts) > 0):
        raise ValueError("Nonmonotonic camera timestamps")
    right = ts.searchsorted(times).clip(1, len(ts) - 1)
    gaps = ts[right] - ts[right - 1]
    # Never extrapolate outside the measured sequence or bridge a long gap.
    valid = (times >= ts[0]) & (times <= ts[-1]) & (gaps <= 0.2)
    t = times[valid]
    rotations = Rotation.from_rotvec(poses[:, 1:4]).inv()
    centers = -rotations.apply(poses[:, 4:7])
    cameras = np.tile(np.eye(4), (len(t), 1, 1))
    cameras[:, :3, :3] = Slerp(ts, rotations)(t).as_matrix()
    cameras[:, :3, 3] = np.stack([np.interp(t, ts, x) for x in centers.T], axis=-1)
    if not np.isfinite(cameras).all():
        raise ValueError("Non-finite camera")
    return t, cameras


def reprojection(a, b, ka, kb, pa, pb):
    """Project valid camera-space axial depth pixels into the neighboring depth map."""
    v, u = np.nonzero((a > 0.1) & (a < 6))
    points = np.stack(((u - ka[2]) / ka[0], (v - ka[3]) / ka[1], np.ones(len(u)))) * a[v, u]
    change = np.linalg.solve(pb, pa)
    x, y, z = change[:3, :3] @ points + change[:3, 3, None]
    u = np.rint(kb[0] * x / np.maximum(z, 0.001) + kb[2]).astype(int)
    v = np.rint(kb[1] * y / np.maximum(z, 0.001) + kb[3]).astype(int)
    inside = (z > 0.1) & (v >= 0) & (v < b.shape[0]) & (u >= 0) & (u < b.shape[1])
    actual = b[v[inside], u[inside]]
    keep = (actual > 0.1) & (actual < 6)
    residual = np.abs(z[inside][keep] - actual[keep])
    return [len(residual), float(np.median(residual) * 1000) if len(residual) else None]


def summarize(rows):
    valid = [v for n, v in rows if n >= 200 and v is not None]
    return dict(
        sampled=len(rows),
        with_overlap=len(valid),
        median_pair_mm=float(np.median(valid)) if valid else None,
    )


def audit(folder, visit):
    with ZipFile(folder / "lowres_wide.zip") as rgb, ZipFile(
        folder / "lowres_depth.zip"
    ) as depth, ZipFile(folder / "lowres_wide_intrinsics.zip") as intrinsics:
        images = index(rgb, ".png")
        depths = index(depth, ".png")
        params = index(intrinsics, ".pincam")
        common = np.array(sorted(images.keys() & depths.keys() & params.keys()))
        t, poses = interpolate(folder / "lowres_wide.traj", common)
        k = np.array([np.fromstring(intrinsics.read(params[i]).decode(), sep=" ") for i in t])
        if not (np.isfinite(k).all() and (k[:, :2] == [256, 192]).all() and (k[:, 2:4] > 0).all()):
            raise ValueError("Invalid camera")

        def read(i):
            with Image.open(io.BytesIO(depth.read(depths[t[i]]))) as frame:
                if frame.size != (256, 192):
                    raise ValueError("Unexpected depth grid")
                return np.array(frame, dtype=float) / 1000

        checks = []
        gap = 5
        for i in np.linspace(0, len(t) - 1 - gap, 24, dtype=int):
            j = i + gap
            with Image.open(io.BytesIO(rgb.read(images[t[i]]))) as image:
                if image.size != (256, 192):
                    raise ValueError("Unexpected image grid")
            checks.append(reprojection(read(i), read(j), k[i, 2:], k[j, 2:], poses[i], poses[j]))
        labels = json.loads((folder / f"{folder.name}_3dod_annotation.json").read_text())
        return dict(
            video=folder.name,
            visit=visit,
            rgb=len(images),
            depth=len(depths),
            intrinsics=len(params),
            matched=len(common),
            valid_pose=len(t),
            annotation_count=len(labels["data"]),
            skipped=labels["skipped"],
            **summarize(checks),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    with (args.source / "metadata.csv").open() as stream:
        raw = {r["video_id"]: r for r in csv.DictReader(stream)}
    rows = []
    for video in VISITS:
        record = raw[video]
        if record["fold"] != "Validation":
            raise ValueError(video)
        rows.append(audit(args.source / video, record["visit_id"]))
    if len(set(item["visit"] for item in rows)) != len(VISITS):
        raise ValueError("Duplicate visit")
    print(json.dumps(rows, indent=2, allow_nan=False))
