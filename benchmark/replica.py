"""Validate the five preselected NICE-SLAM render tracks without sending any images to a model."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from arkit import reprojection, summarize
from prepare_arkit import atomic_json, digest, landscape, save_frame

SCENES = ("room0", "room1", "room2", "office3", "office4")
K = [600, 600, 599.5, 339.5]
SCALE = 6553.5


def split(poses):
    # Similar to the real mobile captures, reserve a contiguous central trajectory
    # and drop adjacent training views even if they occur at a different time.
    held = np.linspace(850, 1149, 20, dtype=int)
    train = np.r_[0:790, 1210:2000]
    for i in held:
        distance = np.linalg.norm(poses[train, :3, 3] - poses[i, :3, 3], axis=1)
        dot = poses[train, :3, 2] @ poses[i, :3, 2]
        train = train[(distance > 0.1) | (dot < np.cos(np.deg2rad(5)))]
    if len(train) < 180:
        raise ValueError("Insufficient observations after excluding near duplicates")
    return train[np.linspace(0, len(train) - 1, 180, dtype=int)], held


def z_up(poses):
    """Only modeling cameras determine the signed up axis. Preserve scale and handedness."""
    up = np.median(-poses[:, :3, 1], axis=0)
    axis = int(np.argmax(abs(up)))
    if abs(up[axis]) < 0.9:
        raise ValueError("No consistent upright axis in training cameras")
    vertical = np.eye(3)[axis] * np.sign(up[axis])
    horizontal = np.eye(3)[int(axis == 0)]
    change = np.eye(4)
    change[:3, :3] = [horizontal, np.cross(vertical, horizontal), vertical]
    return change


def convert(archive, paths, poses, result, target):
    train = result["train"]
    change = z_up(poses[train])
    target.mkdir(parents=True, exist_ok=False)
    frames = {}

    def read_image(name):
        return Image.open(BytesIO(archive.read(paths[name])))

    for i in sorted(train + result["held"]):
        with read_image(f"frame{i:06}.jpg") as image:
            color = np.asarray(image.convert("RGB"))
        with read_image(f"depth{i:06}.png") as image:
            units = np.asarray(image, dtype=float)
        if units.shape != (680, 1200) or color.shape[:2] != units.shape:
            raise ValueError(f"Unexpected grid at frame {i}")
        depth = np.rint(units * (1000 / SCALE)).astype(np.uint16)
        bundle = landscape(color, depth, K, change @ poses[i], 1)
        frames[str(i)] = save_frame(target, i, i, *bundle)
    manifest = dict(
        dataset="Replica (NICE-SLAM renderings)",
        scene=result["scene"],
        source_frames=len(poses),
        model_frames=train,
        review_frames=result["held"],
        z_up_from_source=change.tolist(),
        time_unit="render frame index",
        validity="nonzero rendered depth, no measured confidence",
        frame_files=frames,
    )
    path = target / "input-split.json"
    atomic_json(path, manifest)
    return digest(path)


def audit(archive, name, destination=None):
    roots = [
        p
        for p in archive.namelist()
        if p.endswith(name + "/traj.txt") and Path(p).parent.name == name
    ]
    if len(roots) != 1:
        raise ValueError(f"Missing or duplicate trajectory in {name}")
    base = str(Path(roots[0]).parent) + "/results/"
    paths = {Path(p).name: p for p in archive.namelist() if p.startswith(base)}
    poses = np.loadtxt(BytesIO(archive.read(roots[0]))).reshape(-1, 4, 4)
    if poses.shape != (2000, 4, 4) or not np.isfinite(poses).all():
        raise ValueError("Incomplete trajectory")
    rotation = poses[:, :3, :3]
    if not (
        np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=0.001)
        and np.allclose(np.linalg.det(rotation), 1, atol=0.001)
        and np.allclose(poses[:, 3], [0, 0, 0, 1])
    ):
        raise ValueError("Invalid rigid pose")
    rgb, depths = [], []
    for i in range(len(poses)):
        rgb.append(paths[f"frame{i:06}.jpg"])
        depths.append(paths[f"depth{i:06}.png"])
    train, held = split(poses)
    tests = []
    control = []

    def decode(i):
        with Image.open(BytesIO(archive.read(rgb[i]))) as photo:
            if photo.size != (1200, 680):
                raise ValueError("Incorrect RGB size")
            photo.verify()
        with Image.open(BytesIO(archive.read(depths[i]))) as image:
            if image.size != (1200, 680):
                raise ValueError("Incorrect depth size")
            return np.asarray(image, dtype=float) / SCALE

    for i in np.linspace(0, 1979, 24, dtype=int):
        j = i + 20
        a, b = decode(i), decode(j)
        tests.append(reprojection(a, b, K, K, poses[i], poses[j]))
        control.append(reprojection(a, b, K, K, poses[i], poses[i]))
    result = dict(
        scene=name,
        rgb=len(rgb),
        depth=len(depths),
        train=train.tolist(),
        held=held.tolist(),
        camera_test=summarize(tests),
        no_motion_control=summarize(control),
    )
    if destination is not None:
        result["split_sha256"] = convert(
            archive, paths, poses, result, destination / name
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--convert", type=Path)
    args = parser.parse_args()
    stamp = json.loads(args.archive.with_suffix(".zip.verified").read_text())
    if (
        args.archive.stat().st_size != stamp["bytes"]
        or digest(args.archive) != stamp["sha256"]
    ):
        raise ValueError("Archive changed")
    with ZipFile(args.archive) as z:
        report = dict(archive=stamp, intrinsics=K, units_per_m=SCALE, scenes=[])
        for name in SCENES:
            result = audit(z, name, args.convert)
            report["scenes"].append(result)
            print(name, result["camera_test"], result["no_motion_control"], flush=True)
    args.output.write_text(json.dumps(report, indent=2))
