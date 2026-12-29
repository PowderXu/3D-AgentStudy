"""Convert long-track native sensors and independently registered short-track evaluation views."""

import argparse
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image

from arkit import reprojection, summarize
from mushroom import cameras, register
from prepare_arkit import landscape, save_frame, atomic_json, digest

TRAIN = "long_capture"
HELD = "short_capture"


def read_tracks(path):
    tracks = {TRAIN: {}, HELD: {}}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            p = Path(member.name)
            track = p.parent.name
            if track in tracks and p.name in (
                "transformations.json",
                "transformations_colmap.json",
            ):
                tracks[track][p.stem] = cameras(json.load(archive.extractfile(member)))
    return tracks


def uniform(keys, n):
    if len(keys) < n:
        raise ValueError("Insufficient observations")
    return [keys[i] for i in np.linspace(0, len(keys) - 1, n, dtype=int)]


def chronological(keys):
    return sorted(keys, key=lambda k: int(k.split("_")[-1]))


def sensor_turns(selected):
    # Survey and comparison pages rotate the stored frame clockwise for display.
    up = np.median([pose[2, :2] for track, _, (pose, _) in selected if track == TRAIN], axis=0)
    return int(np.argmax([-up[0], -up[1], up[0], up[1]]))


def independent_poses(path, folder, tracks):
    source = json.loads((folder / "input.json").read_text())
    record = json.loads((folder / "poses.json").read_text())
    poses = record["camera_to_world"]
    if (
        source["source"] != digest(path)
        or record["input"] != digest(folder / "input.json")
        or source["intrinsics"] != digest(folder / "cameras.json")
    ):
        raise ValueError("Independent poses do not belong to this capture")
    camera = tracks[TRAIN]["transformations"]
    if path.name.endswith("_kinect.tar.gz"):
        poses = {str(int(k)): value for k, value in poses.items()}
    if not poses.keys() <= camera.keys() or len(poses) != record["registered"]:
        raise ValueError("Unknown or missing pose keys")
    if (
        len(poses) < 0.7 * len(camera)
        or record["depth_supported"] < 56
        or record["p95_relative_scale_error"] > 0.10
    ):
        raise ValueError("Inadequate camera coverage or inconsistent depth scale")
    training = {k: (np.asarray(m), camera[k][1]) for k, m in poses.items()}
    for pose, _ in training.values():
        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(pose[:3, :3]) < 0
        ):
            raise ValueError("Invalid independent camera")
    return training


def split(tracks, independent=None):
    # Choose the training views without consulting the joint or withheld cameras.
    train = tracks[TRAIN]["transformations"] if independent is None else independent
    chosen = uniform(chronological(train), 56)
    joint = tracks[TRAIN]["transformations_colmap"]
    long_fit = register(train, joint, sorted(train.keys() & joint.keys()))
    if long_fit["p95_mm"] < 1e-5:
        raise ValueError("Native and joint poses identical. Provenance needs verification")
    if independent is not None and (
        long_fit["median_mm"] > 50 or long_fit["p95_mm"] > 150 or abs(long_fit["scale"] - 1) > 0.05
    ):
        raise ValueError(f"Independent alignment outside declared limits: {long_fit}")
    native_test = tracks[HELD]["transformations"]
    joint_test = tracks[HELD]["transformations_colmap"]
    common = sorted(native_test.keys() & joint_test.keys())
    short_fit = register(native_test, joint_test, common)
    # Keep observations with unambiguous short-track localization. Remove near-duplicates
    # on the evaluation side only. Training poses remain in their original metric frame.
    rotation = np.asarray(long_fit["rotation"])
    reference = np.stack([train[k][0] for k in chosen])
    eligible = {}
    rejects = {"pose": 0, "duplicate": 0}
    for name in common:
        p = joint_test[name][0]
        local = short_fit["scale"] * (short_fit["rotation"] @ p[:3, 3]) + short_fit["translation"]
        if np.linalg.norm(native_test[name][0][:3, 3] - local) > 0.15:
            rejects["pose"] += 1
            continue
        pose = np.eye(4)
        pose[:3, :3] = rotation @ p[:3, :3]
        pose[:3, 3] = long_fit["scale"] * (rotation @ p[:3, 3]) + long_fit["translation"]
        distance = np.linalg.norm(reference[:, :3, 3] - pose[:3, 3], axis=1)
        dot = reference[:, :3, 2] @ pose[:3, 2]
        if np.any((distance <= 0.1) & (dot >= np.cos(np.deg2rad(5)))):
            rejects["duplicate"] += 1
            continue
        eligible[name] = pose, native_test[name][1]
    selected = [(TRAIN, k, train[k]) for k in chosen]
    selected += [(HELD, k, eligible[k]) for k in uniform(chronological(eligible), 20)]
    return selected, rejects, long_fit, short_fit


def load(path, selected):
    records = {(track, key): {} for track, key, _ in selected}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            p = Path(member.name)
            row = records.get((p.parent.parent.name, p.stem))
            if row is None or p.parent.name not in ("images", "depth"):
                continue
            with Image.open(io.BytesIO(archive.extractfile(member).read())) as image:
                row[p.parent.name] = np.array(image)
    return records


def overlap(train, held):
    """Cross-trajectory depth check independent of reconstructed models."""
    centers = np.stack([pose[:3, 3] for _, _, pose in train])
    axes = np.stack([pose[:3, 2] for _, _, pose in train])
    rows = []
    for d, k, p in held:
        cost = np.linalg.norm(centers - p[:3, 3], axis=1) + 2 * (1 - axes @ p[:3, 2])
        a, ka, pa = train[np.argmin(cost)]
        rows.append(reprojection(d, a, k, ka, p, pa))
    return summarize(rows)


def convert(path, dest, trajectory=None):
    tracks = read_tracks(path)
    independent = independent_poses(path, trajectory, tracks) if trajectory else None
    selected, rejects, long_fit, short_fit = split(tracks, independent)
    turns = sensor_turns(selected)
    if turns != 1:
        raise ValueError("Unexpected sensor orientation. Check calibration before conversion.")
    records = load(path, selected)
    dest.mkdir(exist_ok=False, parents=True)
    hashes = {}
    views = {TRAIN: [], HELD: []}
    origins = {}
    for i, (track, key, (pose, k)) in enumerate(selected):
        row = records[track, key]
        if row["images"].shape[:2] != row["depth"].shape:
            raise ValueError("Sensor grid mismatch")
        result = landscape(row["images"], row["depth"].astype(np.uint16), k, pose, turns)
        hashes[str(i)] = save_frame(dest, i, int(key.split("_")[-1]), *result)
        photo, depth, camera, world, _ = result
        views[track].append((depth / 1000, camera[[0, 1, 0, 1], [0, 1, 2, 2]], world))
        origins[str(i)] = f"{track}/{key}"
    audit = dict(
        registration_p95_mm=[long_fit["p95_mm"], short_fit["p95_mm"]],
        removed=rejects,
        cross_track=overlap(views[TRAIN], views[HELD]),
    )
    info = dict(
        dataset="MuSHRoom",
        archive=path.name,
        archive_sha256=digest(path),
        model_frames=list(range(56)),
        review_frames=list(range(56, 76)),
        frame_files=hashes,
        source_frames=origins,
        validity="depth > 0, no measured sensor confidence",
        evaluation_only=audit,
    )
    if trajectory:
        info["train_poses_sha256"] = digest(trajectory / "poses.json")
        audit["independent"] = {k: long_fit[k] for k in ("scale", "median_mm", "p95_mm")}
    atomic_json(dest / "input-split.json", info)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--sensor", choices=["iphone", "kinect"], default="iphone")
    parser.add_argument(
        "--trajectory", type=Path, help="Single recovered scene directory, named after the capture"
    )
    args = parser.parse_args()
    suffix = f"_{args.sensor}.tar.gz"
    for path in sorted(args.source.glob("*" + suffix)):
        name = path.name.removesuffix(suffix)
        if args.trajectory and args.trajectory.name != name:
            continue
        folder = args.destination / name
        file = folder / "input-split.json"
        try:
            audit = (
                json.loads(file.read_text())["evaluation_only"]
                if file.exists()
                else convert(path, folder, args.trajectory)
            )
            saved = json.loads(file.read_text())
            right = [
                json.loads((folder / f"frame_{i:05}.json").read_text())["cameraPoseARFrame"][4]
                for i in saved["model_frames"]
            ]
            if np.median(right) > -0.5:
                raise ValueError("Survey views are not upright")
            if saved["archive_sha256"] != digest(path) or saved.get("train_poses_sha256") != (
                digest(args.trajectory / "poses.json") if args.trajectory else None
            ):
                raise ValueError("Existing conversion has different inputs")
            print(name, digest(file), audit, flush=True)
        except ValueError as error:
            print(name, "excluded", str(error), flush=True)
