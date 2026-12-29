"""Convert a registered modeling split and audit the COLMAP files before GenRecon."""

import argparse
from itertools import islice
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

import capture_rgb
import genrecon
from checkpoint import atomic_json, digest, file_index
from cohort import registered_rooms
from finish import read


def read_camera(line, pose, index):
    number, model, width, height, fx, fy, cx, cy = line.split()
    image_id, *extrinsic, camera_id, name = pose.split()
    if (number, model, width, height) != (str(index), "PINHOLE", "1440", "1920"):
        raise ValueError("Unexpected COLMAP camera or image dimensions")
    if image_id != number or camera_id != number or name != f"{index:05}.png":
        raise ValueError("Misordered image and camera IDs")
    values = np.asarray(extrinsic, dtype=float)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError("Invalid camera extrinsics")
    if abs(np.linalg.norm(values[:4]) - 1) > 1e-8:
        raise ValueError("Expected a unit quaternion")
    rotation = Rotation.from_quat(values[[1, 2, 3, 0]]).as_matrix()
    c2w = np.eye(4)
    c2w[:3, :3] = rotation.T
    c2w[:3, 3] = -rotation.T @ values[4:]
    params = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
    return name, params, c2w


def projection_error(raw, params, c2w):
    """Check image corners and an interior ray after conversion to a unit quaternion."""
    error = capture_rgb.check_projection(raw, c2w, params, center_offset=0)
    # Rounded source matrices can be slightly nonorthogonal. The serialized quaternion
    # encodes a rigid rotation. Allow up to one hundredth of one RGB pixel in this audit.
    if error > 0.01:
        raise ValueError(f"Unexpected COLMAP reprojection error of {error} px")
    return error


def check_points(stream, scan, frame, raw, upright, offset):
    """Backproject measured samples in the original frame, independent of COLMAP poses."""
    z = np.asarray(Image.open(scan / f"depth_{frame:05}.png"), dtype=float)
    confidence = np.asarray(Image.open(scan / f"conf_{frame:05}.png"))
    v, u = np.nonzero((z > 100) & (z < 5000) & (confidence >= 2))
    u, v = u[::3], v[::3]
    if not len(u):
        return 0, 0.0
    samples = np.loadtxt(islice(stream, len(u)), ndmin=2)
    ids = offset + np.arange(1, len(u) + 1)
    if samples.shape != (len(u), 8) or not np.array_equal(samples[:, 0], ids):
        raise ValueError("Missing or unordered 3D samples")
    intrinsics = np.asarray(raw["intrinsics"]).reshape(3, 3)
    rays = np.linalg.solve(intrinsics, np.vstack((7.5 * u, 7.5 * v, np.ones(len(u)))))
    rays[1:] *= -1
    pose = np.asarray(raw["cameraPoseARFrame"]).reshape(4, 4)
    rotation, center = pose[:3, :3], pose[:3, 3]
    world_x, world_y, world_z = rotation @ (rays * (z[v, u] / 1000)) + center[:, None]
    expected = np.column_stack((world_x, -world_z, world_y))
    # The converter inverts its world-to-camera translation using a transpose.
    # Rounded poses contribute (R R^T - I) center before the six-decimal text rounding.
    dx, dy, dz = (rotation @ rotation.T - np.eye(3)) @ center
    delta = samples[:, 1:4] - expected
    worst = float(np.max(np.abs(delta)))
    if worst > 1e-4 or not np.allclose(delta, [dx, -dz, dy], atol=5.01e-7, rtol=0):
        raise ValueError(f"Incorrect metric coordinates at frame {frame}")
    px, py = capture_rgb.photo_samples(raw, u, v)
    colors = upright[np.floor(py).astype(int), np.floor(px).astype(int)]
    if not np.array_equal(samples[:, 4:7], colors):
        raise ValueError(f"Wrong RGB sample at frame {frame}")
    return len(u), worst


def verify(scan, folder):
    split = scan / "input-split.json"
    inputs = read(split)
    train = inputs["model_frames"]
    held = inputs["review_frames"]
    if not train or not held or len(set(train + held)) != len(train + held):
        raise ValueError("Invalid training split")
    expected = {"rgb", "colmap", "measurements.json"}
    expected.update(f"rgb/{i:05}.png" for i in range(1, len(train) + 1))
    expected.update({"colmap/cameras.txt", "colmap/images.txt", "colmap/points3D.txt"})
    if folder.is_symlink():
        raise ValueError("Indirect input directory")
    for path in folder.rglob("*"):
        key = str(path.relative_to(folder))
        if path.is_symlink() or key not in expected:
            raise ValueError(f"Unexpected GenRecon input {key}")
        if not (path.is_dir() if key in {"rgb", "colmap"} else path.is_file()):
            raise ValueError(f"Wrong input type for {key}")
        expected.remove(key)
    if expected:
        raise ValueError("Missing GenRecon input")
    meta = read(folder / "measurements.json")
    if meta["input_split"] != digest(split) or meta["frames"] != train:
        raise ValueError("Different training source")
    colmap = folder / "colmap"
    cameras = (colmap / "cameras.txt").read_text().splitlines()
    poses = (colmap / "images.txt").read_text().splitlines()
    if len(poses) != 2 * len(train) or any(poses[1::2]):
        raise ValueError("Expected one pose and an empty track list per photo")
    photos = folder / "rgb"
    count, errors, max_delta = 0, [], 0.0
    with (colmap / "points3D.txt").open() as points:
        for index, (frame, line, pose) in enumerate(zip(train, cameras, poses[::2], strict=True), 1):
            name, params, c2w = read_camera(line, pose, index)
            raw = read(scan / f"frame_{frame:05}.json")
            errors.append(projection_error(raw, params, c2w))
            upright = np.asarray(Image.open(photos / name))
            original = np.asarray(Image.open(scan / f"frame_{frame:05}.jpg").convert("RGB"))
            if not np.array_equal(upright, np.rot90(original, -1)):
                raise ValueError(f"Unexpected image content at frame {frame}")
            n, delta = check_points(points, scan, frame, raw, upright, count)
            count += n
            max_delta = max(max_delta, delta)
        if points.readline() or not count or count != meta["points"]:
            raise ValueError("Unexpected point count")
    return dict(frames=len(train), points=count, max_error_px=max(errors), max_axis_error_m=max_delta)


def stage(data, room, output):
    row = registered_rooms()["rooms"][room]
    scan = data / "converted" / row["location"]
    split = scan / "input-split.json"
    if digest(split) != row["manifest"]:
        raise ValueError("Manifest differs from the registered source")
    if digest(genrecon.__file__) != "06b9370eeaee48ac31d74786527c871fdb80ee6b8bb16bf32d44c56112167df9":
        raise ValueError("Use the isolated GenRecon RGB conversion patch")
    start = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    folder = output / "input"
    genrecon.convert(scan, split, folder)
    converted = time.monotonic()
    checked = verify(scan, folder)
    files = file_index(folder, sorted(folder.rglob("*")))
    atomic_json(output / "receipt.json", dict(
        room=room, manifest=row["manifest"], files=files, **checked,
        converter=digest(genrecon.__file__), audit=digest(__file__),
        calibration=digest(capture_rgb.__file__),
        conversion_s=converted - start, verification_s=time.monotonic() - converted,
    ))
    print(room, checked, digest(output / "receipt.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("room")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage(args.data, args.room, args.output)
