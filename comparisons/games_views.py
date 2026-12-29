"""Stage the six registered RGB camera sets for GAMES. Pi3X and scene inference are separate."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import capture_rgb
from checkpoint import atomic_json, digest
from cohort import registered_rooms
from fit.scene_io import B4
from prepare_arkit import CV_TO_GL

# A clockwise image rotation maps a new camera ray (x, y, z) to (y, -x, z).
UPRIGHT_TO_RAW = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def camera(data, name):
    pose = np.array(data["cameraPoseARFrame"], float).reshape(4, 4)
    pose[3] = [0, 0, 0, 1]
    k = np.array(data["intrinsics"], float).reshape(3, 3)
    if (not np.isfinite(pose).all() or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k, [[k[0, 0], 0, k[0, 2]], [0, k[1, 1], k[1, 2]], [0, 0, 1]])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=2e-5)
            or np.linalg.det(pose[:3, :3]) < 0):
        raise ValueError(f"Expected a calibrated pinhole camera for {name}")
    upright_cv = B4 @ pose @ CV_TO_GL @ UPRIGHT_TO_RAW
    fx, fy, cx, cy = capture_rgb.upright_intrinsics(data)
    # Boxer's rasterizer locates the first pixel center at (0, 0).
    record = dict(
        file_path=name, w=1440, h=1920, fl_x=fx, fl_y=fy,
        cx=cx - 0.5, cy=cy - 0.5, transform_matrix=(upright_cv @ CV_TO_GL).tolist(),
    )
    return record, upright_cv


def check_projection(data, record, cv):
    params = np.array([
        [record["fl_x"], 0, record["cx"]], [0, record["fl_y"], record["cy"]], [0, 0, 1]
    ])
    error = capture_rgb.check_projection(data, cv, params, center_offset=0.5)
    if not np.isfinite(error) or error > 1e-5:
        raise ValueError("Inconsistent calibrated views")
    return error


def stage(scan, row, root):
    split = scan / "input-split.json"
    if digest(split) != row["manifest"]:
        raise ValueError("Wrong input manifest")
    data = json.loads(split.read_text())
    ids = data["model_frames"]
    held = data["review_frames"]
    if not ids or len(held) != 20 or len(set(ids + held)) != len(ids) + len(held):
        raise ValueError("Unregistered, overlapping or missing camera set")
    dslr = root / "dslr"
    rgb = dslr / "resized_undistorted_images"
    pose_file = dslr / "nerfstudio/transforms_undistorted.json"
    split_file = dslr / "train_test_lists.json"
    target = root / "conditioning.npz"
    if root.exists():
        raise FileExistsError(root)
    rgb.mkdir(parents=True)
    pose_file.parent.mkdir()
    records, poses, photos = [], [], {}
    for ix, frame in enumerate(ids):
        source = scan / f"frame_{frame:05}.jpg"
        calibration = source.with_suffix(".json")
        for file in (source, calibration):
            if digest(file) != data["frame_files"][str(frame)][file.name]:
                raise ValueError(f"Changed observation {frame}")
        name = f"view_{ix:05}.png"
        record, pose = camera(json.loads(calibration.read_text()), name)
        records.append(record)
        poses.append(pose)
        with Image.open(source) as image:
            if image.size != (1920, 1440):
                raise ValueError("Unexpected source resolution")
            image.convert("RGB").transpose(Image.Transpose.ROTATE_270).save(rgb / name, compress_level=1)
        photos[name] = digest(rgb / name)
    # Do not supply the names, poses or photos of the twenty withheld views.
    atomic_json(split_file, dict(train=list(photos), test=[]))
    atomic_json(pose_file, dict(camera_model="PINHOLE", frames=records, test_frames=[]))
    np.savez(target, image_names=list(photos), input_c2w=np.stack(poses))

    records = json.loads(pose_file.read_text())["frames"]
    training = json.loads(split_file.read_text())["train"]
    with np.load(target, allow_pickle=False) as saved:
        if training != saved["image_names"].tolist() or set(training) != {p.name for p in rgb.iterdir()}:
            raise ValueError("Training camera names changed")
        errors = []
        for frame, name, record, cv in zip(ids, training, records, saved["input_c2w"], strict=True):
            if record["file_path"] != name or not np.allclose(record["transform_matrix"] @ CV_TO_GL, cv):
                raise ValueError("Camera names or orientation disagree")
            original = json.loads((scan / f"frame_{frame:05}.json").read_text())
            errors.append(check_projection(original, record, cv))
    return dict(calibration=digest(capture_rgb.__file__), manifest=row["manifest"],
                cameras=digest(target), transforms=digest(pose_file),
                split=digest(split_file), photos=photos, max_error_px=max(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rooms = registered_rooms()["rooms"]
    guard = json.loads((Path(__file__).resolve().parents[1] / "amendments/lr6/lr6.guard").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    for index, key in enumerate(guard["allowed"]):
        room = key.removeprefix("lr-")
        row = rooms[room]
        name = f"capture-{index:02}"
        info = stage(args.data / "converted" / row["location"], row, args.output / name)
        atomic_json(args.output / (name + ".json"), dict(room=room, code=digest(__file__), **info))
        print(name, room, len(info["photos"]), info["max_error_px"], flush=True)
