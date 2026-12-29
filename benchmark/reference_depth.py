"""Independent calibration checks with MuSHRoom's FARO depth. Never stage these files for editing."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image

from arkit import reprojection, summarize
from prepare_arkit import CCW, CV_TO_GL, atomic_json, digest
from prepare_mushroom import read_tracks, TRAIN
from mushroom import register


def extract(archive, manifests, target):
    stamp = json.loads(archive.with_name(archive.name + ".verified").read_text())
    if digest(archive) != stamp["sha256"]:
        raise ValueError("Unexpected reference archive")
    wanted = {}
    for scene, split in manifests.items():
        for frame, source in split["source_frames"].items():
            track, stem = source.split("/")
            name = f"room_datasets/{scene}/iphone/{track}/reference_depth/{stem}.png"
            wanted[name] = (scene, frame)
    target.mkdir(parents=True, exist_ok=False)
    hashes = {scene: {} for scene in manifests}
    with tarfile.open(archive, "r|gz") as stream:
        for entry in stream:
            if entry.name not in wanted or not entry.isfile():
                continue
            room, frame = wanted.pop(entry.name)
            with Image.open(BytesIO(stream.extractfile(entry).read())) as image:
                if image.size != (738, 994):
                    raise ValueError(f"Unmatched reference raster {entry.name}")
                depth = image.transpose(Image.Transpose.ROTATE_90)
                depth = depth.resize((256, 190), Image.Resampling.NEAREST)
                path = target / room / f"depth_{int(frame):05}.png"
                path.parent.mkdir(exist_ok=True)
                padded = np.zeros((192, 256), dtype=np.uint16)
                padded[1:-1] = np.asarray(depth)
                Image.fromarray(padded).save(path)
                hashes[room][frame] = digest(path)
    atomic_json(
        target / "index.json",
        dict(
            archive=stamp,
            files=hashes,
            absent=sorted(wanted),
            origins={room: data["source_frames"] for room, data in manifests.items()},
        ),
    )


def paired_residuals(pairs, keys):
    shared = [
        row for row in pairs if all(key in row and row[key][0] >= 200 for key in keys)
    ]
    values = {key: np.asarray([row[key][1] for row in shared]) for key in keys}
    return dict(
        frames=[row["review"] for row in shared],
        median_mm={
            k: float(np.median(v)) if shared else None for k, v in values.items()
        },
        median_difference_from_mobile_pose_mm={
            k: float(np.median(v - values["mobile_pose"])) if shared else None
            for k, v in values.items()
            if k != "mobile_pose"
        },
    )


def measure(source, folder, split, reference, hashes):
    """Compare identical pixel grids. Change only the two poses in the registration diagnostic."""
    if digest(source) != split["archive_sha256"]:
        raise ValueError("Camera archive changed")
    tracks = read_tracks(source)
    native = tracks[TRAIN]["transformations"]
    joint = tracks[TRAIN]["transformations_colmap"]
    if "train_poses_sha256" in split:
        scale = split["evaluation_only"]["independent"]["scale"]
    else:
        scale = register(native, joint, sorted(native.keys() & joint.keys()))["scale"]
    rows = {}
    for i in split["model_frames"] + split["review_frames"]:
        name = str(i)
        track, stem = split["source_frames"][name].split("/")
        for prefix, suffix in (("frame", "json"), ("depth", "png")):
            file = f"{prefix}_{i:05}.{suffix}"
            if digest(folder / file) != split["frame_files"][name][file]:
                raise ValueError("Source changed")
        camera = json.loads((folder / f"frame_{i:05}.json").read_text())
        if camera["valid_rect_depth"] != [0, 1, 256, 190]:
            raise ValueError("Depth grids do not match")
        pose = np.asarray(camera["cameraPoseARFrame"]).reshape(4, 4) @ CV_TO_GL
        intrinsics = np.asarray(camera["intrinsics"]).reshape(3, 3) / 7.5
        k = intrinsics[[0, 1, 0, 1], [0, 1, 2, 2]]
        aligned = tracks[track]["transformations_colmap"].get(stem)
        if aligned is not None:
            aligned = aligned[0] @ CCW
            aligned[:3, 3] *= scale
        file = f"depth_{i:05}.png"
        mobile = np.asarray(Image.open(folder / file), float)
        laser = None
        same = None
        if name in hashes:
            if digest(reference / file) != hashes[name]:
                raise ValueError("Reference changed")
            laser = np.asarray(Image.open(reference / file), float)
            valid = (mobile > 100) & (mobile < 5000) & (laser > 100) & (laser < 5000)
            error = np.abs(laser[valid] - mobile[valid])
            if error.size:
                same = dict(
                    samples=len(error),
                    median_mm=float(np.median(error)),
                    agreement=float(np.mean(error <= 50)),
                )
        rows[i] = dict(
            pose=pose, joint=aligned, k=k, mobile=mobile, laser=laser, same=same
        )

    def distance(a, b):
        return np.linalg.norm(a[:3, 3] - b[:3, 3]) + 2 * (1 - a[:3, 2] @ b[:3, 2])

    # Use exactly the same pair for the four tests, including when a camera is unavailable.
    errors = {
        key: [] for key in ("mobile_pose", "mobile_joint", "laser_pose", "laser_joint")
    }
    pairs = []
    for i in split["review_frames"]:
        a = rows[i]
        j = min(
            split["model_frames"], key=lambda n: distance(a["pose"], rows[n]["pose"])
        )
        b = rows[j]
        pair = dict(review=i, train=j, same=a["same"])
        for key in errors:
            sensor, frame = key.split("_")
            if any(view[k] is None for view in (a, b) for k in (sensor, frame)):
                continue
            result = reprojection(
                a[sensor] / 1000, b[sensor] / 1000, a["k"], b["k"], a[frame], b[frame]
            )
            pair[key] = result
            errors[key].append(result)
        pairs.append(pair)
    same = [p["same"] for p in pairs if p["same"] is not None]
    return dict(
        split_sha256=digest(folder / "input-split.json"),
        rendered_depth_frames=len(hashes),
        matched_held=len(same),
        same_frame_median_mm=(
            float(np.median([p["median_mm"] for p in same])) if same else None
        ),
        same_frame_agreement=(
            float(np.mean([p["agreement"] for p in same])) if same else None
        ),
        cross_track={key: summarize(values) for key, values in errors.items()},
        same_pairs=paired_residuals(pairs, errors.keys()),
        pairs=pairs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("converted", type=Path)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    rooms = {
        p.parent.name: json.loads(p.read_text())
        for p in sorted(args.converted.glob("*/input-split.json"))
    }
    index = args.evaluation / "index.json"
    if not index.exists():
        extract(args.dataset / "reference_depth.tar.gz", rooms, args.evaluation)
    info = json.loads(index.read_text())
    print("missing", len(info["absent"]))
    for room, split in rooms.items():
        if split["source_frames"] != info["origins"][room]:
            raise ValueError("Reference frames were indexed against a different split")
        result = measure(
            args.dataset / split["archive"],
            args.converted / room,
            split,
            args.evaluation / room,
            info["files"][room],
        )
        atomic_json(args.evaluation / (room + ".json"), result)
        result.pop("pairs")
        print(room, json.dumps(result), flush=True)
