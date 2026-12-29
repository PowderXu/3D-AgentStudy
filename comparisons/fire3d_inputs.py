"""Make a single modeling-only RGB-D clip and an adapted Fire3D video protocol."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

import games_views
import tsdf
from checkpoint import atomic_json, digest, file_index
from cohort import registered_rooms
from three_rooms import ROOMS

VIDEO = "748b4c31781f2e6e0adf2157d2ee769b75ab4afa4a3465fd2afb6d60a190e917"
GEOMETRY = "06cf561b07b5268884a142523de7f90587850a46936e75dc4623508bd15dc307"


def select(meta):
    frames = meta["model_frames"]
    held = meta["review_frames"]
    if not frames or frames != sorted(set(frames)) or len(set(held)) != 20 or set(frames) & set(held):
        raise ValueError("Invalid modeling split")
    return [frames[i] for i in np.linspace(0, len(frames)-1, min(60, len(frames))).round().astype(int)]


def camera(raw):
    # Use integer pixel centers as in project_depth_to_points. Rotate the camera with the photo.
    record, pose = games_views.camera(raw, "frame.png")
    games_views.check_projection(raw, record, pose)
    scale = 512 / 1920
    fx, fy = record["fl_x"] * scale, record["fl_y"] * scale
    cx, cy = ((record[key] + 0.5) * scale - 0.5 for key in ("cx", "cy"))
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), pose[:3]


def stage(source, data, room, output):
    start = time.monotonic()
    row = registered_rooms()["rooms"][room]
    scan = data / "converted" / row["location"]
    split = scan / "input-split.json"
    if digest(split) != row["manifest"]:
        raise ValueError("Changed capture")
    meta = json.loads(split.read_text())
    frames = select(meta)
    bundle = output / "bundle"
    clip = bundle / "Imaginarium"
    clip.mkdir(parents=True, exist_ok=False)
    cameras, poses, images, depths = [], [], [], []
    for frame in frames:
        hashes = meta["frame_files"][str(frame)]
        photo = scan / f"frame_{frame:05}.jpg"
        if digest(photo) != hashes[photo.name]:
            raise ValueError("Changed photograph")
        _, _, mm = tsdf.observation(scan, frame, hashes)
        if not mm.any():
            raise ValueError(f"Empty depth image at {frame}")
        k, pose = camera(json.loads(photo.with_suffix(".json").read_text()))
        with Image.open(photo) as image:
            if image.size != (1920, 1440):
                raise ValueError("Inconsistent photograph extent")
            upright = image.convert("RGB").transpose(Image.Transpose.ROTATE_270)
            images.append(np.asarray(upright.resize((384, 512), Image.Resampling.BOX)))
        depths.append(np.rot90(mm, -1).repeat(2, axis=0).repeat(2, axis=1))
        cameras.append(k)
        poses.append(pose)
    np.savez(clip / "clip.npz", k=cameras, c2w=poses, rgb=images, mm=depths)
    atomic_json(clip / "frames.json", dict(scene_id=room, video_id=0, frames=frames))
    release = source / "configs/inference/fire3d_video_v1.json"
    geometry = source / "benchmarks/scene_reconstruction/run_lc64_geometry.py"
    if digest(release) != VIDEO or digest(geometry) != GEOMETRY:
        raise ValueError("Mismatched Fire3D release")
    protocol = json.loads(release.read_text())
    protocol.update(name="registered_rgbd_video", input_rgb=dict(mode="registered_rgbd"),
                    scope=dict(dataset="imaginarium", scene_id=room), status="adaptation")
    # No instance annotation, so no supervised perception metrics or reference gates.
    protocol["perception"]["required_outputs"].remove("det_seg_metrics.json")
    protocol["evaluation"] = {"enabled": False}
    atomic_json(bundle / "protocol.json", protocol)
    atomic_json(bundle / "manifest.json", dict(schema="ff_scene_geometry_manifest_v1",
                dataset="imaginarium", dataset_subdir="Imaginarium",
                scenes=[dict(scene_id=room, video_id=0, num_frames=len(frames))]))
    # Route both stages through the same cameras. Never enter the annotation loader.
    hook = '    intrinsics, c2ws, (height, width) = read_cameras(str(dataset_root / scene["camera_path"]))'
    code = geometry.read_text()
    if code.count(hook) != 1:
        raise ValueError("Unknown reconstruction loader")
    prefix = code[:code.index(hook)]
    suffix = code[code.index("def filter_dino_features_to_projected_depth_grid"):]
    (bundle / geometry.name).write_text(prefix +
        "    from utils.data_imaginarium import reconstruction\n"
        "    return reconstruction(args, manifest, scene, dataset_root)\n\n\n" + suffix)
    receipt = output / "receipt.json"
    atomic_json(receipt, dict(room=room, manifest=row["manifest"], frames=frames,
                              protocol=VIDEO, geometry=GEOMETRY, converter=digest(__file__),
                              loader=digest(Path(__file__).with_name("fire3d_loader.py")),
                              files=file_index(bundle, sorted(bundle.rglob("*"))),
                              seconds=time.monotonic() - start))
    print(room, len(frames), digest(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("room", choices=ROOMS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage(args.source, args.data, args.room, args.output)
