"""Build an AHa-3D metric reference bundle from a registered modeling split only."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

import capture_rgb
import games_views
import tsdf
from checkpoint import atomic_json, digest, file_index
from cohort import registered_rooms


def depth_camera(k):
    """Rotate integer depth samples clockwise and use pixel centers at half integers."""
    return np.array([[k[1, 1], 0, 191.5 - k[1, 2]], [0, k[0, 0], k[0, 2] + 0.5], [0, 0, 1]])


def interior(z):
    """Discard boundaries adjacent to missing depths or steps above 5 cm."""
    keep = z > 0
    for axis in (0, 1):
        pairs = np.swapaxes(z, axis, 0)
        mask = np.swapaxes(keep, axis, 0)
        # Inputs are millimeter depths. Keep exactly 50 mm despite float32 roundoff.
        close = np.rint(1000 * np.abs(pairs[1:] - pairs[:-1])) <= 50
        mask[1:] &= close
        mask[:-1] &= close
    return keep


def write_bundle(scan, meta, dest):
    ids = meta["model_frames"]
    held = meta["review_frames"]
    if (
        not ids
        or ids != sorted(set(ids))
        or len(held) != 20
        or len(set(held)) != 20
        or set(ids).intersection(held)
    ):
        raise ValueError("Require distinct ordered modeling frames and separate evaluation frames")
    photos = dest / "photos"
    photos.mkdir(parents=True)
    shape = len(ids), 256, 192
    rgb = np.empty((*shape, 3), np.uint8)
    local = np.empty((*shape, 3), np.float32)
    world = np.empty_like(local)
    poses, intrinsics, frames, cameras = [], [], [], []
    y, x = np.indices(shape[1:])
    for slot, frame in enumerate(ids):
        hashes = meta["frame_files"][str(frame)]
        source = scan / f"frame_{frame:05}.jpg"
        if digest(source) != hashes[source.name]:
            raise ValueError("RGB observation changed")
        k, _, mm = tsdf.observation(scan, frame, hashes)
        raw = json.loads(source.with_suffix(".json").read_text())
        photo = photos / f"{slot:05}.png"
        record, pose = games_views.camera(raw, photo.name)
        games_views.check_projection(raw, record, pose)
        fx, fy, cx, cy = capture_rgb.upright_intrinsics(raw)
        native = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
        with Image.open(source) as image:
            if image.size != (1920, 1440):
                raise ValueError("Unexpected photo size")
            upright = image.convert("RGB").transpose(Image.Transpose.ROTATE_270)
            upright.save(photo, compress_level=1)
            rgb[slot] = np.asarray(upright.resize((192, 256), Image.Resampling.BOX))

        depth_k = depth_camera(k)
        rays = np.stack((x + 0.5, y + 0.5, np.ones_like(x)), axis=-1) @ np.linalg.inv(depth_k).T
        local[slot] = rays * (np.rot90(mm, -1)[..., None] / 1000)
        world[slot] = local[slot] @ pose[:3, :3].T + pose[:3, 3]
        poses.append(pose)
        intrinsics.append(depth_k)
        frames.append(
            dict(
                slot=slot,
                source_frame=frame,
                timeline_frame=frame + 1,
                path=str(photo.relative_to(dest)),
            )
        )
        cameras.append(
            dict(
                source_frame=frame,
                c2w=pose.tolist(),
                intrinsics=depth_k.tolist(),
                intrinsics_source=native,
            )
        )

    # The sources use different clocks. For indexed still images only the order has meaning.
    timeline = list(range(len(ids)))
    grid = dict(frame_indices=ids, processed_size_wh=[192, 256], timestamps_seconds=timeline)
    atomic_json(
        dest / "observations.json",
        dict(source_kind="posed_rgb_sequence", size_wh=[1440, 1920], frames=frames),
    )
    atomic_json(
        dest / "cameras.json",
        dict(
            calibration_mode="per_frame",
            units="m",
            processed_size_wh=grid["processed_size_wh"],
            world_transform=np.eye(4).tolist(),
            frames=cameras,
        ),
    )
    atomic_json(
        dest / "inputs.json", dict(**grid, time_basis="view order", depth_source="registered")
    )
    np.savez(dest / "inputs.npz", rgb=rgb, frame_indices=ids, timestamps_seconds=timeline)
    z = local[..., 2]
    valid = z > 0
    non_edge = np.stack([interior(frame) for frame in z])
    world[~valid] = np.nan
    local[~valid] = np.nan
    # The public interface reads positive logits as usable. These flags are not sensor scores.
    np.savez(
        dest / "predictions.npz",
        points=world,
        local_points=local,
        camera_poses=poses,
        intrinsics=intrinsics,
        non_edge=non_edge,
        conf=np.where(valid[..., None], 1, -1).astype("f4"),
    )
    slots, ys, xs = np.nonzero(non_edge)
    np.savez(
        dest / "reference_samples.npz",
        vertices=world[non_edge],
        colors=rgb[non_edge],
        frame_slot=slots.astype("i4"),
        pixel_yx=np.column_stack((ys, xs)).astype("i4"),
        frame_indices=ids,
        world_transform=np.eye(4),
    )


def check_photo(source, expected_hash, selected, rgb):
    if digest(source) != expected_hash:
        raise ValueError("Original photograph changed")
    with Image.open(source) as image, Image.open(selected) as photo:
        expected = image.convert("RGB").transpose(Image.Transpose.ROTATE_270)
        if not np.array_equal(photo, expected):
            raise ValueError(f"Wrong photograph for {source.name}")
        if not np.array_equal(rgb, expected.resize((192, 256), Image.Resampling.BOX)):
            raise ValueError(f"Wrong processed RGB for {source.name}")


def verify(scan, meta, dest):
    """Reload through the upstream readers and project the recovered world points into photos."""
    from aha3d.reference_inputs import depth_for_camera, load_reference_bundle
    from aha3d.video_input.depth_review import pi3x_depths
    from aha3d.video_input.fixed_inputs import load_inputs

    data = load_inputs(dest / "observations.json", dest / "cameras.json")
    ref = load_reference_bundle(dest)
    ids = meta["model_frames"]
    if ref.frame_indices.tolist() != ids or [f["source_frame"] for f in data.frames] != ids:
        raise ValueError("Source IDs changed")
    # The public depth review consumes camera-space points, while mask lifting uses world points.
    grid = np.empty((256, 192), dtype=np.float32)
    reviews = {i: dict(K=data.K(i), c2w=data.pose(i), depth=grid) for i in range(len(ids))}
    reviewed = pi3x_depths(data, dest, reviews)
    if reviewed.keys() != reviews.keys():
        raise ValueError("Missing depth review slots")
    maximum = 0.0
    for slot, frame in enumerate(ids):
        hashes = meta["frame_files"][str(frame)]
        source = scan / f"frame_{frame:05}.jpg"
        check_photo(source, hashes[source.name], data.frames[slot]["path"], ref.rgb[slot])
        k, _, mm = tsdf.observation(scan, frame, hashes)
        z = np.rot90(mm, -1) / 1000
        valid = z > 0
        if not np.array_equal(ref.valid[slot], valid):
            raise ValueError(f"Invalid depth support at frame {frame}")
        y, x = np.nonzero(valid)
        rays = (
            np.column_stack((x + 0.5, y + 0.5, np.ones(len(y)))) @ np.linalg.inv(depth_camera(k)).T
        )
        if not np.allclose(ref.local_points[slot][valid], rays * z[valid, None], atol=1e-5, rtol=0):
            raise ValueError(f"Wrong local points at frame {frame}")
        reprojected = depth_for_camera(
            ref, frame, data.K(slot), data.pose(slot), data.size, (192, 256)
        )
        expected = interior(z)
        for depth, mask in (reprojected, reviewed[slot]):
            if not np.array_equal(mask, expected):
                raise ValueError(f"Reprojected depth support changed at frame {frame}")
            errors = np.abs(depth[mask] - z[mask])
            if not np.isfinite(errors).all() or np.any(errors > 1e-4):
                raise ValueError(f"Depth differs from source at frame {frame}")
            maximum = max(maximum, float(errors.max(initial=0)))
    with np.load(dest / "reference_samples.npz", allow_pickle=False) as samples:
        slot, y, x = np.nonzero(ref.non_edge)
        if (
            not len(slot)
            or not np.array_equal(samples["frame_slot"], slot)
            or not np.array_equal(samples["pixel_yx"], np.column_stack((y, x)))
            or not np.array_equal(samples["vertices"], ref.points[ref.non_edge])
            or not np.array_equal(samples["colors"], ref.rgb[ref.non_edge])
        ):
            raise ValueError("Inconsistent sparse and dense measurements")
    return dict(
        frames=len(ids), valid=int(ref.valid.sum()), interior=len(slot), max_z_error_m=maximum
    )


def stage(data, room, output):
    start = time.monotonic()
    row = registered_rooms()["rooms"][room]
    scan = data / "converted" / row["location"]
    split = scan / "input-split.json"
    if digest(split) != row["manifest"]:
        raise ValueError("Input differs from registration")
    meta = json.loads(split.read_text())
    output.mkdir(parents=True, exist_ok=False)
    dest = output / "bundle"
    write_bundle(scan, meta, dest)
    prepared = time.monotonic()
    report = verify(scan, meta, dest)
    files = file_index(dest, sorted(dest.rglob("*")))
    code = [__file__, capture_rgb.__file__, games_views.__file__, tsdf.__file__]
    atomic_json(
        output / "receipt.json",
        dict(
            room=room,
            manifest=row["manifest"],
            files=files,
            converter={Path(p).name: digest(p) for p in code},
            **report,
            conversion_s=prepared - start,
            verification_s=time.monotonic() - prepared,
        ),
    )
    print(room, report, digest(output / "receipt.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("room")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage(args.data, args.room, args.output)
