"""Convert disjoint ARKitScenes trajectories to the development runner's RGB-D convention."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
from arkit import index, interpolate, reprojection, summarize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runner"))
from checkpoint import atomic_json, digest

Z_UP_TO_Y_UP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
CV_TO_GL = np.diag([1, -1, -1, 1])
CCW = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def choose(times, poses, count):
    """Hold out the middle 15% by time. Purge two seconds and repeated views."""
    start, end = times[0] + (times[-1] - times[0]) * np.array([0.425, 0.575])
    held = np.flatnonzero((times >= start) & (times <= end))
    train = np.flatnonzero((times < start - 2) | (times > end + 2))
    keep = np.ones(len(train), dtype=bool)
    for i in held:
        distance = np.linalg.norm(poses[train, :3, 3] - poses[i, :3, 3], axis=1)
        # Forward axes alone also remove duplicate viewpoints with a different roll.
        dot = poses[train, :3, 2] @ poses[i, :3, 2]
        keep &= (distance > 0.1) | (dot < np.cos(np.deg2rad(5)))
    if len(held) < 20 or keep.sum() < count:
        raise ValueError("Too few independent views")
    model = train[keep][np.linspace(0, keep.sum() - 1, count, dtype=int)]
    review = held[np.linspace(0, len(held) - 1, 20, dtype=int)]
    return model.tolist(), review.tolist(), int((~keep).sum())


def landscape(rgb, depth, params, pose, turns):
    """Rotate the sensor and camera together. Preserve field of view by padding, never stretching."""
    fx, fy, cx, cy = params
    h, w = depth.shape
    for _ in range(turns):
        cx, cy = cy, w - 1 - cx
        fx, fy = fy, fx
        h, w = w, h
        pose = pose @ CCW
    rgb = np.rot90(rgb, turns)
    depth = np.rot90(depth, turns)
    scale = min(256 / w, 192 / h)
    width, height = round(w * scale), round(h * scale)
    dx, dy = (256 - width) // 2, (192 - height) // 2
    full = np.zeros((192, 256), dtype=np.uint16)
    full[dy : dy + height, dx : dx + width] = Image.fromarray(depth).resize(
        (width, height), Image.Resampling.NEAREST
    )
    picture = Image.new("RGB", (1920, 1440))
    picture.paste(
        Image.fromarray(rgb).resize(
            (round(width * 7.5), round(height * 7.5)), Image.Resampling.BICUBIC
        ),
        (round(dx * 7.5), round(dy * 7.5)),
    )
    sx, sy = width / w, height / h
    k = np.array(
        [
            [fx * sx, 0, (cx + 0.5) * sx - 0.5 + dx],
            [0, fy * sy, (cy + 0.5) * sy - 0.5 + dy],
            [0, 0, 1.0],
        ]
    )
    return picture, full, k, pose, [dx, dy, width, height]


def save_frame(dest, i, stamp, photo, depth, k, pose, rect):
    k_raw = k.copy()
    k_raw[:2] *= 7.5
    record = {
        "intrinsics": k_raw.ravel().tolist(),
        "cameraPoseARFrame": (Z_UP_TO_Y_UP @ pose @ CV_TO_GL).ravel().tolist(),
        "time": float(stamp),
        "frame_index": i,
        "valid_rect_depth": rect,
    }
    names = [f"frame_{i:05}.jpg", f"frame_{i:05}.json", f"depth_{i:05}.png", f"conf_{i:05}.png"]
    photo.save(dest / names[0], quality=97)
    atomic_json(dest / names[1], record)
    Image.fromarray(depth).save(dest / names[2])
    # Encode valid pixels instead of inventing a sensor confidence measurement.
    Image.fromarray(np.where(depth > 0, 2, 0).astype("uint8")).save(dest / names[3])
    return {n: digest(dest / n) for n in names}


def convert(source, dest, count):
    dest.mkdir(exist_ok=False, parents=True)
    with ZipFile(source / "lowres_wide.zip") as rgb, ZipFile(source / "lowres_depth.zip") as z, ZipFile(
        source / "lowres_wide_intrinsics.zip"
    ) as params:
        frames, depths, cams = index(rgb, ".png"), index(z, ".png"), index(params, ".pincam")
        common = np.asarray(sorted(frames.keys() & depths.keys() & cams.keys()))
        t, poses = interpolate(source / "lowres_wide.traj", common)
        model, review, repeats = choose(t, poses, count)
        up = np.median(poses[model, 2, :2], axis=0)
        turns = int(np.argmax([-up[0], -up[1], up[0], up[1]]))
        hashes = {}
        previous = None
        checks = []
        for i in sorted(model + review):
            stamp = t[i]
            with Image.open(BytesIO(rgb.read(frames[stamp]))) as img:
                color = np.asarray(img.convert("RGB"))
            with Image.open(BytesIO(z.read(depths[stamp]))) as img:
                depth = np.asarray(img, dtype=np.uint16)
            ka = np.fromstring(params.read(cams[stamp]).decode(), sep=" ")
            if depth.shape != color.shape[:2] or tuple(ka[:2]) != depth.shape[::-1]:
                raise ValueError("RGB, intrinsics and depth use different grids")
            photo, depth, k, pose, rect = landscape(color, depth, ka[2:], poses[i], turns)
            hashes[str(i)] = save_frame(dest, i, stamp, photo, depth, k, pose, rect)
            if i in model:
                cam = k[[0, 1, 0, 1], [0, 1, 2, 2]]
                if previous:
                    a, ka, pa = previous
                    checks.append(reprojection(a, depth / 1000, ka, cam, pa, pose))
                previous = depth / 1000, cam, pose
        info = dict(
            dataset="ARKitScenes",
            video=source.name,
            model_frames=model,
            review_frames=review,
            frame_files=hashes,
            validity="depth > 0, no measured sensor confidence",
            source_frames=len(t),
            purged_repeats=repeats,
            ccw_turns=turns,
            modeled_reprojection=summarize(checks),
        )
        atomic_json(dest / "input-split.json", info)
        print(
            {k: v for k, v in info.items() if k not in ("frame_files", "model_frames", "review_frames")}
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--frames", type=int, default=56)
    args = parser.parse_args()
    convert(args.source, args.destination, args.frames)
