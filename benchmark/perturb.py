"""Build disjoint robustness inputs. No pristine training file is linked into a changed frame."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from prepare_arkit import atomic_json, digest

SEED = 20261220
MODES = ("half", "occluded", "noise")


def subset(frames):
    """Take half the views but retain the three cameras that define the clean evaluation lights."""
    count = len(frames) // 2
    if count < 3:
        raise ValueError("Need at least six training cameras")
    mid = (len(frames) - 1) // 2
    first = np.linspace(0, mid, (count - 1) // 2 + 1, dtype=int)[:-1]
    last = np.linspace(mid, len(frames) - 1, count - len(first), dtype=int)
    return [frames[i] for i in np.r_[first, last]]


def occlude(folder, frame, rng):
    record = json.loads((folder / f"frame_{frame:05}.json").read_text())
    x, y, w, h = record["valid_rect_depth"]
    width, height = round(0.4 * w), round(0.5 * h)
    left = int(rng.integers(x, x + w - width + 1))
    top = int(rng.integers(y, y + h - height + 1))
    window = left, top, left + width, top + height

    # Match the converter's separately rounded image origin and scale.
    def rgb(p, origin, size):
        return round(origin * 7.5) + round((p - origin) * round(7.5 * size) / size)

    pixels = (
        rgb(left, x, w),
        rgb(top, y, h),
        rgb(left + width, x, w),
        rgb(top + height, y, h),
    )
    for channel in ("depth", "conf"):
        path = folder / f"{channel}_{frame:05}.png"
        with Image.open(path) as src:
            image = src.copy()
        image.paste(0, window)
        image.save(path)
    path = folder / f"frame_{frame:05}.jpg"
    with Image.open(path) as image:
        original = image.convert("RGB")
    masked = original.copy()
    masked.paste((128, 128, 128), pixels)
    masked.save(path, quality=97)
    with Image.open(path) as decoded:
        # Re-encoding can also change uncovered pixels. Report this separately.
        error = np.abs(
            np.asarray(decoded, dtype=np.int16) - np.asarray(original, dtype=np.int16)
        )
    l, t, r, b = pixels
    valid = np.ones(error.shape[:2], dtype=bool)
    valid[t:b, l:r] = False
    return dict(
        depth_box=window, rgb_box=pixels, outside_rgb_mae=float(error[valid].mean())
    )


def noise(folder, frame, rng):
    path = folder / f"depth_{frame:05}.png"
    with Image.open(path) as image:
        depth = np.array(image, dtype=np.uint16)
    valid = depth > 0
    values = depth[valid].astype(float)
    if not len(values):
        return dict(samples=0, rms_mm=None)
    changed = np.clip(np.rint(values + rng.normal(0, 40, len(values))), 1, 65535)
    depth[valid] = changed
    Image.fromarray(depth).save(path)
    return dict(
        samples=len(values), rms_mm=float(np.sqrt(np.mean((changed - values) ** 2)))
    )


def build(source, output, mode):
    split = source / "input-split.json"
    data = json.loads(split.read_text())
    train, held = data["model_frames"], data["review_frames"]
    if (
        mode not in MODES
        or data.get("layout")
        or "perturbation" in data
        or len(set(train + held)) != len(train + held)
        or not held
    ):
        raise ValueError("Expected a pristine benchmark split without a layout prior")
    lights = [train[i] for i in np.linspace(0, len(train) - 1, 3, dtype=int)]
    if data.get("lighting_frames", lights) != lights:
        raise ValueError("Unexpected light selection")
    kept = subset(train) if mode == "half" else train
    if not set(lights).issubset(kept) or len(kept) != len(set(kept)):
        raise ValueError("Invalid retained camera set")
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    report = dict(mode=mode, clean=digest(split), seed=SEED, changes={})
    for i in kept + held:
        names = [
            f"frame_{i:05}.jpg",
            f"frame_{i:05}.json",
            f"depth_{i:05}.png",
            f"conf_{i:05}.png",
        ]
        expected = data["frame_files"][str(i)]
        if set(names) != set(expected):
            raise ValueError("Incomplete clean input")
        for name in names:
            shutil.copyfile(source / name, output / name)
            if digest(output / name) != expected[name]:
                raise ValueError(f"Input changed: {name}")
        if i in kept and mode != "half":
            rng = np.random.default_rng([SEED, i])
            change = occlude if mode == "occluded" else noise
            report["changes"][str(i)] = change(output, i, rng)
        files[str(i)] = {name: digest(output / name) for name in names}
        if i in held and files[str(i)] != expected:
            raise ValueError("Scoring frame changed")
    data.update(
        model_frames=kept,
        lighting_frames=lights,
        frame_files=files,
        perturbation=report,
    )
    atomic_json(output / "input-split.json", data)
    return digest(output / "input-split.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("mode", choices=MODES)
    args = parser.parse_args()
    print(build(args.source, args.destination, args.mode))
