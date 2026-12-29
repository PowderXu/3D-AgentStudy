"""Evaluate a frozen export. Only the evaluation worker sees withheld frames."""

from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from checkpoint import atomic_json, digest


def appearance(photo, render):
    # Compute luminance SSIM at the fixed output resolution, and full RGB PSNR.
    a, b = (np.asarray(image.convert("L"), dtype=float) for image in (photo, render))

    def blur(field):
        return gaussian_filter(field, 1.5, truncate=3.33)

    x, y = blur(a), blur(b)
    cov = blur(a * b) - x * y
    var = blur(a * a) - x * x + blur(b * b) - y * y
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = (2 * x * y + c1) * (2 * cov + c2) / ((x * x + y * y + c1) * (var + c2))
    rgb = np.asarray(photo, dtype=float) - np.asarray(render, dtype=float)
    mse = float(np.mean(rgb**2))
    return {
        "ssim_y": float(ssim[5:-5, 5:-5].mean()),
        "rgb_mse": mse,
        "psnr": float(10 * np.log10(255**2 / mse)) if mse else None,
    }


def valid_crop(photo, render, rect):
    """Compare only the sensor window. Black borders in converted scans carry no evidence."""
    if rect is None:
        return photo, render
    x, y, width, height = rect
    if x < 0 or y < 0 or min(width, height) <= 0 or x + width > 256 or y + height > 192:
        raise ValueError("Invalid depth window")
    sx, sy = photo.width / 256, photo.height / 192
    box = (
        int(np.ceil(x * sx)),
        int(np.ceil(y * sy)),
        int((x + width) * sx),
        int((y + height) * sy),
    )
    if min(box[2] - box[0], box[3] - box[1]) <= 10:
        raise ValueError("Insufficient pixels for SSIM")
    return photo.crop(box), render.crop(box)


def compare(folder, frame):
    with Image.open(folder / f"frame-{frame}.png") as image:
        render = image.convert("RGB")
    with Image.open(f"raw/frame_{frame:05}.jpg") as image:
        photo = image.convert("RGB").resize(render.size, Image.Resampling.LANCZOS)
    camera = json.loads(Path(f"raw/frame_{frame:05}.json").read_text())
    row = appearance(*valid_crop(photo, render, camera.get("valid_rect_depth")))
    panel = Image.new("RGB", (2 * render.height, render.width + 50), "#182326")
    draw = ImageDraw.Draw(panel)
    for index, (name, image) in enumerate((("Capture", photo), ("Reconstruction", render))):
        left = index * render.height
        panel.paste(image.transpose(Image.Transpose.ROTATE_270), (left, 50))
        draw.text((left + 16, 9), f"{name}   /   {frame}", font=ImageFont.load_default(size=24))
    panel.save(folder / f"pair-{frame}.jpg", quality=94)
    return row


def measure(folder, split):
    for files in split["frame_files"].values():
        for name, sha in files.items():
            if digest(Path("raw") / name) != sha:
                raise ValueError(f"Changed raw input {name}")
    with np.load(folder / "rays.npz") as rays:
        if str(rays["sha256"]) != json.loads((folder / "verified.json").read_text())["sha"]:
            raise ValueError("GLB and projections differ")
        depths = dict(zip(rays["frames"], rays["depth"]))
    scores = {}
    for frame, predicted in depths.items():
        frame = int(frame)
        row = {"held_out": frame in split["review_frames"]}
        with Image.open(f"raw/depth_{frame:05}.png") as image:
            observed = np.rot90(np.asarray(image), -1)
        with Image.open(f"raw/conf_{frame:05}.png") as image:
            valid = (np.rot90(np.asarray(image), -1) >= 2) & (observed > 100) & (observed < 5000)
        hit = (predicted[valid] > 0) & (predicted[valid] < 65535)
        errors = np.abs(predicted.astype(float) - observed)[valid]
        row.update(
            valid=int(valid.sum()),
            hits=int(hit.sum()),
            correct=int((errors <= 50).sum()),
            median_hit_mm=float(np.median(errors[hit])) if hit.any() else None,
            within_50mm=float((errors <= 50).mean()) if len(errors) else None,
        )
        if (folder / f"frame-{frame}.png").is_file():
            row.update(compare(folder, frame))
        scores[str(frame)] = row
    held = [scores[str(i)] for i in split["review_frames"]]
    summary = {}
    for key in ("within_50mm", "ssim_y", "psnr"):
        values = [r[key] for r in held if r[key] is not None]
        summary[key] = {
            "mean": float(np.mean(values)) if values else None,
            "scored": len(values),
            "total": len(held),
        }
    atomic_json(folder / "metrics.json", {"held": summary, "frames": scores})
    return summary
