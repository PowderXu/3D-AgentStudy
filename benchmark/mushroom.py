"""Check iPhone captures in their native frame. Joint COLMAP poses stay in the evaluator."""

import argparse
from collections import defaultdict
from pathlib import Path
import io
import json
import tarfile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from arkit import reprojection, summarize

OPENGL_TO_CV = np.diag([1, -1, -1, 1])


def cameras(doc):
    table = {}
    for row in doc["frames"]:
        key = Path(row["file_path"]).stem
        if key in table:
            raise ValueError(f"Duplicate camera {key}")
        if key != Path(row["depth_file_path"]).stem:
            raise ValueError("Depth name differs from camera")
        p = np.array(row["transform_matrix"], dtype=float) @ OPENGL_TO_CV
        k = np.array([row.get(n, doc.get(n)) for n in ("fl_x", "fl_y", "cx", "cy")], dtype=float)
        if not np.isfinite(p).all() or not np.isfinite(k).all() or min(k[:2]) <= 0:
            raise ValueError(key)
        table[key] = (p, k)
    return table


def register(native, optimized, keys):
    # Use camera orientations to disambiguate near-linear trajectories.
    a = np.stack([native[k][0] for k in keys])
    b = np.stack([optimized[k][0] for k in keys])
    r = Rotation.from_matrix(a[:, :3, :3] @ b[:, :3, :3].transpose(0, 2, 1)).mean().as_matrix()
    x = b[:, :3, 3] @ r.T
    y = a[:, :3, 3]
    u = x - x.mean(0)
    scale = float(np.sum(u * (y - y.mean(0))) / np.sum(u * u))
    if scale <= 0:
        raise ValueError("Nonpositive similarity scale")
    offset = np.median(y - scale * x, axis=0)
    residual = np.linalg.norm(y - (scale * x + offset), axis=1) * 1000
    alignment = {
        "rotation": r.tolist(),
        "scale": scale,
        "translation": offset.tolist(),
        "median_mm": float(np.median(residual)),
        "p95_mm": float(np.percentile(residual, 95)),
    }
    return alignment


def capture(entries):
    original = cameras(entries["transformations.json"])
    joint = cameras(entries["transformations_colmap.json"])
    keys = sorted(original.keys() & entries["rgb"] & entries["depth"].keys())
    common = sorted(set(keys) & joint.keys())

    def depth(k):
        with Image.open(io.BytesIO(entries["depth"][k])) as image:
            return np.asarray(image, dtype=float) / 1000

    tests = []
    for i in np.linspace(0, len(keys) - 3, 24, dtype=int):
        a, b = keys[i], keys[i + 2]
        pa, ka = original[a]
        pb, kb = original[b]
        tests.append(reprojection(depth(a), depth(b), ka, kb, pa, pb))
    return dict(
        rgb=len(entries["rgb"]),
        depth=len(entries["depth"]),
        poses=len(original),
        native_matched=len(keys),
        with_global_pose=len(common),
        alignment=register(original, joint, common),
        **summarize(tests),
    )


def audit(path):
    tracks = defaultdict(lambda: {"rgb": set(), "depth": {}})
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            p = Path(member.name)
            parts = p.parts
            if "iphone" not in parts:
                continue
            track = parts[parts.index("iphone") + 1]
            if track not in ("long_capture", "short_capture"):
                continue
            entries = tracks[track]
            if p.name in ("transformations.json", "transformations_colmap.json"):
                entries[p.name] = json.loads(archive.extractfile(member).read())
            elif p.parent.name == "images" and p.suffix == ".jpg":
                entries["rgb"].add(p.stem)
            elif p.parent.name == "depth" and p.suffix == ".png":
                entries["depth"][p.stem] = archive.extractfile(member).read()
    return {k: capture(tracks[k]) for k in ("long_capture", "short_capture")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for path in sorted(args.folder.glob("*_iphone.tar.gz")):
        if not path.with_name(path.name + ".verified").exists():
            continue
        scene = path.name.removesuffix("_iphone.tar.gz")
        output = args.folder / f"{scene}.audit.json"
        if not output.exists():
            report = audit(path)
            output.write_text(json.dumps(report, indent=2, allow_nan=False))
        record = json.loads(output.read_text())
        print(
            scene,
            [
                (
                    k,
                    r["native_matched"],
                    round(r["median_pair_mm"], 2),
                    round(r["alignment"]["median_mm"], 2),
                )
                for k, r in record.items()
            ],
            flush=True,
        )
