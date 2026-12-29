"""Depth-only control. Use the registered camera grid and score the saved PLY separately."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from checkpoint import atomic_json, digest
from fit.scene_io import B4
from genrecon import measure


def observation(scan, frame, hashes):
    camera = scan / f"frame_{frame:05}.json"
    depth = scan / f"depth_{frame:05}.png"
    confidence = scan / f"conf_{frame:05}.png"
    for path in (camera, depth, confidence):
        if digest(path) != hashes[path.name]:
            raise ValueError(f"Changed input {path.name}")
    data = json.loads(camera.read_text())
    k = np.asarray(data["intrinsics"], float).reshape(3, 3)
    k[:2] /= 7.5
    pose = np.asarray(data["cameraPoseARFrame"], float).reshape(4, 4)
    pose[3] = [0, 0, 0, 1]
    # Open3D takes a world-to-camera transform with forward +Z. The evaluator uses Z-up.
    extrinsic = np.linalg.inv(B4 @ pose @ np.diag([1, -1, -1, 1]))
    if not np.isfinite(extrinsic).all() or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("Invalid camera")
    with Image.open(depth) as image, Image.open(confidence) as mask:
        z, conf = np.asarray(image), np.asarray(mask)
        if z.shape != (192, 256) or conf.shape != z.shape:
            raise ValueError("Expected registered depth and confidence")
        valid = (z > 100) & (z < 5000) & (conf >= 2)
        return k, extrinsic, np.where(valid, z, 0).astype(np.uint16)


def fuse(scan, manifest, mesh):
    import open3d as o3d

    train = manifest["model_frames"]
    held = manifest["review_frames"]
    if not train or not held or len(set(train + held)) != len(train + held):
        raise ValueError("Missing, duplicate or overlapping frames")
    integration = o3d.pipelines.integration
    volume = integration.ScalableTSDFVolume(
        voxel_length=0.02, sdf_trunc=0.08, depth_sampling_stride=1,
        color_type=integration.TSDFVolumeColorType.NoColor,
    )
    # Open3D's RGBD interface requires a color plane even for NoColor.
    gray = o3d.geometry.Image(np.zeros((192, 256), np.uint8))
    valid_samples = 0
    for frame in train:
        k, pose, z = observation(scan, frame, manifest["frame_files"][str(frame)])
        valid_samples += int(np.count_nonzero(z))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            gray, o3d.geometry.Image(z), depth_scale=1000, depth_trunc=5.0,
            convert_rgb_to_intensity=False,
        )
        intrinsics = o3d.camera.PinholeCameraIntrinsic(256, 192, k[0, 0], k[1, 1], k[0, 2], k[1, 2])
        volume.integrate(rgbd, intrinsics, pose)
    surface = volume.extract_triangle_mesh()
    if surface.is_empty() or not len(surface.triangles) or not o3d.io.write_triangle_mesh(str(mesh), surface):
        raise ValueError("No TSDF surface could be saved")
    return dict(open3d=o3d.__version__, numpy=version("numpy"), samples=valid_samples,
                voxel_m=0.02, truncation_m=0.08, frames=train)


def run(scan, expected, out):
    split = scan / "input-split.json"
    if digest(split) != expected:
        raise ValueError("Changed split")
    manifest = json.loads(split.read_text())
    mesh = out / "surface.ply"
    receipt = out / "fusion.json"
    scores = out / "evaluation"
    if not out.exists():
        out.mkdir(parents=True)
        start = time.time()
        settings = fuse(scan, manifest, mesh)
        atomic_json(receipt, dict(settings, start=start, seconds=time.time() - start,
                                  mesh=digest(mesh), manifest=expected, code=digest(__file__)))
    record = json.loads(receipt.read_text())
    if (record["mesh"], record["manifest"], record["code"]) != (digest(mesh), expected, digest(__file__)):
        raise ValueError("Changed surface, split or fusion program")
    if not scores.exists():
        measure(scan, split, scores, mesh)
    result = json.loads((scores / "mesh-metrics.json").read_text())
    if (result["mesh"] != record["mesh"] or result["split"] != expected
            or result["depth"] != digest(scores / "held.npz")
            or set(result["held"]) != set(map(str, manifest["review_frames"]))):
        raise ValueError("Wrong held evaluation")
    print(out.name, record["mesh"], len(result["held"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scan", type=Path)
    parser.add_argument("manifest_sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.scan, args.manifest_sha256, args.output)
