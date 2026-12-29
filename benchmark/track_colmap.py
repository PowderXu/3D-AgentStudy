"""Estimate a metric trajectory from MuSHRoom modeling observations alone. CPU only."""

import argparse
import json
from pathlib import Path
import shutil
import tarfile
import time

import numpy as np
from PIL import Image
import pycolmap as pc

from prepare_arkit import atomic_json, digest


def frame_name(stem):
    # COLMAP uses filename order for sequential pairs. Kinect writes 1, 10, 100, ... .
    return stem.zfill(6) if stem.isdigit() else stem


def sensor_files(folder):
    return {
        str(p.relative_to(folder)): digest(p)
        for part in ("images", "depth")
        for p in sorted((folder / part).iterdir())
    }


def frozen_map(folder, name):
    model = folder / "sparse" / name
    files = {p.name: digest(p) for p in sorted(model.iterdir()) if p.is_file()}
    return dict(model=name, files=files, database=digest(folder / "pairs.db"))


def verify_map(folder, record):
    pin = record["mapping"]
    if pin != frozen_map(folder, pin["model"]):
        raise ValueError("Changed sparse model or feature database")
    lock = json.loads((folder / "input.json").read_text())
    if lock["sensors"] != sensor_files(folder):
        raise ValueError("Training images or depth changed")
    return folder / "sparse" / pin["model"]


def extract(source, out):
    # Drop all camera extrinsics. Even the first camera must be independently estimated.
    if (
        digest(source)
        != json.loads(source.with_name(source.name + ".verified").read_text())["sha256"]
    ):
        raise ValueError("Input archive changed")
    (out / "images").mkdir(parents=True)
    (out / "depth").mkdir()
    k = {}
    with tarfile.open(source, "r|gz") as stream:
        for item in stream:
            p = Path(item.name)
            if not item.isfile() or "long_capture" not in p.parts or p.name.startswith("."):
                continue
            if p.name == "transformations.json":
                raw = json.load(stream.extractfile(item))
                for row in raw["frames"]:
                    k[frame_name(Path(row["file_path"]).stem)] = [
                        row.get(n, raw.get(n)) for n in ("fl_x", "fl_y", "cx", "cy")
                    ]
            elif p.parent.name in ("images", "depth") and p.suffix in (".jpg", ".png"):
                name = frame_name(p.stem) + p.suffix
                (out / p.parent.name / name).write_bytes(stream.extractfile(item).read())
    files = sorted(
        p.name
        for p in (out / "images").iterdir()
        if p.suffix in (".jpg", ".png")
        and p.stem in k
        and (out / "depth" / (p.stem + ".png")).is_file()
    )
    if len(files) < 56:
        raise ValueError("Too few synchronized training observations")
    atomic_json(out / "cameras.json", {n: k[Path(n).stem] for n in files})


def map_sequence(out):
    calibration = json.loads((out / "cameras.json").read_text())
    db = out / "pairs.db"
    reader = pc.ImageReaderOptions(camera_model="PINHOLE")
    features = pc.FeatureExtractionOptions(num_threads=2)
    features.sift.max_num_features = 3500
    pc.extract_features(
        db,
        out / "images",
        image_names=list(calibration),
        camera_mode=pc.CameraMode.PER_IMAGE,
        reader_options=reader,
        extraction_options=features,
        device=pc.Device.cpu,
    )
    with pc.Database.open(db) as connection:
        cameras = set()
        for image in connection.read_all_images():
            cam = connection.read_camera(image.camera_id)
            if cam.camera_id in cameras:
                raise ValueError("Training frames unexpectedly share a camera")
            cameras.add(cam.camera_id)
            cam.params = np.asarray(calibration[image.name], dtype=float)
            cam.has_prior_focal_length = True
            connection.update_camera(cam)
    pc.match_sequential(
        db,
        matching_options=pc.FeatureMatchingOptions(num_threads=2),
        pairing_options=pc.SequentialPairingOptions(
            overlap=9, quadratic_overlap=True, num_threads=2
        ),
        device=pc.Device.cpu,
    )
    opts = pc.IncrementalPipelineOptions(
        num_threads=2,
        random_seed=0,
        ba_refine_focal_length=False,
        ba_refine_extra_params=False,
        ba_refine_principal_point=False,
        max_num_models=3,
        max_runtime_seconds=1400,
    )
    sparse = out / "sparse"
    sparse.mkdir()
    pc.incremental_mapping(db, out / "images", sparse, options=opts)


def close_loops(db, out):
    """Propose nonlocal pairs from SIFT votes, then verify against the original keypoints."""
    import cv2

    cv2.setRNGSeed(0)
    cv2.setNumThreads(2)
    rng = np.random.default_rng(0)
    samples = []
    with pc.Database.open(db) as connection:
        images = sorted(connection.read_all_images(), key=lambda im: im.name)
        for im in images:
            desc = connection.read_descriptors(im.image_id).data
            samples.append(desc[rng.permutation(len(desc))[:800]].astype(np.float32))
    owner = np.repeat(np.arange(len(images)), [len(s) for s in samples])
    features = np.vstack(samples)
    index = cv2.flann_Index(features, dict(algorithm=1, trees=5))
    pairs = set()
    for i, query in enumerate(samples):
        if not len(query):
            continue
        nearest, _ = index.knnSearch(query[::3].copy(), 12, params=dict(checks=96))
        votes = owner[nearest]
        votes = votes[abs(votes - i) > 12]
        counts = np.bincount(votes, minlength=len(images))
        for j in np.argsort(-counts, kind="stable")[:10]:
            if counts[j]:
                pairs.add(tuple(sorted((images[i].name, images[j].name))))
    path = out / "loop-pairs.txt"
    path.write_text("".join(f"{a} {b}\n" for a, b in sorted(pairs)))
    pc.match_image_pairs(
        db,
        matching_options=pc.FeatureMatchingOptions(num_threads=2),
        pairing_options=pc.ImportedPairingOptions(match_list_path=path, block_size=128),
        device=pc.Device.cpu,
    )


def global_recovery(out, original, loops):
    """Try one global solve when incremental mapping fragmented the training trajectory."""
    previous = json.loads((original / "poses.json").read_text())
    lock = json.loads((original / "input.json").read_text())
    current = json.loads((out / "input.json").read_text())
    verify_map(original, previous)
    if (
        previous["registered"] >= 0.7 * previous["available"]
        or previous["input"] != digest(original / "input.json")
        or any(current[k] != lock[k] for k in ("source", "version", "intrinsics", "sensors"))
    ):
        raise ValueError("No matching fragmented trajectory")
    db = out / "pairs.db"
    shutil.copyfile(original / "pairs.db", db)
    input_hash = digest(db)
    if loops:
        close_loops(db, out)
    opts = pc.GlobalPipelineOptions(num_threads=2, random_seed=0)
    opts.mapper.global_positioning.use_gpu = False
    ba = opts.mapper.bundle_adjustment
    ba.refine_focal_length = False
    ba.refine_principal_point = False
    ba.refine_extra_params = False
    ba.ceres.use_gpu = False
    ba.ceres.solver_options.num_threads = 2
    (out / "sparse").mkdir()
    pc.global_mapping(db, out / "images", out / "sparse", options=opts)
    atomic_json(
        out / "recovery.json",
        dict(
            matches=input_hash,
            first=digest(original / "poses.json"),
            loop_pairs=digest(out / "loop-pairs.txt") if loops else None,
        ),
    )


def calibrate(model, out):
    intrinsics = json.loads((out / "cameras.json").read_text())
    poses = {}
    ratios = {}
    for image in model.images.values():
        if not np.allclose(image.camera.params, intrinsics[image.name], atol=1e-5, rtol=0):
            raise ValueError("Recovered intrinsics changed")
        w2c = np.eye(4)
        w2c[:3] = image.cam_from_world().matrix()
        key = Path(image.name).stem
        with Image.open(out / "depth" / (key + ".png")) as im:
            depth = np.asarray(im, dtype=float) / 1000
        samples = []
        for point in image.get_observation_points2D():
            u, v = np.floor(point.xy).astype(int)
            if 0 <= v < depth.shape[0] and 0 <= u < depth.shape[1] and 0.15 < depth[v, u] < 6:
                z = w2c[2, :3] @ model.points3D[point.point3D_id].xyz + w2c[2, 3]
                if z > 0:
                    samples.append(depth[v, u] / z)
        if len(samples) >= 20:
            ratios[key] = float(np.median(samples))
        poses[key] = np.linalg.inv(w2c)
    if len(ratios) < 56:
        raise ValueError("Too few depth-supported views")
    scales = np.array(list(ratios.values()))
    scale = np.median(scales)
    world = np.stack(list(poses.values()))
    # A level upright camera's right vector is horizontal, including when pitched.
    _, _, v = np.linalg.svd(world[:, :3, 0], full_matrices=False)
    up = v[-1]
    if np.median(world[:, :3, 1] @ up) > 0:
        up = -up
    right = world[0, :3, 0].copy()
    right -= up * (right @ up)
    right /= np.linalg.norm(right)
    change = np.stack([right, np.cross(up, right), up])
    center = world[0, :3, 3]
    result = {}
    for key, pose in poses.items():
        adjusted = np.eye(4)
        adjusted[:3, :3] = change @ pose[:3, :3]
        adjusted[:3, 3] = scale * (change @ (pose[:3, 3] - center))
        result[key] = adjusted.tolist()
    return dict(
        registered=len(poses),
        depth_supported=len(ratios),
        meters_per_unit=float(scale),
        p95_relative_scale_error=float(np.percentile(np.abs(scales / scale - 1), 95)),
        camera_to_world=result,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reuse-matches", type=Path)
    parser.add_argument("--loop-closures", action="store_true")
    args = parser.parse_args()
    if args.loop_closures and not args.reuse_matches:
        parser.error("Loop closure requires the original matching database")
    out = args.output
    if not out.exists():
        start = time.time()
        extract(args.source, out)
        atomic_json(
            out / "input.json",
            dict(
                source=digest(args.source),
                version=pc.__version__,
                start=start,
                intrinsics=digest(out / "cameras.json"),
                sensors=sensor_files(out),
                loops=args.loop_closures,
                recovery=digest(args.reuse_matches / "poses.json") if args.reuse_matches else None,
            ),
        )
    lock = json.loads((out / "input.json").read_text())
    if (
        lock["source"] != digest(args.source)
        or lock["intrinsics"] != digest(out / "cameras.json")
        or lock["sensors"] != sensor_files(out)
        or pc.__version__ != lock["version"]
        or lock.get("loops", False) != args.loop_closures
        or lock.get("recovery")
        != (digest(args.reuse_matches / "poses.json") if args.reuse_matches else None)
    ):
        raise ValueError("Changed capture or estimator")
    if not (out / "mapped.json").exists():
        if (out / "pairs.db").exists():
            raise RuntimeError("Uncommitted mapping. Inspect the database first.")
        if args.reuse_matches:
            global_recovery(out, args.reuse_matches, args.loop_closures)
        else:
            map_sequence(out)
        candidates = sorted(
            p.name for p in (out / "sparse").iterdir() if (p / "images.bin").exists()
        )
        if not candidates:
            raise ValueError("No connected component")
        best = max(candidates, key=lambda p: pc.Reconstruction(out / "sparse" / p).num_reg_images())
        atomic_json(out / "mapped.json", frozen_map(out, best))
    if (out / "poses.json").exists():
        raise ValueError("This model is already frozen")
    mapping = json.loads((out / "mapped.json").read_text())
    model = verify_map(out, {"mapping": mapping})
    result = calibrate(pc.Reconstruction(model), out)
    result.update(
        mapping=mapping,
        available=len(json.loads((out / "cameras.json").read_text())),
        end=time.time(),
        input=digest(out / "input.json"),
    )
    atomic_json(out / "poses.json", result)
    result.pop("camera_to_world")
    print(result, flush=True)


if __name__ == "__main__":
    main()
