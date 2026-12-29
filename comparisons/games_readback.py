"""Check a sealed Pi3X handoff using the pinned GAMES reader in a separate CPU process."""

import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scene_parsing import prepare_observations

from checkpoint import digest
from cohort import registered_rooms
import pi3x_run
import pi3x_scene

READER = "52b4af8f8759bff1bb16ad3f03fa41b37781ae882cd73b8f686902c16a207ac5"
SCOPE = "2a60c3c0495278eeed61b9311c6ce79ae81150e0a64a47f0359edbbcae8923fa"


def check_room(name, meta):
    guard = Path(__file__).resolve().parents[1] / "amendments/lr6/lr6.guard"
    if digest(guard) != SCOPE:
        raise ValueError("Changed six-room scope")
    order = json.loads(guard.read_text())["allowed"]
    rooms = {f"capture-{i:02}": key.removeprefix("lr-") for i, key in enumerate(order)}
    room = rooms.get(name)
    if not room or meta.get("room") != room or meta["manifest"] != registered_rooms()["rooms"][room]["manifest"]:
        raise ValueError("Camera receipt belongs to another room or split")


def load_package(root, names, meta):
    """Check the files exposed to the GAMES reader, including its relative paths."""
    package = json.loads((root / "pi3/manifest.json").read_text())
    if (package["input_images"] != "../dslr/resized_undistorted_images"
            or package["point_cloud"]["path"] != "result.ply"
            or package["point_cloud"]["coordinate_frame"] != "Pi3X model world"
            or package["cameras"]["path"] != "cameras.npz"):
        raise ValueError("Unexpected GAMES package layout")
    required = {
        "dslr/train_test_lists.json", "dslr/nerfstudio/transforms_undistorted.json",
        "pi3/manifest.json", "pi3/cameras.npz", "pi3/result.ply",
    }
    required.update("dslr/resized_undistorted_images/" + name for name in names)
    paths = list(root.rglob("*"))
    if (root.is_symlink() or any(p.is_symlink() for p in paths)
            or {str(p.relative_to(root)) for p in paths if not p.is_dir()} != required):
        raise ValueError("Unexpected or missing input files")
    if (digest(root / "dslr/train_test_lists.json") != meta["split"]
            or digest(root / "dslr/nerfstudio/transforms_undistorted.json") != meta["transforms"]):
        raise ValueError("Changed DSLR calibration or split")

    return prepare_observations.ScanNetPPScene.load(root)


def verify_views(loaded, meta, names, poses, k):
    # GAMES permits partial camera sets. Our study requires every registered modeling view.
    root = loaded.root
    with np.load(root / "pi3/cameras.npz", allow_pickle=False) as archive:
        if (archive["image_names"].tolist() != names
                or not np.array_equal(archive["input_c2w"], poses)
                or not np.array_equal(archive["prediction_to_dataset"], loaded.cloud_to_scene)):
            raise ValueError("Incomplete or changed conditioning cameras")
    for view, name, pose, camera in zip(loaded.select_views(), names, poses, k, strict=True):
        intrinsic = camera.copy()
        # GAMES indexes the first pixel at (0, 0), Pi3X at (0.5, 0.5).
        intrinsic[:2, 2] -= 0.5
        if (view.name != name or view.rgb_sha256 != meta["photos"][name]
                or not np.allclose(view.camera_to_scene, pose, rtol=0, atol=2e-5)
                or not np.allclose(view.intrinsics, intrinsic, rtol=0, atol=1e-6)):
            raise ValueError(f"Wrong photograph or calibration for {name}")


def verify_observations(loaded, folder):
    """Match the actual projection run even when GAMES saw different mount paths."""
    observations = json.loads((folder / "manifest.json").read_text())
    base = Path(observations["request"]["scene"])
    views = loaded.select_views()
    sources = dict(loaded.source_sha256)
    sources.update((v.rgb_path, v.rgb_sha256) for v in views)
    expected = {str(base / path.relative_to(loaded.root)): sha for path, sha in sources.items()}
    if (not base.is_absolute() or base.name != loaded.root.name
            or observations["scene_id"] != base.name or observations["status"] != "complete"
            or observations["inputs"]["observation_split"] != "train"
            or observations["inputs"]["source_sha256"] != expected
            or observations["frame_count"] != len(views)):
        raise ValueError("Unexpected GAMES observation inputs")
    config = observations["configuration"]
    if (config["source_to_world"] != loaded.cloud_to_scene.tolist()
            or observations["input_point_count"] != loaded.point_count
            or config["depth_unit"] != "millimeter" or config["point_sampling"] is not False
            or config["hole_filling"] is not False):
        raise ValueError("Different cloud or depth projection")
    for view, frame in zip(views, observations["frames"], strict=True):
        record = view.boxer_record()
        record["image"] = str(base / view.rgb_path.relative_to(loaded.root))
        if any(frame[key] != value for key, value in record.items()):
            raise ValueError(f"Changed projection camera for {view.name}")
        depth = folder / "depth" / view.name
        if (frame["depth"] != "depth/" + view.name or frame["png_readback_passed"] is not True
                or depth.resolve() != folder.resolve() / "depth" / view.name
                or digest(depth) != frame["sha256"]):
            raise ValueError(f"Changed projected depth for {view.name}")


def verify_package(scene, receipt, output, geometry_sha, *, observations=None):
    if digest(prepare_observations.__file__) != READER:
        raise ValueError("Unexpected GAMES camera reader")
    summary = output / "geometry.json"
    start = output / "start.json"
    prediction = output / "predicted_c2w.npy"
    root = output / scene.name
    if digest(summary) != geometry_sha:
        raise ValueError("Changed geometry receipt")
    record = json.loads(summary.read_text())
    expected = dict(inputs=receipt, source=pi3x_scene.SOURCE, code=digest(pi3x_scene.__file__))
    if (record["weights"] != pi3x_scene.WEIGHT or digest(start) != record["start"]
            or json.loads(start.read_text()) != expected or digest(prediction) != record["prediction"]
            or digest(root / "pi3/manifest.json") != record["manifest"]):
        raise ValueError("Different Pi3X source, input or output")

    _, names, poses, k = pi3x_scene.inputs(scene, receipt)
    meta = json.loads(scene.with_suffix(".json").read_text())
    check_room(scene.name, meta)
    loaded = load_package(root, names, meta)
    verify_views(loaded, meta, names, poses, k)
    if observations is not None:
        verify_observations(loaded, observations)
    transform, stats = pi3x_scene.alignment(poses, np.load(prediction, allow_pickle=False))
    # The reader must load the exact archived matrix. A separate SciPy fit can differ
    # across builds. Compare its residuals in their own units (1 micrometre, 1e-5 deg).
    if not np.allclose(transform, loaded.cloud_to_scene, rtol=0, atol=1e-6):
        raise ValueError("Cloud transform disagrees with predicted poses")
    tolerances = {"median_mm": 1e-3, "p95_mm": 1e-3, "p95_degrees": 1e-5}
    for key, value in stats.items():
        saved = record["alignment"][key]
        if np.shape(saved) != np.shape(value) or not np.allclose(saved, value, rtol=0, atol=tolerances.get(key, 1e-6)):
            raise ValueError(f"Changed alignment statistic: {key}")
    points = PlyData.read(str(loaded.point_cloud), mmap="r")["vertex"].data
    if not len(points) or len(points) != loaded.point_count:
        raise ValueError("Wrong PLY vertex count")
    if (not all(np.isfinite(points[key]).all() for key in "xyz")
            or not all(points[key].dtype == np.uint8 for key in ("red", "green", "blue"))):
        raise ValueError("Expected finite colored points")
    return dict(scene=scene.name, room=meta["room"], manifest=meta["manifest"], reader=READER,
                views=len(names), points=len(points), alignment=stats,
                geometry=geometry_sha, cameras=receipt)


def verify(scene, receipt, output, inference_sha, *, observations=None):
    item = pi3x_run.verify_inference(scene, receipt, output, inference_sha)
    result = verify_package(scene, receipt, output, item["geometry"], observations=observations)
    return dict(result, inference=inference_sha, seconds=item["seconds"],
                instance_estimate_usd=item["instance_estimate_usd"], sampled_peak_mib=item["sampled_peak_mib"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", type=Path)
    parser.add_argument("camera_receipt_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("inference_sha256")
    args = parser.parse_args()
    result = verify(args.scene, args.camera_receipt_sha256, args.output, args.inference_sha256)
    print(json.dumps(result, indent=2, allow_nan=False))
