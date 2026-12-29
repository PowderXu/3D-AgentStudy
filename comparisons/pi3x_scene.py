"""Turn one verified GAMES camera set into a Pi3X cloud. The default is a CPU input check."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from checkpoint import atomic_json, digest, valid_index
from mushroom import register

WEIGHT = "69972d6e1c4492cb4d737a84fe940e357087d81c52f5c9b7c160b49c1f41669a"
SOURCE = "328d4acc5f135c8cc1b68feabb95d96149836562c022b470b9d9d52037476f7c"
CALIBRATION = "1e0f9dd7094ecead36584a2bc0e246a878741f7013fb19413272c11ea49a1980"
CAMERAS = "df3a40cc1f73f6e3409bdefbf977d4a38b5e0c8818a2d65f89c6c91a755f57d3"


def inputs(scene, receipt_sha):
    receipt = scene.with_suffix(".json")
    if digest(receipt) != receipt_sha:
        raise ValueError("Unexpected GAMES camera receipt")
    meta = json.loads(receipt.read_text())
    if meta.get("calibration") != CALIBRATION or meta.get("code") != CAMERAS:
        raise ValueError("Require the corrected, pixel-center calibrated GAMES inputs")
    dslr = scene / "dslr"
    photos = dslr / "resized_undistorted_images"
    transforms = dslr / "nerfstudio/transforms_undistorted.json"
    split = dslr / "train_test_lists.json"
    archive = scene / "conditioning.npz"
    if (digest(split) != meta["split"] or digest(transforms) != meta["transforms"]
            or digest(archive) != meta["cameras"] or not valid_index(photos, meta["photos"])):
        raise ValueError("Camera or observation changed")
    frames = json.loads(transforms.read_text())["frames"]
    with np.load(archive, allow_pickle=False) as saved:
        names = saved["image_names"].tolist()
        poses = saved["input_c2w"]
    if (not names or names != sorted(p.name for p in photos.iterdir())
            or names != [f["file_path"] for f in frames]
            or json.loads(split.read_text()) != dict(train=names, test=[])):
        raise ValueError("The loader would see a different frame set or order")
    # Boxer uses integer centers. Pi3X get_pixel() starts at (0.5, 0.5).
    k = np.array([[[f["fl_x"], 0, f["cx"] + 0.5], [0, f["fl_y"], f["cy"] + 0.5],
                   [0, 0, 1]] for f in frames])
    return photos, names, poses, k


def copy_observations(scene, receipt_sha, destination):
    """Make the manifest portable. Only the verified DSLR files go into the scene."""
    receipt = scene.with_suffix(".json")
    if digest(receipt) != receipt_sha:
        raise ValueError("Camera receipt changed during prediction")
    meta = json.loads(receipt.read_text())
    files = {
        "train_test_lists.json": meta["split"],
        "nerfstudio/transforms_undistorted.json": meta["transforms"],
    }
    files.update({f"resized_undistorted_images/{k}": v for k, v in meta["photos"].items()})
    for name in files:
        path = destination / name
        path.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(scene / "dslr" / name, path)
    if not valid_index(destination, files):
        raise ValueError("Copied observations differ from the frozen camera inputs")


def alignment(target, prediction):
    """Use only the conditioning cameras to map Pi3X world to dataset world."""
    n = len(target)
    for poses in (target, prediction):
        if n < 2 or poses.shape != (n, 4, 4) or not np.isfinite(poses).all():
            raise ValueError("Invalid camera array")
        axes = poses[:, :3, :3]
        if (not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5)
                or not np.allclose(axes.transpose(0, 2, 1) @ axes, np.eye(3), atol=2e-4)
                or np.any(np.linalg.det(axes) <= 0)):
            raise ValueError("Expected rigid camera poses")
        if np.linalg.norm(np.ptp(poses[:, :3, 3], axis=0)) < 1e-6:
            raise ValueError("No camera baseline for scale")
    native = {i: (p,) for i, p in enumerate(target)}
    model = {i: (p,) for i, p in enumerate(prediction)}
    fit = register(native, model, range(n))
    rotation = np.array(fit["rotation"])
    transform = np.eye(4)
    transform[:3, :3] = fit["scale"] * rotation
    transform[:3, 3] = fit["translation"]
    difference = target[:, :3, :3].transpose(0, 2, 1) @ rotation @ prediction[:, :3, :3]
    angles = np.degrees(Rotation.from_matrix(difference).magnitude())
    fit["p95_degrees"] = float(np.percentile(angles, 95))
    return transform, fit


def load_views(photos, poses, intrinsics):
    from pi3.utils.basic import load_multimodal_data

    images, conditions = load_multimodal_data(
        str(photos), dict(poses=poses, intrinsics=intrinsics), interval=1, device="cpu", verbose=False
    )
    h, w = images.shape[-2:]
    expected = np.diag([w / 1440, h / 1920, 1]) @ intrinsics
    if (tuple(images.shape[:3]) != (1, len(poses), 3) or conditions.get("depths") is not None
            or not np.allclose(conditions["poses"][0].numpy(), poses, atol=1e-5)
            or not np.allclose(conditions["intrinsics"][0].numpy(), expected, atol=1e-4)):
        raise ValueError("The official loader changed the conditioning inputs")
    return images, conditions


def write_cloud(path, xyz, rgb):
    """Write Pi3X's binary PLY layout without allocating a Python tuple per point."""
    from plyfile import PlyData, PlyElement

    if xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape or not len(xyz):
        raise ValueError("Expected one RGB triple per point")
    if not (np.isfinite(xyz).all() and rgb.min() >= 0 and rgb.max() <= 1):
        raise ValueError("Invalid cloud coordinates or normalized colors")
    fields = [(k, "f4") for k in ("x", "y", "z", "nx", "ny", "nz")]
    fields += [(k, "u1") for k in ("red", "green", "blue")]
    vertices = np.zeros(len(xyz), dtype=fields)
    for i, (axis, channel) in enumerate(zip("xyz", ("red", "green", "blue"))):
        vertices[axis] = xyz[:, i]
        vertices[channel] = rgb[:, i] * 255
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(path))


def predict(weights, images, conditions, out):
    import torch
    from pi3.models.pi3x import Pi3X
    from pi3.utils.geometry import depth_normal_edge
    from safetensors.torch import load_file

    if not torch.cuda.is_available() or digest(weights) != WEIGHT:
        raise ValueError("Require CUDA and the verified offline checkpoint")
    torch.manual_seed(0)
    model = Pi3X(use_multimodal=True).eval()
    model.load_state_dict(load_file(str(weights)), strict=True)
    model = model.cuda()
    inputs = {k: v.cuda() for k, v in conditions.items() if v is not None}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        result = model(imgs=images.cuda(), **inputs)
    poses = result["camera_poses"][0].double().cpu().numpy()
    valid = result["conf"][..., 0].sigmoid() > 0.1
    mask = (valid & ~depth_normal_edge(result["local_points"], rtol=0.03, mask=valid))[0]
    points = result["points"][0][mask].float().cpu().numpy()
    colors = images[0].permute(0, 2, 3, 1)[mask.cpu()].numpy()
    write_cloud(out / "result.ply", points, colors)
    return poses, len(points), torch.cuda.max_memory_allocated()


def run(scene, receipt, bundle, output):
    start = time.monotonic()
    index = bundle / "source-index.json"
    source = bundle / "source"
    if digest(index) != SOURCE or not valid_index(source, json.loads(index.read_text())["files"]):
        raise ValueError("Different Pi3X sources")
    sys.path.insert(0, str(source.resolve()))
    photos, names, poses, k = inputs(scene, receipt)
    images, cond = load_views(photos, poses, k)
    print(scene.name, tuple(images.shape), "verified RGB, poses and intrinsics", flush=True)
    if output is None:
        return

    package = output / scene.name
    folder = package / "pi3"
    output.mkdir(parents=True, exist_ok=False)
    folder.mkdir(parents=True)
    atomic_json(output / "start.json", dict(inputs=receipt, source=SOURCE, code=digest(__file__)))
    predicted, count, peak = predict(bundle / "model.safetensors", images, cond, folder)
    np.save(output / "predicted_c2w.npy", predicted)
    transform, stats = alignment(poses, predicted)
    copy_observations(scene, receipt, package / "dslr")
    cameras = folder / "cameras.npz"
    np.savez(cameras, image_names=names, input_c2w=poses, prediction_to_dataset=transform)
    atomic_json(folder / "manifest.json", dict(
        scene=scene.name, input_images="../dslr/resized_undistorted_images",
        point_cloud=dict(path="result.ply", vertices=count, coordinate_frame="Pi3X model world",
                         sha256=digest(folder / "result.ply")),
        cameras=dict(path=cameras.name, convention="OpenCV camera-to-world", sha256=digest(cameras)),
    ))
    atomic_json(output / "geometry.json", dict(
        alignment=stats, weights=WEIGHT, seconds=time.monotonic() - start,
        torch_peak_bytes=peak, manifest=digest(folder / "manifest.json"),
        prediction=digest(output / "predicted_c2w.npy"), start=digest(output / "start.json"),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", type=Path)
    parser.add_argument("receipt_sha256")
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    run(args.scene, args.receipt_sha256, args.bundle, None)
