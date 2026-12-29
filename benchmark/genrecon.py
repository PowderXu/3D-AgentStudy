"""Export verified RGB-D training measurements in GenRecon's iPhone input convention."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runner"))
from checkpoint import atomic_json, digest


def project_depth(vertices, faces, projection, depth, renderer):
    vertices = np.ascontiguousarray(vertices, np.float64)
    faces = np.ascontiguousarray(faces, np.int32)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not np.isfinite(vertices).all()
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("Invalid triangles or vertices")
    renderer.layers(
        len(vertices),
        vertices.ctypes.data,
        len(faces),
        faces.ctypes.data,
        len(projection),
        projection.ctypes.data,
        depth.ctypes.data,
    )


def measure(scan, split, out, model):
    """The upstream iPhone mode writes mesh.ply in the input point cloud's Z-up frame."""
    from plyfile import PlyData

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runner/fit"))
    from depth_fit import compile_renderer
    from scene_io import B4

    manifest = json.loads(split.read_text())
    frames = manifest["review_frames"]
    if not frames or set(frames) & set(manifest["model_frames"]):
        raise ValueError("Invalid evaluation cameras")
    matrices = []
    for i in frames:
        for file, sha in manifest["frame_files"][str(i)].items():
            if digest(scan / file) != sha:
                raise ValueError("Different capture")
        data = json.loads((scan / f"frame_{i:05}.json").read_text())
        k = np.asarray(data["intrinsics"]).reshape(3, 3)
        k[:2] /= 7.5
        pose = np.asarray(data["cameraPoseARFrame"]).reshape(4, 4)
        pose[3] = [0, 0, 0, 1]
        matrices.append(k @ np.linalg.inv(B4 @ pose @ np.diag([1, -1, -1, 1]))[:3])
    projections = np.ascontiguousarray(matrices, np.float64)
    if projections.shape != (len(frames), 3, 4) or not np.isfinite(projections).all():
        raise ValueError("Invalid projection")
    ply = PlyData.read(str(model), known_list_len={"face": {"vertex_indices": 3}})
    vertices = np.column_stack([ply["vertex"][k] for k in ("x", "y", "z")])
    faces = ply["face"]["vertex_indices"]
    depth = np.full((len(frames), 192, 256), np.inf, np.float32)
    project_depth(vertices, faces, projections, depth, compile_renderer())
    out.mkdir(parents=True, exist_ok=False)
    scores = {}
    for i, z in zip(frames, depth):
        sensor = np.asarray(Image.open(scan / f"depth_{i:05}.png"), float)
        conf = np.asarray(Image.open(scan / f"conf_{i:05}.png"))
        valid = (sensor > 100) & (sensor < 5000) & (conf >= 2)
        hit = valid & (z < 15)
        err = np.abs(np.floor(z * 1000) - sensor)
        scores[str(i)] = dict(
            valid=int(valid.sum()),
            hits=int(hit.sum()),
            within_50mm=float((hit & (err <= 50)).sum() / valid.sum()) if valid.any() else None,
            median_hit_mm=float(np.median(err[hit])) if hit.any() else None,
        )
    np.savez_compressed(out / "held.npz", frames=frames, depth_m=depth)
    info = dict(
        split=digest(split),
        mesh=digest(model),
        vertices=len(vertices),
        triangles=len(faces),
        held=scores,
        depth=digest(out / "held.npz"),
    )
    atomic_json(out / "mesh-metrics.json", info)
    print(json.dumps(info), flush=True)


def convert(scan, split, out):
    manifest = json.loads(split.read_text())
    train = manifest["model_frames"]
    if len(set(train)) != len(train) or set(train) & set(manifest["review_frames"]):
        raise ValueError("Bad training split")
    out.mkdir(parents=True, exist_ok=False)
    rgb, sparse = out / "rgb", out / "colmap"
    rgb.mkdir()
    sparse.mkdir()
    # ARKit +Y up to +Z up. Turn the camera 90 degrees with the RGB and depth grids.
    basis = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    cw = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    cameras, images = [], []
    n = 0
    with (sparse / "points3D.txt").open("w") as points:
        for idx, frame in enumerate(train, 1):
            names = [
                f"frame_{frame:05}.jpg",
                f"frame_{frame:05}.json",
                f"depth_{frame:05}.png",
                f"conf_{frame:05}.png",
            ]
            for name in names:
                if digest(scan / name) != manifest["frame_files"][str(frame)][name]:
                    raise ValueError(name)
            data = json.loads((scan / names[1]).read_text())
            m = np.array(data["cameraPoseARFrame"]).reshape(4, 4)
            k = np.array(data["intrinsics"]).reshape(3, 3)
            r = (basis @ m[:3, :3] @ np.diag([1, -1, -1]) @ cw).T
            t = -r @ (basis @ m[:3, 3])
            quat = Rotation.from_matrix(r).as_quat()[[3, 0, 1, 2]]
            image = Image.open(scan / names[0]).convert("RGB").transpose(Image.Transpose.ROTATE_270)
            if image.size != (1440, 1920):
                raise ValueError("Unexpected image grid")
            path = rgb / f"{idx:05}.png"
            image.save(path)
            fx, fy, cx, cy = k[1, 1], k[0, 0], 1439 - k[1, 2], k[0, 2]
            cameras.append(f"{idx} PINHOLE 1440 1920 {fx} {fy} {cx} {cy}")
            extrinsic = " ".join(map(str, np.r_[quat, t]))
            images.append(f"{idx} {extrinsic} {idx} {path.name}\n")
            z = np.asarray(Image.open(scan / names[2]), float) / 1000
            confidence = np.asarray(Image.open(scan / names[3]))
            v, u = np.nonzero((z > 0.1) & (z < 5) & (confidence >= 2))
            # Subsample every third valid depth sample. Retain measured positions only.
            v, u = v[::3], u[::3]
            x, y = 1439 - 7.5 * v, 7.5 * u
            cam = np.column_stack(((x - cx) / fx, (y - cy) / fy, np.ones(len(x)))) * z[v, u, None]
            world = (cam - t) @ r
            colors = np.asarray(image)[y.astype(int), x.astype(int)]
            for p, c in zip(world, colors):
                n += 1
                # Direct metric samples have no estimated SfM feature tracks.
                points.write(f"{n} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {c[0]} {c[1]} {c[2]} 0\n")
    (sparse / "cameras.txt").write_text("\n".join(cameras) + "\n")
    (sparse / "images.txt").write_text("\n".join(images) + "\n")
    report = dict(
        input_split=digest(split),
        frames=train,
        points=n,
        source="Registered 1-in-3 valid RGB-D samples. No triangulated points or SfM tracks.",
    )
    atomic_json(out / "measurements.json", report)
    print("frames", len(train), "points", n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scan", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--measure-ply", type=Path)
    args = parser.parse_args()
    if args.measure_ply:
        measure(args.scan, args.split, args.output, args.measure_ply)
    else:
        convert(args.scan, args.split, args.output)
