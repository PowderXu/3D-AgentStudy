"""Prepare isolated RGB-D evidence for an object, then reframe it as in Atrium V9."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from checkpoint import digest
from fit.scene_io import B


def eligible_objects(run):
    """Use the pre-generation decision, even if the first mesh batch failed."""
    job = run / "jobs/planner"
    receipt = json.loads((job / "receipt.json").read_text())
    path = job / "work/last.txt"
    if (not receipt["verified"] or not receipt["inputs_unchanged"] or receipt["tools"]
            or path.is_symlink() or digest(path) != receipt["sha"]["work/last.txt"]):
        raise ValueError("Unverified planning receipt")
    text = path.read_text().strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[1][:-3]
    plan = json.loads(text)
    return {str(i) for i in plan["trellis"] + plan.get("occluded", [])}


def bind_operations(folder, operations):
    """Seal the local API results and modeling evidence together without copying RGB-D."""
    proposals = json.loads((folder / "provenance.json").read_text())["candidates"]
    packets = {}
    for key, directory in operations.items():
        api = folder / directory
        packet = folder / (key + ".npz")
        with np.load(packet) as data:
            meta = json.loads(str(data["meta"]))
        frames = list(json.loads((api / "cameras.json").read_text())["contexts"])
        operation = (api / "operation.id").read_text().strip()
        if (meta["object_id"] != key or not operation or len(frames) < 2
                or not set(frames) <= set(meta["views"])
                or json.loads((api / "metadata.json").read_text())["state"] != "SUCCEEDED"):
            raise ValueError("Atlas operation does not match the modeling packet")
        for stem, entry in proposals.items():
            if stem.startswith(key + "-a"):
                image = api / f"novel{entry['view']}.jpg"
                if entry["operation"] != operation or digest(image) != entry["image"]:
                    raise ValueError("Crop is from a different operation")
        packets[key] = dict(packet=digest(packet), split=meta["split"], operation=operation,
                            frames=frames, request=digest(api / "request.json"),
                            attempt=json.loads((api / "attempt.json").read_text()))
    binding = dict(room=folder.name, archive=digest(folder / "atlas-input.tar.gz"), packets=packets)
    with (folder / "binding.json").open("x") as f:
        json.dump(binding, f, indent=2)


def pack(run, key, out):
    """Run on the study host. Retain only foreground pixels at valid measured depth."""
    work = run / "jobs/room/work"
    inputs = json.loads((work.parent / "input.json").read_text())

    def verified(name):
        path = work / name
        if path.is_symlink() or digest(path) != inputs[name]:
            raise ValueError(f"Changed editor input {name}")
        return path

    split = json.loads((run / "split.json").read_text())
    train = set(split["model_frames"])
    cameras = json.loads(verified("cameras.json").read_text())
    if train & set(split["review_frames"]) or set(map(int, cameras)) != train:
        raise ValueError("Expected the modeling cameras only")
    graph = json.loads(verified("graph.json").read_text())
    if key not in graph or key not in eligible_objects(run):
        raise ValueError("No complex or occluded route")
    masks = json.loads(verified("observations.json").read_text())[key]["masks"]
    with np.load(verified("points.npz")) as clouds:
        points = clouds[key]
    if len(points) < 5:
        raise ValueError("No measured object extent")
    lo, hi = np.percentile(points, [2, 98], axis=0)
    center = (lo + hi) / 2
    span = np.linalg.norm(hi - lo) * 1.3
    if not np.isfinite(span) or span < 0.01:
        raise ValueError("Degenerate object extent")
    views = {}
    data = {}
    for name, mask in masks.items():
        i = int(name)
        if i not in train:
            raise ValueError("Unregistered view")
        if not mask["usable"]:
            continue
        pose = np.asarray(cameras[name]["c2w"])
        rotation = B @ pose[:3, :3]
        eye = B @ pose[:3, 3] - center
        k = np.asarray(cameras[name]["K"])
        alpha = np.rot90(cv2.imread(str(run / f"run/scan/{key}-{i}.png"), 0))
        photo = cv2.imread(str(verified(f"frame_{i:05}.jpg")))
        depth = cv2.imread(str(verified(f"depth_{i:05}.png")), -1)
        conf = cv2.imread(str(verified(f"conf_{i:05}.png")), -1)
        if alpha.shape != photo.shape[:2] or alpha.shape != (1440, 1920):
            raise ValueError("Mask is not in the photo frame")
        y, x = np.nonzero(alpha > 127)
        v, u = y * len(depth) // 1440, x * depth.shape[1] // 1920
        z = depth[v, u]
        rays = np.column_stack((x, y, np.ones_like(x))) @ np.linalg.inv(k).T
        xyz = (rays * (z[:, None] * 0.001)) @ rotation.T + eye
        good = (conf[v, u] > 0) & (z > 100) & (z < 5000) & (np.linalg.norm(xyz, axis=1) < span / 2)
        if good.sum() < 256:
            continue
        x, y = x[good], y[good]
        box = np.s_[y.min():y.max()+1, x.min():x.max()+1]
        masked = np.zeros_like(photo)
        masked[y, x] = photo[y, x]
        measured = np.zeros(alpha.shape, dtype=np.uint16)
        measured[y, x] = z[good]
        k[:2, 2] -= [x.min(), y.min()]
        views[name] = dict(eye=eye.tolist(), rotation=rotation.tolist(), K=k.tolist())
        data[name + "rgb"] = masked[box]
        data[name + "depth"] = measured[box]
    if len(views) < 2:
        raise ValueError("Need at least two supported modeling views")
    meta = dict(object_id=key, views=views, span=span, split=digest(run / "split.json"))
    with out.open("xb") as f:
        np.savez_compressed(f, meta=json.dumps(meta), **data)


def camera(eye, span):
    distance = np.linalg.norm(eye)
    if not np.isfinite(distance) or distance < 1e-6:
        raise ValueError("Degenerate camera")
    z = -eye / distance
    x = np.cross(z, [0, 0, 1])
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [0, 1, 0])
    x /= np.linalg.norm(x)
    basis = np.column_stack((x, np.cross(z, x), z))
    f = distance * 720 / span
    k = np.array([[f, 0, 480], [0, f, 360], [0, 0, 1]])
    pose = dict(position=eye.tolist(), quaternion=Rotation.from_matrix(basis).as_quat().tolist(),
                coordinateSystem="rdf")
    intr = dict(width=960, height=720, fx=f, fy=f, cx=480, cy=360)
    return dict(intrinsics=intr, extrinsics=pose), basis, k


def support_fraction(views, arrays):
    """Check foreground agreement in the common frame before sending any view."""
    clouds = {}
    for key, frame in views.items():
        depth = arrays[key + "depth"]
        y, x = np.nonzero(depth)
        # Sample the dense foreground rather than counting padded background pixels.
        y, x = y[::30], x[::30]
        rays = np.column_stack((x, y, np.ones_like(x))) @ np.linalg.inv(frame["K"]).T
        points = rays * (depth[y, x, None] * 0.001)
        clouds[key] = points @ np.asarray(frame["rotation"]).T + frame["eye"]
    result = {}
    for key, points in clouds.items():
        others = [v for k, v in clouds.items() if k != key]
        if not others or not len(points):
            result[key] = 0.0
            continue
        distances = cKDTree(np.vstack(others)).query(points, distance_upper_bound=0.06)[0]
        result[key] = float(np.isfinite(distances).mean())
    return result


def reframe(packet, folder, description):
    """Local preparation only. Keep the original room location and unrelated pixels private."""
    import OpenEXR

    folder.mkdir(parents=True)
    contexts, eyes, tiles = {}, [], []
    with np.load(packet) as arrays:
        meta = json.loads(str(arrays["meta"]))
        span = meta["span"]
        support = support_fraction(meta["views"], arrays)
        (folder / "support.json").write_text(json.dumps(support, indent=2))
        for key, frame in meta["views"].items():
            if support[key] < 0.5:
                continue
            eye = np.asarray(frame["eye"])
            cam, axes, k = camera(eye, span)
            change = axes.T @ frame["rotation"] @ np.linalg.inv(frame["K"])
            depth = arrays[key + "depth"]
            y, x = np.indices(depth.shape)
            a, b, c = change[2]
            linear = (depth * (a * x + b * y + c) * 0.001).astype("f")
            z = cv2.warpPerspective(linear, k @ change, (960, 720), flags=cv2.INTER_NEAREST)
            if np.count_nonzero(z > 0) < 2000:
                continue
            rgb = cv2.warpPerspective(arrays[key + "rgb"], k @ change, (960, 720))
            rgb[z <= 0] = 16
            if not cv2.imwrite(str(folder / (key + ".jpg")), rgb, [cv2.IMWRITE_JPEG_QUALITY, 96]):
                raise OSError("Could not save subject image")
            exr = str(folder / (key + ".exr"))
            OpenEXR.File({}, {"Y": z}).write(exr)
            if not np.array_equal(OpenEXR.File(exr).channels()["Y"].pixels, z):
                raise ValueError("Depth changed during storage")
            contexts[key] = cam
            eyes.append(eye)
            tiles.append(cv2.resize(rgb, (320, 240)))
    if len(eyes) < 2 or np.linalg.norm(np.ptp(eyes, axis=0)) < 0.01:
        raise ValueError("Insufficient camera separation")
    eye = np.mean(eyes, axis=0)
    azimuth = np.arctan2(eye[1], eye[0])
    targets = []
    for offset, elevation in [(-40, 28), (45, 40), (148, 26)]:
        t = azimuth + np.radians(offset)
        h = np.radians(elevation)
        position = span * 1.45 * np.array([np.cos(t)*np.cos(h), np.sin(t)*np.cos(h), np.sin(h)])
        targets.append(camera(position, span)[0])
    prompt = description + " One isolated object on near-black. Preserve its shape, colors and details."
    request = dict(contexts=contexts, targets=targets, prompt=prompt)
    (folder / "cameras.json").write_text(json.dumps(request, indent=2))
    cv2.imwrite(str(folder / "inputs.jpg"), np.hstack(tiles))


def isolate(folder, index, outline, destination):
    """Keep only the nominated instance in a generated view, as for V9's desktop crops."""
    image = folder / f"novel{index}.jpg"
    rgb = cv2.imread(str(image))
    if rgb is None or rgb.shape != (720, 960, 3):
        raise ValueError("Unexpected generated view")
    points = np.asarray(outline, dtype=np.int32)
    if len(points) < 3 or np.any(points < 0) or np.any(points >= [960, 720]):
        raise ValueError("Invalid object outline")
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [points], 255)
    x, y, w, h = cv2.boundingRect(mask)
    side = int(max(w, h) * 1.2)
    tile = np.zeros((side, side, 4), dtype=np.uint8)
    a, b = (side - h) // 2, (side - w) // 2
    tile[a:a+h, b:b+w] = np.dstack((rgb, mask))[y:y+h, x:x+w]
    tile[tile[:, :, 3] == 0] = 0
    ok, encoded = cv2.imencode(".png", tile)
    if not ok:
        raise ValueError("Failed to encode candidate")
    with destination.open("xb") as f:
        f.write(encoded)
    return dict(view=index, image=digest(image), operation=(folder / "operation.id").read_text(),
                outline=outline, sha256=digest(destination))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("key", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    pack(args.run, str(args.key), args.out)
