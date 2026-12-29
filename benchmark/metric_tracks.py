"""Refit a fragmented monocular solution using only long-track RGB-D observations."""

import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from prepare_arkit import atomic_json, digest


def observations(source, model, keys):
    """Backproject depth away from discontinuities. Reserve every fifth track for scale checks."""
    by_name = {Path(im.name).stem: im for im in model.images.values()}
    camera, track, xyz = [], [], []
    for i, key in enumerate(keys):
        im = by_name[key]
        fx, fy, cx, cy = im.camera.params
        with Image.open(source / "depth" / (key + ".png")) as photo:
            depth = np.asarray(photo, dtype=float) / 1000
        if depth.shape != (im.camera.height, im.camera.width):
            raise ValueError("Depth size differs from camera")
        for p in im.get_observation_points2D():
            u, v = np.floor(p.xy).astype(int)
            if not (1 <= v < depth.shape[0] - 1 and 1 <= u < depth.shape[1] - 1):
                continue
            z = depth[v, u]
            if not 0.15 < z < 6 or np.ptp(depth[v - 1 : v + 2, u - 1 : u + 2]) > 0.1:
                continue
            camera.append(i)
            track.append(p.point3D_id)
            xyz.append([z * (p.xy[0] - cx) / fx, z * (p.xy[1] - cy) / fy, z])
    order = np.argsort(track, kind="stable")
    return np.asarray(camera)[order], np.asarray(track)[order], np.asarray(xyz)[order]


def links(track):
    """Consecutive observations and one long baseline per track."""
    adjacent = np.flatnonzero(track[1:] == track[:-1])
    start = np.r_[0, np.flatnonzero(track[1:] != track[:-1]) + 1]
    end = np.r_[start[1:], len(track)] - 1
    long = end - start > 1
    return np.r_[adjacent, start[long]], np.r_[adjacent + 1, end[long]]


def components(camera, track, count):
    a, b = links(track)
    graph = sparse.coo_matrix((np.ones(len(a)), (camera[a], camera[b])), shape=(count, count))
    return connected_components(graph, directed=False)


def jacobian(camera, vectors, count, rotate):
    """Derivative of R x + c with respect to world translation and left rotation."""
    n = len(camera)
    blocks = np.tile(np.eye(3), (n, 1, 1))
    if rotate:
        x, y, z = vectors.T
        zero = np.zeros(n)
        skew = np.stack([zero, z, -y, -z, zero, x, y, -x, zero], axis=1)
        blocks = np.concatenate([blocks, skew.reshape(n, 3, 3)], axis=2)
    width = blocks.shape[2]
    return sparse.bsr_matrix(
        (blocks, camera, np.arange(n + 1)), shape=(3 * n, width * count)
    ).tocsr()[
        :, width:
    ]  # first camera fixes the gauge


def refine(poses, camera, track, xyz):
    a, b = links(track)
    i, j = camera[a], camera[b]
    n = len(poses)
    if components(camera, track, n)[0] != 1:
        raise ValueError("Insufficient metric connectivity")
    history = []
    for step in range(20):
        rotate = step >= 5
        w = np.einsum("nij,nj->ni", poses[camera, :3, :3], xyz)
        points = w + poses[camera, :3, 3]
        residual = points[a] - points[b]
        errors = np.linalg.norm(residual, axis=1)
        history.append(float(np.median(errors) * 1000))
        # A broad initial translation solve removes monocular jumps before updating rotations.
        cutoff = 0.2 if step < 2 else 0.025
        weight = np.minimum(1, cutoff / np.maximum(errors, 1e-9))
        jac = jacobian(i, w[a], n, rotate) - jacobian(j, w[b], n, rotate)
        weighted = jac.multiply(weight.repeat(3)[:, None]).T.tocsr()
        hessian = weighted @ jac + 1e-6 * sparse.eye(jac.shape[1])
        delta = spsolve(hessian, -(weighted @ residual.ravel())).reshape(n - 1, -1)
        poses[1:, :3, 3] += delta[:, :3]
        if rotate:
            change = Rotation.from_rotvec(delta[:, 3:]).as_matrix()
            poses[1:, :3, :3] = change @ poses[1:, :3, :3]
            if np.max(np.abs(delta)) < 1e-6:
                break
    return history


def adjust_rays(poses, camera, track, xyz):
    """Bundle adjustment with tight image rays and weaker depth constraints in metres.

    Each observation constrains a 3D landmark along the viewing ray using measured
    depth and in the two perpendicular directions using the image match. Eliminate
    the independent 3x3 landmark blocks before solving for the camera increments.
    """
    _, ids, counts = np.unique(track, return_inverse=True, return_counts=True)
    valid = counts[ids] > 1
    camera, xyz = camera[valid], xyz[valid]
    _, ids = np.unique(ids[valid], return_inverse=True)
    bins = ids.max() + 1
    rows = np.arange(len(ids) + 1)

    def blocks(values):
        return sparse.bsr_matrix((values, ids, rows), shape=(3 * len(ids), 3 * bins)).tocsr()

    history = []
    points = None
    for step in range(24):
        direction = np.einsum("nij,nj->ni", poses[camera, :3, :3], xyz)
        unit = direction / np.linalg.norm(direction, axis=1, keepdims=True)
        centers = poses[camera, :3, 3]
        measured = centers + direction
        parallel = unit[:, :, None] * unit[:, None, :]
        cross = np.eye(3) - parallel
        sigma = xyz[:, 2] * max(0.0015, 0.012 / (1 + step))
        weights = cross / sigma[:, None, None] ** 2 + parallel / 0.06**2
        if points is not None:
            err = measured - points[ids]
            norm = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", err, weights, err), 1))
            weights *= np.minimum(1, 2.5 / norm)[:, None, None]
        sum_weight = np.zeros((bins, 3, 3))
        np.add.at(sum_weight, ids, weights)
        inverse = np.linalg.inv(sum_weight)
        rhs = np.zeros((bins, 3))
        np.add.at(rhs, ids, np.einsum("nij,nj->ni", weights, measured))
        points = np.einsum("nij,nj->ni", inverse, rhs)
        residual = measured - points[ids]
        # Left rotation updates rotate the anisotropic measurement frame as well.
        offset = points[ids] - centers
        transverse = np.einsum("nij,nj->ni", cross, residual)
        history.append(float(np.median(np.linalg.norm(transverse, axis=1) / xyz[:, 2]) * 1000))
        jac = jacobian(camera, offset, len(poses), True)
        weight_jac = sparse.bsr_matrix((weights, rows[:-1], rows)).tocsr() @ jac
        link = blocks(weights).T @ jac
        eliminated = sparse.bsr_matrix((inverse, np.arange(bins), np.arange(bins + 1))).tocsr()
        h = jac.T @ weight_jac - link.T @ eliminated @ link
        h += sparse.diags(1e-6 * h.diagonal() + 1e-5)
        delta = spsolve(h, -(weight_jac.T @ residual.ravel())).reshape(-1, 6)
        poses[1:, :3, 3] += delta[:, :3]
        poses[1:, :3, :3] = Rotation.from_rotvec(delta[:, 3:]).as_matrix() @ poses[1:, :3, :3]
        if step > 8 and np.max(np.abs(delta)) < 1e-6:
            break
    return history


def scale_check(poses, camera, track, xyz):
    """Triangulate unused tracks from rays, without using the measured depth to place points."""
    _, index = np.unique(track, return_inverse=True)
    centers = poses[camera, :3, 3]
    ray = np.einsum("nij,nj->ni", poses[camera, :3, :3], xyz / xyz[:, 2:])
    unit = ray / np.linalg.norm(ray, axis=1, keepdims=True)
    project = np.eye(3) - unit[:, :, None] * unit[:, None, :]
    normal = np.zeros((index.max() + 1, 3, 3))
    rhs = np.zeros((len(normal), 3))
    np.add.at(normal, index, project)
    np.add.at(rhs, index, np.einsum("nij,nj->ni", project, centers))
    point = np.einsum("nij,nj->ni", np.linalg.pinv(normal), rhs)
    dz = np.einsum("ni,ni->n", point[index] - centers, poses[camera, :3, 2])
    valid = (dz > 0) & (np.bincount(index)[index] >= 2)
    ratios = []
    for i in range(len(poses)):
        ok = valid & (camera == i)
        if ok.sum() >= 20:
            ratios.append(np.median(xyz[ok, 2] / dz[ok]))
    if len(ratios) < 56:
        raise ValueError("Insufficient independent depth checks")
    overall = np.median(ratios)
    return dict(
        depth_supported=len(ratios),
        check_median_scale=float(overall),
        p95_relative_scale_error=float(np.percentile(np.abs(ratios / overall - 1), 95)),
    )


def run(source, out):
    import pycolmap as pc
    from track_colmap import verify_map

    start = time.time()
    record = json.loads((source / "poses.json").read_text())
    lock = json.loads((source / "input.json").read_text())
    if (
        lock["version"] != pc.__version__
        or record["input"] != digest(source / "input.json")
        or lock["intrinsics"] != digest(source / "cameras.json")
        or record["registered"] < 0.70 * record["available"]
        or record["p95_relative_scale_error"] <= 0.10
    ):
        raise ValueError("Expected a matching trajectory with excess scale drift")
    model = pc.Reconstruction(verify_map(source, record))
    keys = sorted(record["camera_to_world"])
    poses = np.array([record["camera_to_world"][k] for k in keys])
    camera, track, xyz = observations(source, model, keys)
    fit = track % 5 != 0
    _, labels = components(camera[fit], track[fit], len(keys))
    connected = np.flatnonzero(labels == np.argmax(np.bincount(labels)))
    print("Component sizes", np.bincount(labels).tolist(), flush=True)
    if len(connected) < 0.7 * record["available"]:
        raise ValueError("No sufficiently large connected RGB-D component")
    keep = np.isin(camera, connected)
    keys = [keys[i] for i in connected]
    poses = poses[connected]
    camera = np.searchsorted(connected, camera[keep])
    track, xyz = track[keep], xyz[keep]
    train = track % 5 != 0
    history = refine(poses, camera[train], track[train], xyz[train])
    angular = adjust_rays(poses, camera[train], track[train], xyz[train])
    validation = scale_check(poses, camera[~train], track[~train], xyz[~train])
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / "cameras.json", out / "cameras.json")
    lock.update(original_pose=digest(source / "poses.json"), metric_start=start)
    atomic_json(out / "input.json", lock)
    result = dict(
        input=digest(out / "input.json"),
        available=record["available"],
        registered=len(keys),
        end=time.time(),
        fit_median_mm=history,
        ray_median_mrad=angular,
        validation="Triangulation on tracks with ID divisible by five. Depth excluded from fit.",
        camera_to_world=dict(zip(keys, poses.tolist())),
        **validation
    )
    atomic_json(out / "poses.json", result)
    print(source.name, history[0], history[-1], validation, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
