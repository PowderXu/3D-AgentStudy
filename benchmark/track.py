"""Estimate camera poses using only long-track RGB-D and per-frame sensor intrinsics."""

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import tarfile

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial.transform import Rotation


def observations(archive):
    images, depths = {}, {}
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            path = Path(member.name)
            if not member.isfile() or "long_capture" not in path.parts:
                continue
            if path.name == "transformations.json":
                data = json.loads(stream.extractfile(member).read())
                # Discard all supplied extrinsics, including the first frame.
                intrinsics = {
                    Path(r["file_path"]).stem: [
                        r.get(k, data.get(k)) for k in ("fl_x", "fl_y", "cx", "cy")
                    ]
                    for r in data["frames"]
                }
            elif path.parent.name == "images" and path.suffix == ".jpg":
                images[path.stem] = stream.extractfile(member).read()
            elif path.parent.name == "depth" and path.suffix == ".png":
                depths[path.stem] = stream.extractfile(member).read()
    names = sorted(images.keys() & depths.keys() & intrinsics.keys())
    sift = cv2.SIFT_create(nfeatures=750)
    for name in names:
        image = cv2.imdecode(np.frombuffer(images.pop(name), np.uint8), cv2.IMREAD_GRAYSCALE)
        depth = cv2.imdecode(np.frombuffer(depths.pop(name), np.uint8), cv2.IMREAD_UNCHANGED)
        if image.shape != depth.shape:
            raise ValueError(name)
        keypoints, desc = sift.detectAndCompute(image, None)
        uv = np.asarray([p.pt for p in keypoints])
        v, u = np.rint(uv[:, ::-1]).astype(int).T
        z = depth[v, u] / 1000
        valid = (z > 0.15) & (z < 6)
        fx, fy, cx, cy = intrinsics[name]
        xyz = (
            np.column_stack(((uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fy, np.ones(len(z))))
            * z[:, None]
        )
        thumbnail = cv2.resize(image, (12, 16), interpolation=cv2.INTER_AREA).astype(float).ravel()
        yield name, desc[valid], xyz[valid], (thumbnail - thumbnail.mean()) / max(
            thumbnail.std(), 1.0
        )


def relative(a, b):
    """Estimate a rigid, metric transform from camera a into camera b."""
    if min(len(a[1]), len(b[1])) < 16:
        return None
    pairs = [
        (m.queryIdx, m.trainIdx)
        for m, n in cv2.BFMatcher().knnMatch(a[1], b[1], k=2)
        if m.distance < 0.8 * n.distance
    ]
    if len(pairs) < 16:
        return None
    src, dst = np.array(pairs).T
    x, y = a[2][src], b[2][dst]
    # A single wrong depth can invalidate a 3D-to-3D match. Use both
    # directional depth-to-ray fits and require agreement before linking views.
    estimates = []
    for src, tgt in ((x, y), (y, x)):
        rays = tgt[:, :2] / tgt[:, 2, None]
        ok, rv, t, indices = cv2.solvePnPRansac(
            src,
            rays,
            np.eye(3),
            None,
            iterationsCount=180,
            reprojectionError=0.006,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or len(indices) < 12:
            return None
        valid = indices[:, 0]
        rv, t = cv2.solvePnPRefineLM(src[valid], rays[valid], np.eye(3), None, rv, t)
        pose = np.eye(4)
        pose[:3, :3] = cv2.Rodrigues(rv)[0]
        pose[:3, 3] = t[:, 0]
        estimates.append(pose)
    fwd, rev = estimates
    cycle = rev @ fwd
    if (
        np.linalg.norm(cycle[:3, 3]) > 0.15
        or Rotation.from_matrix(cycle[:3, :3]).magnitude() > 0.09
    ):
        return None
    inverse = np.linalg.inv(rev)
    transform = np.eye(4)
    transform[:3, :3] = (
        Rotation.from_matrix(np.stack((fwd[:3, :3], inverse[:3, :3]))).mean().as_matrix()
    )
    transform[:3, 3] = (fwd[:3, 3] + inverse[:3, 3]) / 2
    predicted = x @ transform[:3, :3].T + transform[:3, 3]
    delta = predicted[:, :2] / predicted[:, 2, None] - y[:, :2] / y[:, 2, None]
    keep = (np.linalg.norm(delta, axis=1) < 0.01) & (np.abs(predicted[:, 2] - y[:, 2]) < 0.25)
    if keep.sum() < 12 or keep.mean() < 0.20:
        return None
    err = np.linalg.norm(predicted[keep] - y[keep], axis=1)
    return transform, int(keep.sum()), float(np.median(err))


def match(frames):
    features = np.stack([f[3] for f in frames])
    scores = features @ features.T
    edges = {}
    for i in range(len(frames)):
        near = list(range(i + 1, min(i + 4, len(frames))))
        loops = [int(j) for j in np.argsort(-scores[i]) if abs(i - j) > 12][:3]
        for j in near + loops:
            key = tuple(sorted((i, j)))
            if key in edges:
                continue
            fit = relative(frames[key[0]], frames[key[1]])
            if fit is not None:
                edges[key] = fit
    return edges


def solve(n, edges):
    """Optimize pose differences on the largest connected component with a fixed first camera."""
    row, col = np.array(list(edges)).T
    cost = [(error + 0.005) / count for _, count, error in edges.values()]
    graph = coo_matrix((cost, (row, col)), shape=(n, n)).tocsr()
    components, labels = connected_components(graph, directed=False)
    indices = np.flatnonzero(labels == np.argmax(np.bincount(labels)))
    positions = {int(value): i for i, value in enumerate(indices)}
    adj = defaultdict(list)
    tree = minimum_spanning_tree(graph)
    for i, j in zip(*tree.nonzero()):
        pose = edges[i, j][0]
        adj[i].append((j, np.linalg.inv(pose)))
        adj[j].append((i, pose))
    initial = {indices[0]: np.eye(4)}
    queue = deque(initial)
    while queue:
        i = queue.popleft()
        for j, relative_pose in adj[i]:
            if j not in initial:
                initial[j] = initial[i] @ relative_pose
                queue.append(j)
    selected = [
        (positions[i], positions[j], fit[0])
        for (i, j), fit in edges.items()
        if i in positions and j in positions
    ]
    ii, jj, t = map(np.asarray, zip(*selected))
    base = np.stack([initial[i] for i in indices])
    x = np.column_stack((Rotation.from_matrix(base[:, :3, :3]).as_rotvec(), base[:, :3, 3]))

    def residual(params):
        q = np.vstack((np.zeros(6), params.reshape(-1, 6)))
        r = Rotation.from_rotvec(q[:, :3]).as_matrix()
        delta_r = r[jj] @ t[:, :3, :3] @ r[ii].transpose(0, 2, 1)
        delta_t = q[jj, 3:] + np.einsum("nij,nj->ni", r[jj], t[:, :3, 3]) - q[ii, 3:]
        return np.column_stack((Rotation.from_matrix(delta_r).as_rotvec(), delta_t)).ravel()

    rows = np.arange(len(t))
    sparsity = coo_matrix(
        (np.ones(2 * len(t)), (np.r_[rows, rows], np.r_[ii, jj])), shape=(len(t), len(indices))
    )
    from scipy.sparse import kron

    mask = kron(sparsity, np.ones((6, 6)), format="csr")[:, 6:]
    fit = least_squares(
        residual, x[1:].ravel(), jac_sparsity=mask, loss="soft_l1", f_scale=0.025, max_nfev=60
    )
    values = fit.x.reshape(-1, 6)
    base[1:, :3, :3] = Rotation.from_rotvec(values[:, :3]).as_matrix()
    base[1:, :3, 3] = values[:, 3:]
    errors = np.linalg.norm(fit.fun.reshape(-1, 6)[:, 3:], axis=1)
    report = dict(
        components=components,
        connected=len(indices),
        edges=len(t),
        solver_status=fit.status,
        median_edge_mm=float(np.median(errors) * 1000),
        p95_edge_mm=float(np.percentile(errors, 95) * 1000),
    )
    return indices, base, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    frames = list(observations(args.archive))
    idx, poses, report = solve(len(frames), match(frames))
    report["available"] = len(frames)
    print(report)
    args.out.write_text(
        json.dumps(
            {
                "audit": report,
                "camera_to_first": {frames[i][0]: m.tolist() for i, m in zip(idx, poses)},
            },
            allow_nan=False,
        )
    )
