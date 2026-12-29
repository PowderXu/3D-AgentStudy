"""Backproject measured mask pixels and check support across cameras."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scan import cv_camera, root

folder = Path("run/scan")


def unproject(f, depth):
    pose, k = cv_camera(f)
    v, u = np.indices(depth.shape)
    rays = np.stack(
        (
            (u * 1920 / depth.shape[1] - k[0, 2]) / k[0, 0],
            (v * 1440 / depth.shape[0] - k[1, 2]) / k[1, 1],
            np.ones_like(u),
        ),
        axis=-1,
    )
    return (depth[..., None] * rays) @ pose[:3, :3].T + pose[:3, 3]


def observed(f):
    z = np.asarray(Image.open(root / f"depth_{f:05}.png"), dtype=float) / 1000
    conf = np.asarray(Image.open(root / f"conf_{f:05}.png"))
    return unproject(f, z), (conf >= 1) & (z > 0.1) & (z < 5)


def load_masks(f, uids):
    xyz, good = observed(f)
    v, u = np.indices(good.shape, dtype="f")
    regions = []
    clouds = []
    for i in uids:
        mask = np.rot90(cv2.imread(str(folder / f"{i}-{f}.png"), 0), 1).astype("f") / 255
        coverage = cv2.remap(
            mask, u * 1920 / good.shape[1] - 0.5, v * 1440 / good.shape[0] - 0.5, cv2.INTER_LINEAR
        )
        clouds.append(xyz[good & (coverage > 0.6)])
        regions.append(cv2.resize(mask, (960, 720), interpolation=cv2.INTER_AREA))
    return clouds, regions


def support(points, clouds):
    # Nearest other view must agree in scan space before a component counts as multi-view.
    if len(points) == 0:
        return np.empty(0, dtype=bool), 0
    if len(clouds) < 2:
        return np.ones(len(points), dtype=bool), 0
    trees = [cKDTree(c) for c in clouds]
    counts = np.zeros(len(points), dtype=int)
    for tree in trees:
        d = tree.query(points, distance_upper_bound=0.06)[0]
        counts += np.isfinite(d)
    return counts >= 2, int((counts >= 2).sum())
