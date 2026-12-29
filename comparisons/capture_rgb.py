"""Calibrate the registered padded RGB images. COLMAP uses pixel edges and Boxer uses centers."""

import numpy as np


def upright_intrinsics(raw):
    """Map upright OpenCV rays to boundary coordinates in the rotated 1440 x 1920 image."""
    left, top, width, height = raw["valid_rect_depth"]
    if min(left, top) < 0 or min(width, height) < 1 or left + width > 256 or top + height > 192:
        raise ValueError("Invalid depth crop")
    k = np.array(raw["intrinsics"], float).reshape(3, 3)
    for axis, offset, size in ((0, left, width), (1, top, height)):
        scale = round(size * 7.5) / size
        k[axis, axis] *= scale / 7.5
        k[axis, 2] = round(offset * 7.5) + (k[axis, 2] / 7.5 - offset + 0.5) * scale
    return k[1, 1], k[0, 0], 1440 - k[1, 2], k[0, 2]


def photo_samples(raw, u, v):
    """Map integer depth indices directly through the actual resize and paste operations."""
    left, top, width, height = raw["valid_rect_depth"]
    x = round(left * 7.5) + (u - left + 0.5) * round(width * 7.5) / width
    y = round(top * 7.5) + (v - top + 0.5) * round(height * 7.5) / height
    return 1440 - y, x


def check_projection(raw, c2w, params, *, center_offset):
    """Project source depth rays at two distances. Test the actual crop, including its edges."""
    left, top, width, height = raw["valid_rect_depth"]
    u = left + np.array([0, width - 1, width / 3])
    v = top + np.array([0, height - 1, height / 4])
    pose = np.array(raw["cameraPoseARFrame"], float).reshape(4, 4)
    k = np.array(raw["intrinsics"], float).reshape(3, 3)
    rays = np.linalg.solve(k, np.vstack((7.5 * u, 7.5 * v, np.ones(len(u)))))
    rays[1:] *= -1
    rays = np.hstack((rays, 3 * rays))
    x, y, z = pose[:3, :3] @ rays + pose[:3, 3:4]
    world = np.vstack((x, -z, y, np.ones(len(x))))
    projected = params @ np.linalg.solve(c2w, world)[:3]
    if not np.isfinite(projected).all() or np.any(projected[2] <= 0):
        raise ValueError("Invalid photo projection")
    target = np.tile(np.vstack(photo_samples(raw, u, v)), (1, 2)) - center_offset
    return float(np.max(np.abs(projected[:2] / projected[2] - target)))
