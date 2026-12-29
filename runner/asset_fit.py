"""Compare object candidates against the same drafts, masks and depths as in V9."""

from itertools import product
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from constraints import bounds, overlap
from scene_io import Scene, affine, transform, Mesh


def initial_axes(vertices, extent):
    """Fit canonical and principal axes. Do not mirror left- and right-handed parts."""
    for basis in (np.eye(3), np.linalg.eigh(np.cov(vertices.T))[1]):
        spans = np.ptp(vertices @ basis, axis=0)
        order = np.argsort(spans)[np.argsort(np.argsort(extent))]
        for flip in product([-1, 1], repeat=3):
            axes = (basis[:, order] * flip).T
            if np.linalg.det(axes) > 0:
                yield axes


def combined(meshes):
    vertices, triangles = [], []
    offset = 0
    for mesh in meshes:
        vertices.append(mesh.v)
        triangles.append(mesh.f + offset)
        offset += len(mesh.v)
    return Mesh(np.vstack(vertices), np.vstack(triangles))


def trace_mesh(asset, placed, matrix):
    """Compare triangles in world space, allowing Blender to reorder vertices and split seams."""
    matrix = np.asarray(matrix, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1]) or np.linalg.det(matrix[:3, :3]) <= 0):
        raise ValueError("Invalid placement matrix")
    triangles = transform(matrix, asset.v)[asset.f]
    output = placed.v[placed.f]
    if len(triangles) != len(output):
        return dict(verified=False, reason="Triangle counts differ")

    def distance(a, b):
        _, match = cKDTree(b.mean(1)).query(a.mean(1))
        delta = a[:, :, None, :] - b[match, None, :, :]
        return float(np.linalg.norm(delta, axis=-1).min(2).max())

    error = max(distance(triangles, output), distance(output, triangles))
    return dict(verified=error <= 1e-4, triangles=len(output), max_error_m=error)


def measure(depth, background, masks, sensor, weights):
    visible = depth < background
    hit = visible & masks
    union = (visible | masks).sum(axis=(1, 2))
    iou = hit.sum(axis=(1, 2)) / np.maximum(union, 1)
    agreement = (hit & (sensor > 0)) / (1 + ((sensor - depth) / 0.03) ** 2)
    supported = agreement.sum(axis=(1, 2)) / np.maximum(masks.sum(axis=(1, 2)), 1)
    return dict(iou=float(iou @ weights), depth=float(supported @ weights),
                score=float((iou + 0.48 * supported) @ weights))


class ObjectFit:
    def __init__(self, scan, source, key, item, names):
        self.lib = scan.lib
        self.draft = combined(scan.scene.meshes[name] for name in names)
        self.center = self.draft.pivot
        self.extent = np.ptp(self.draft.v, axis=0)
        self.neighbors = [mesh for name, mesh in scan.scene.meshes.items()
                          if name not in names and overlap(bounds(self.draft.v), bounds(mesh.v)) > -0.2]
        masks, slots, weights = [], [], []
        for frame, info in item["masks"].items():
            if not info["usable"] or int(frame) not in scan.ids:
                continue
            path = Path(source) / f"run/scan/{key}-{frame}.png"
            mask = np.rot90(cv2.imread(str(path), 0))
            target = cv2.resize(mask, (256, 192), interpolation=cv2.INTER_AREA) > 127
            if target.any():
                masks.append(target)
                slots.append(scan.ids.index(int(frame)))
                weights.append(np.sqrt(target.sum()) * info["fit"])
        if not slots or sum(weights) <= 0:
            raise ValueError("No usable modeling masks")
        self.frames = [scan.ids[i] for i in slots]
        self.cameras = scan.P[slots].copy()
        self.bg = scan.compose(exclude=names)[slots]
        self.masks = np.stack(masks)
        self.sensor = np.where(scan.conf[slots] > 0, scan.z[slots], 0)
        self.weights = np.array(weights) / sum(weights)
        self.reference = self.evaluate(self.draft, np.eye(4))

    def evaluate(self, mesh, matrix):
        projections = np.ascontiguousarray(self.cameras @ matrix)
        z = np.full_like(self.sensor, np.inf, dtype=np.float32)
        self.lib.layers(len(mesh.v), mesh.v.ctypes.data, len(mesh.f), mesh.f.ctypes.data,
                        len(z), projections.ctypes.data, z.ctypes.data)
        return measure(z, self.bg, self.masks, self.sensor, self.weights)

    def conflicts(self, mesh, matrix):
        v = np.ascontiguousarray(transform(matrix, mesh.v))
        box = bounds(v)
        count = 0
        for other in self.neighbors:
            if overlap(box, bounds(other.v)) <= 0.0001:
                continue
            if self.lib.collisions(v.ctypes.data, mesh.f.ctypes.data, len(mesh.f),
                                   other.v.ctypes.data, other.f.ctypes.data, len(other.f)):
                count += 1
        return count

    def fit(self, path):
        mesh = combined(Scene(path).meshes.values())

        def proposal(axes, x):
            lo, hi = bounds(mesh.v @ axes.T)
            if np.any(hi - lo < 1e-6):
                raise ValueError("Degenerate proposal")
            extent = self.extent * (1 + x[3:] * 0.01)
            yaw = Rotation.from_euler("z", x[2], degrees=True).as_matrix()
            matrix = yaw * (extent / (hi - lo))
            offset = [x[0] / 1000, x[1] / 1000, (extent[2] - self.extent[2]) / 2]
            pose = affine(matrix @ axes, self.center + offset - matrix @ ((hi + lo) / 2))
            metrics = self.evaluate(mesh, pose)
            penalty = 0.0015 * np.sum((x / [12, 12, 8, 9, 9, 12]) ** 2)
            return metrics["score"] - penalty, metrics, pose

        best = None
        unchecked = None
        for axes in initial_axes(mesh.v, self.extent):
            position = np.zeros(6)
            score = -np.inf
            for rate in (1, 0.55, 0.25):
                for axis, step in enumerate([9, 9, 6, 8, 8, 10]):
                    center = position.copy()
                    for sign in (0, 1, -1):
                        x = center.copy()
                        x[axis] += rate * step * sign
                        value, metrics, pose = proposal(axes, x)
                        if unchecked is None or value > unchecked["regularized"]:
                            unchecked = dict(**metrics, regularized=float(value), matrix=pose.tolist())
                        if value > score and self.conflicts(mesh, pose) == 0:
                            score, position = value, x
                            if best is None or value > best["regularized"]:
                                best = dict(**metrics, regularized=float(value), matrix=pose.tolist())
        selected = best or unchecked
        if selected:
            selected["intersecting_objects"] = self.conflicts(mesh, np.array(selected["matrix"]))
        return selected
