"""Class-agnostic recovery of annotated 3D volumes. No inferred semantic correctness."""

import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull

from prepare_arkit import atomic_json, digest, CV_TO_GL, Z_UP_TO_Y_UP
from checkpoint import valid_index

CATEGORIES = set(
    "cabinet refrigerator shelf stove bed sink washer toilet bathtub oven "
    "dishwasher fireplace stool chair table tv_monitor sofa".split()
)
SIGNS = np.array(list(product([-1, 1], repeat=3)))
EDGES = np.argwhere((SIGNS[:, None] != SIGNS).sum(axis=2) == 1)
EDGES = EDGES[EDGES[:, 0] < EDGES[:, 1]]


@dataclass
class Box:
    center: np.ndarray
    size: np.ndarray
    axes: np.ndarray  # rows of unit axes in the common world frame

    def __post_init__(self):
        if (
            self.center.shape != (3,)
            or self.size.shape != (3,)
            or self.axes.shape != (3, 3)
            or not np.isfinite(np.r_[self.center, self.size]).all()
            or (self.size <= 0).any()
            or not np.allclose(self.axes @ self.axes.T, np.eye(3), atol=1e-5)
        ):
            raise ValueError("Invalid measured box")
        self.corners = self.center + (SIGNS * self.size / 2) @ self.axes
        self.volume = float(np.prod(self.size))

    def local(self, pts):
        return (pts - self.center) @ self.axes.T

    def inside(self, pts, eps=1e-8):
        return (np.abs(self.local(pts)) <= self.size / 2 + eps).all(axis=1)

    def intersections(self, other):
        # Each vertex of a convex box intersection is an included corner or an edge/face crossing.
        a, b = self.corners[EDGES].transpose(1, 0, 2)
        directions = b - a
        step = directions @ other.axes.T
        distances = np.array([-1, 1])[:, None, None] * other.size / 2 - other.local(a)
        t = np.divide(
            distances, step, out=np.full_like(distances, -1), where=np.abs(step) > 1e-12
        )
        side, edge, axis = np.nonzero((t >= 0) & (t <= 1))
        points = a[edge] + t[side, edge, axis, None] * directions[edge]
        return np.vstack(
            [self.corners[other.inside(self.corners)], points[other.inside(points)]]
        )

    def iou(self, other):
        lo = np.maximum(self.corners.min(0), other.corners.min(0))
        hi = np.minimum(self.corners.max(0), other.corners.max(0))
        if np.any(lo >= hi):
            return 0.0
        points = np.vstack([self.intersections(other), other.intersections(self)])
        if len(points) < 4 or np.linalg.matrix_rank(points - points[0], tol=1e-8) < 3:
            return 0.0
        volume = min(ConvexHull(points).volume, self.volume, other.volume)
        return float(volume / (self.volume + other.volume - volume))


def physical_box(points):
    (x, y), (width, depth), angle = cv2.minAreaRect(
        np.asarray(points[:, :2], dtype=np.float32, order="C")
    )
    lo, hi = map(float, (points[:, 2].min(), points[:, 2].max()))
    if min(width, depth, hi - lo) < 1e-5:
        return None  # Unthickened surfaces cannot match a positive-volume reference.
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return Box(
        np.array([x, y, (lo + hi) / 2]),
        np.array([width, depth, hi - lo]),
        np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]),
    )


def annotations(path):
    data = json.loads(path.read_text())
    if data["skipped"]:
        raise ValueError("No annotation for this visit")
    labels, boxes = {}, {}
    for obj in data["data"]:
        label = obj["label"].replace(" ", "_").replace("-", "_").replace("/", "_")
        if label not in CATEGORIES:
            continue
        key = obj["uid"]
        if key in boxes:
            raise ValueError("Duplicate reference identity")
        row = obj["segments"]["obbAligned"]
        boxes[key] = Box(
            np.array(row["centroid"]),
            np.array(row["axesLengths"]),
            np.array(row["normalizedAxes"]).reshape(3, 3),
        )
        labels[key] = label
    return boxes, labels


def backproject(record, depth, v, u):
    k = np.array(record["intrinsics"]).reshape(3, 3)
    pose = (
        Z_UP_TO_Y_UP.T @ np.array(record["cameraPoseARFrame"]).reshape(4, 4) @ CV_TO_GL
    )
    rays = np.column_stack([u * 7.5, v * 7.5, np.ones(len(v))]) @ np.linalg.inv(k).T
    return (rays * depth[v, u, None]) @ pose[:3, :3].T + pose[:3, 3]


def support(scan, split, boxes):
    counts = {key: [] for key in boxes}
    for i in split["model_frames"]:
        for name, sha in split["frame_files"][str(i)].items():
            if digest(scan / name) != sha:
                raise ValueError(name)
        record = json.loads((scan / f"frame_{i:05}.json").read_text())
        depth = np.array(Image.open(scan / f"depth_{i:05}.png"), float) / 1000
        v, u = np.where((depth > 0.1) & (depth < 5))
        xyz = backproject(record, depth, v, u)
        for key, box in boxes.items():
            counts[key].append(int(box.inside(xyz, eps=0.02).sum()))
    return {
        key: dict(views_64px=sum(v >= 64 for v in pixels), max_pixels=max(pixels))
        for key, pixels in counts.items()
    }


def errors(a, b):
    def major(box):
        i, j = sorted([0, 1], key=lambda i: box.size[i], reverse=True)
        return box.axes[i, :2], box.size[[i, j, 2]]

    v, sa = major(a)
    w, sb = major(b)
    yaw = None
    if sa[0] / sa[1] >= 1.2 and sb[0] / sb[1] >= 1.2:
        cosine = abs(v @ w) / (np.linalg.norm(v) * np.linalg.norm(w))
        yaw = float(np.degrees(np.arccos(min(1, cosine))))
    return dict(
        center_mm=float(np.linalg.norm(a.center - b.center) * 1000),
        extent_mae_mm=float(np.abs(sa - sb).mean() * 1000),
        axis_deg=yaw,
    )


def match(reference, predicted, threshold):
    ids, nodes = list(reference), list(predicted)
    matrix = np.zeros((len(ids), len(nodes)))
    for i, key in enumerate(ids):
        for j, node in enumerate(nodes):
            matrix[i, j] = reference[key].iou(predicted[node])
    # Match above-threshold pairs first and maximize their total overlap second.
    score = np.where(matrix >= threshold, min(matrix.shape) + 1 + matrix, 0.0)
    r, c = linear_sum_assignment(score, maximize=True)
    result = {}
    for i, j in zip(r, c):
        if score[i, j]:
            key, node = ids[i], nodes[j]
            result[key] = dict(
                node=node,
                iou=float(matrix[i, j]),
                **errors(reference[key], predicted[node]),
            )
    return dict(
        matches=result,
        matched=len(result),
        total=len(ids),
        recall=len(result) / len(ids) if ids else None,
        excess_overlaps=int((matrix >= threshold).any(axis=0).sum() - len(result)),
    )


def endpoint(run, repair=None, mode=None):
    """Resolve the selected scene, including explicit rollback to the original export."""
    if (repair is None) != (mode is None):
        raise ValueError("Specify the repair record and branch together")
    if (run / "outcome.json").is_file():
        outcome = json.loads((run / "outcome.json").read_text())
        if repair or not outcome["scored"]:
            raise ValueError("No independently scored external scene")
        return run, "author", outcome["sha256"]
    base = json.loads((run / "delivery.json").read_text())["sha256"]
    if repair is None:
        return run, "aligned", base
    if mode not in ("full", "targeted"):
        raise ValueError("Unexpected repair mode")
    origin = json.loads((repair / "origin.json").read_text())
    if (
        origin["base"] != base
        or origin["split"] != digest(run / "split.json")
        or digest(repair / "split.json") != origin["split"]
    ):
        raise ValueError("Wrong repair origin")
    skipped = repair / "no-repair.json"
    if skipped.is_file():
        record = json.loads(skipped.read_text())
        review = json.loads((repair / "jobs/review/review.json").read_text())
        if (
            record["sha256"] != base
            or review["model"] != base
            or record["passed"] != review["passed"]
            or review["verdict"]["issues"]
            or (repair / "jobs" / mode).exists()
            or (repair / (mode + ".json")).exists()
            or "jobs/review/review.json" not in record["evidence"]
            or not valid_index(repair, record["evidence"])
        ):
            raise ValueError("Inconsistent no-repair decision")
        return run, "aligned", base
    index = json.loads((repair / (mode + "-evidence.json")).read_text())
    if mode + ".json" not in index or not valid_index(repair, index):
        raise ValueError("Incomplete repair evidence")
    selection = json.loads((repair / (mode + ".json")).read_text())
    if selection["accepted"]:
        if selection["errors"] or selection["reopened"] != selection["sha256"]:
            raise ValueError("Unverified repair")
        return repair, mode + "-quality", selection["sha256"]
    if selection["sha256"] != base:
        raise ValueError("Rollback does not match initial scene")
    return run, "aligned", base


def verify_source(run, split, data, repair=None, mode=None):
    run, role, sha = endpoint(run, repair, mode)
    recorded = json.loads((run / "split.json").read_text())
    if recorded != dict(split, layout=False) or str(data["split"]) != digest(
        run / "split.json"
    ):
        raise ValueError("Measurement and reconstructed scan differ")
    result = run / "run/results" / role
    stamp = json.loads((result / "evidence.json").read_text())
    if (
        str(data["sha"]) != sha
        or digest(run / "jobs" / role / "work/scene.glb") != sha
        or str(data["evidence"]) != digest(result / "evidence.json")
        or stamp["inputs"]["model"] != sha
        or stamp["inputs"]["split"] != str(data["split"])
        or digest(result / "rays.npz") != stamp["files"]["rays.npz"]
        or digest(result / "verified.json") != stamp["files"]["verified.json"]
    ):
        raise ValueError("Wrong model or validation for this trial")
    objects = json.loads((result / "verified.json").read_text())["objects"]
    nodes, ends, points = data["nodes"], data["ends"], data["points"]
    if (
        list(nodes) != list(objects)
        or ends.ndim != 1
        or len(ends) != len(nodes) + 1
        or ends[0] != 0
        or ends[-1] != len(points)
        or (np.diff(ends) <= 0).any()
        or points.shape != (len(points), 3)
        or not np.isfinite(points).all()
    ):
        raise ValueError("Invalid mesh partition")
    for i, key in enumerate(nodes):
        xyz = points[ends[i] : ends[i + 1]]
        if not np.allclose(
            [xyz.min(0), xyz.max(0)], objects[key]["bounds"], atol=0.0001, rtol=0
        ):
            raise ValueError(f"Wrong mesh bounds for {key}")
    return result / "rays.npz"


def held_box_depth(scan, split, boxes, rays):
    """Count correct held-out pixels inside observed boxes, independent of mesh partition."""
    stats = {key: dict(samples=0, correct=0, views=0) for key in boxes}
    with np.load(rays) as data:
        predicted = dict(zip(data["frames"], data["depth"], strict=True))
    for i in split["review_frames"]:
        for name, sha in split["frame_files"][str(i)].items():
            if digest(scan / name) != sha:
                raise ValueError("Changed held-out observations")
        record = json.loads((scan / f"frame_{i:05}.json").read_text())
        z = np.array(Image.open(scan / f"depth_{i:05}.png"), float)
        confidence = np.array(Image.open(scan / f"conf_{i:05}.png"))
        v, u = np.where((z > 100) & (z < 5000) & (confidence >= 2))
        xyz = backproject(record, z / 1000, v, u)
        correct = np.abs(np.rot90(predicted[i])[v, u] - z[v, u]) <= 50
        for key, box in boxes.items():
            inside = box.inside(xyz, eps=0.02)
            if inside.sum() >= 64:
                stats[key]["samples"] += int(inside.sum())
                stats[key]["correct"] += int(correct[inside].sum())
                stats[key]["views"] += 1
    for row in stats.values():
        row["agreement"] = row["correct"] / row["samples"] if row["samples"] else None
    return stats


def evaluate(
    scan, labels, vertices=None, run=None, clean_scan=None, repair=None, mode=None
):
    manifest = scan / "input-split.json"
    split = json.loads(manifest.read_text())
    if (
        split["dataset"] != "ARKitScenes"
        or labels.name != split["video"] + "_3dod_annotation.json"
    ):
        raise ValueError("Wrong independent annotation source")
    boxes, names = annotations(labels)
    counts = support(scan, split, boxes)
    eligibility = counts
    if "perturbation" in split:
        if (
            clean_scan is None
            or digest(clean_scan / "input-split.json") != split["perturbation"]["clean"]
        ):
            raise ValueError(
                "Supply the pristine split to lock the observable instance set"
            )
        clean = json.loads((clean_scan / "input-split.json").read_text())
        if "perturbation" in clean or clean["video"] != split["video"]:
            raise ValueError("Expected clean inputs of the same video")
        eligibility = support(clean_scan, clean, boxes)
    subset = {
        key: box for key, box in boxes.items() if eligibility[key]["views_64px"] >= 2
    }
    result = dict(
        split=digest(manifest),
        source=digest(labels),
        category=names,
        support=counts,
        total=len(boxes),
        observed=len(subset),
        observable_clean_ids=sorted(subset),
        still_observable=sum(counts[key]["views_64px"] >= 2 for key in subset),
    )
    if vertices:
        if run is None:
            raise ValueError("Supply the run directory with its delivery receipt")
        with np.load(vertices, allow_pickle=False) as data:
            rays = verify_source(run, split, data, repair, mode)
            pts, ends = data["points"], data["ends"]
            predicted = {}
            for i, key in enumerate(data["nodes"]):
                box = physical_box(pts[ends[i] : ends[i + 1]])
                if box is not None:
                    predicted[str(key)] = box
            result.update(
                unit="mesh node, class agnostic",
                held_box_depth=held_box_depth(scan, split, subset, rays),
                glb=str(data["sha"]),
                nodes=len(data["nodes"]),
                positive_volume=len(predicted),
            )
        for level in (0.25, 0.50):
            result[str(level)] = dict(
                all=match(boxes, predicted, level),
                observed=match(subset, predicted, level),
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scan", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vertices", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--clean-scan", type=Path)
    parser.add_argument("--repair", type=Path)
    parser.add_argument("--mode", choices=("full", "targeted"))
    args = parser.parse_args()
    atomic_json(
        args.output,
        evaluate(
            args.scan,
            args.labels,
            args.vertices,
            args.run,
            args.clean_scan,
            args.repair,
            args.mode,
        ),
    )
