"""Rank object proposals with the training cameras, following the Atrium V9/V10 approach."""

import os
from pathlib import Path
import signal
import subprocess
import time

import cv2
import numpy as np

from checkpoint import atomic_json, digest
from finish import read
from fit.scene_io import B


def observations(work, key, item):
    cameras = read(work / "cameras.json")
    views = []
    for name, info in item.get("masks", {}).items():
        if not info["usable"] or name not in cameras:
            continue
        mask = cv2.imread(f"run/scan/{key}-{name}.png", 0)
        # Evaluate in landscape coordinates, with the registered calibration.
        mask = cv2.resize(np.rot90(mask), (256, 192), interpolation=cv2.INTER_AREA) > 127
        if not mask.any():
            continue
        camera = cameras[name]
        matrix = np.asarray(camera["K"]) @ np.linalg.inv(camera["c2w"])[:3]
        matrix[:2] *= 256 / 1920
        depth = cv2.imread(str(work / f"depth_{int(name):05}.png"), -1)
        conf = cv2.imread(str(work / f"conf_{int(name):05}.png"), -1)
        views.append((int(name), matrix, mask, np.where(conf >= 2, depth * 0.001, 0.0)))
    return views


def score(world, views):
    points = world @ B
    scores = []
    for _, matrix, mask, depth in views:
        projected = points @ matrix[:, :3].T + matrix[:, 3]
        if (projected[:, 2] < 0.05).any():
            scores.append(0.0)
            continue
        xy = np.rint(projected[:, :2] / projected[:, 2:]).astype("i")
        guess = np.zeros_like(mask, dtype=np.uint8)
        cv2.fillConvexPoly(guess, cv2.convexHull(xy), 1)
        iou = (guess & mask).sum() / (guess | mask).sum()
        x, y = xy.T
        valid = (x >= 0) & (x < 256) & (y >= 0) & (y < 192)
        x, y = x[valid], y[valid]
        gap = depth[y, x] - projected[valid, 2]
        supported = mask[y, x] & (depth[y, x] > 0.1) & (depth[y, x] < 5)
        agreement = (supported / (1 + (gap / 0.025) ** 2)).sum() / len(points)
        scores.append(float(iou + 0.48 * agreement))
    return float(np.mean(scores))


def fit(vertices, points, views):
    """Test yaw and scale against visible extents. These are initial guesses for the editor."""
    if len(points) < 5 or not views:
        return None
    lo, hi = np.percentile(points, [2, 98], axis=0)
    if np.min(hi - lo) < 0.001:
        return None
    v = vertices.reshape(-1, 3)
    step = max(1, len(v) // 1200)
    best = None
    for angle in np.arange(8) * np.pi / 4:
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        turned = v @ rot
        span = np.ptp(turned, axis=0)
        if span.min() < 1e-8:
            continue
        scale = (hi - lo) / span
        shift = lo - turned.min(axis=0) * scale
        value = score(turned[::step] * scale + shift, views)
        if best is None or value > best["score"]:
            best = dict(score=value, yaw_rad=float(angle), scale=scale.tolist(), shift=shift.tolist())
    return best


def rank_mesh(path, points, views):
    from fit.scene_io import Scene

    try:
        model = Scene(path)
        vertices = np.vstack([mesh.v for mesh in model.meshes.values()])
        return fit(vertices, points, views)
    except (KeyError, IndexError, ValueError, TypeError):
        # Unsupported GLB layouts remain available for visual inspection in Blender.
        return None


def film_hint(work, views):
    """Single-layer color/transmission prior. A smooth backdrop only approximates incident light."""
    if len(views) < 2:
        return None
    samples = []
    for frame, _, mask, _ in views:
        image = cv2.imread(str(work / f"frame_{frame:05}.jpg"))
        rgb = cv2.resize(image, (256, 192), interpolation=cv2.INTER_AREA)[:, :, ::-1] / 255.0
        bg = cv2.GaussianBlur(rgb, (15, 15), 4)
        samples.append((rgb[mask], bg[mask]))
    target, backdrop = (np.vstack(group) for group in zip(*samples))
    a, b = [x - x.mean(axis=0) for x in (target, backdrop)]
    variance = np.sum(b * b)
    if variance < 1e-6:
        return None
    tau = float(np.clip(np.sum(a * b) / variance, 0, 0.95))
    tint = np.clip((target - tau * backdrop).mean(axis=0) / (1 - tau), 0, 1)
    return dict(transmission=tau, tint_srgb=tint.tolist(), frames=[v[0] for v in views])


def run_bounded(command, folder, env, log, seconds):
    # The solver starts child simulations. Do not release the GPU lock with any still running.
    with subprocess.Popen(command, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT,
                          start_new_session=True) as proc:
        try:
            return proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            return None


def simulate(folder):
    """Generate a fresh bank of crumpled paper sheets using the installed Uncrumple solver."""
    root = Path("/opt/dlami/nvme/atrium-v8-1216-1222")
    code = root / "cloth_data_generation/transfer/generate_batch.py"
    python = root / "sim/bin/python"
    bank = folder / "sheets.npz"
    record = folder / "simulation.json"
    if record.is_file():
        prior = read(record)
        if "bank" not in prior:
            return []
        if digest(bank) != prior["bank"]:
            raise ValueError("Changed simulation bank")
    else:
        if digest(code) != "3b515a15557d8b16a0315d506005645147e73dacc954b6f2f50b92846afb78b2":
            raise ValueError("Unexpected simulation code")
        args = [str(python), "-u", str(code), "--n", "18", "--jobs", "3",
                "--seed0", "10500", "--nx", "64", "--material", "paper",
                "--loading", "scrunch", "--outdir", "bank",
                "--sample-args=--yield-curvature 50 --edge-ke 200 --crease-soften 0.1 "
                "--settle 0.28 --drag 10 --bend-scale-res --device cuda:0 --snapshots 1"]
        env = dict(os.environ, WARP_CACHE_PATH=str((folder / "warp").resolve()),
                   PYTHONPATH="", PATH=f"{python.parent}:{os.environ['PATH']}", OMP_NUM_THREADS="2")
        pack = """from pathlib import Path
import h5py, numpy as np
sheets=[]
for path in sorted(Path("bank").glob("*.h5")):
    with h5py.File(path) as file:
        p=file["final_grid"][:]
        if np.isfinite(p).all():
            sheets.append(p)
np.savez_compressed("sheets.npz", sheets=np.stack(sheets))
"""
        info = dict(start=time.time(), command=args, code=digest(code))
        with (folder / "simulation.log").open("x") as log:
            for command, limit in ((args, 480), ([str(python), "-c", pack], 30)):
                status = run_bounded(command, folder, env, log, limit)
                if status != 0:
                    info.update(exit=status, timeout=status is None)
                    break
            else:
                info.update(exit=0, bank=digest(bank))
        atomic_json(record, dict(info, end=time.time()))
        if info["exit"] != 0:
            return []
    with np.load(bank) as pack:
        return pack["sheets"]


def choose_sheet(work, key, points, views, bank):
    best = None
    for index, grid in enumerate(bank):
        guess = fit(grid, points, views)
        if guess and (best is None or guess["score"] > best["score"]):
            best = dict(guess, index=index)
    if best:
        name = f"sheet-{key}.npy"
        np.save(work / name, bank[best["index"]])
        best.update(asset=name, sha256=digest(work / name))
    return best
