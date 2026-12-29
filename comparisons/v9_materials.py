"""Fit the authored lighting and glass from modeling data only. No scoring inputs."""

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.optimize import minimize

from checkpoint import atomic_json, digest, file_index
from finish import read
from fit.scene_io import Scene
import pane_fit


def panels(root):
    folder = root / "modeling"
    work = folder / "jobs/room/work"
    scene = Scene(folder / "draft.glb")
    routes = read(work / "routing-used.json")
    observations = read(work / "observations.json")
    with np.load(root / "modeling_raster.npz") as archive:
        raster = dict(archive)
    if set(raster["ids"]) != set(map(int, read(work / "cameras.json"))):
        raise ValueError("Raster and modeling views disagree")
    info, panes, missing = {}, {}, {}
    for key, node in read(work / "graph.json").items():
        if node["route"] != "transparent":
            continue
        try:
            names = routes.get(key, {}).get("meshes", [])
            pane = pane_fit.samples(scene, raster, folder, key, observations[key], names)
        except ValueError as error:
            missing[key] = str(error)
            continue
        panes[key] = pane
        info[key] = dict(name=pane["name"], material=pane["material"],
                         frames=[r["frame"] for r in pane["rays"]])
    ids = raster["ids"]
    lights = [int(i) for i in ids[np.linspace(0, len(ids)-1, 10, dtype=int)]]
    return dict(lights=lights, panes=info), panes, missing


def luminance(path):
    rgb = cv2.imread(str(path))
    if rgb is None:
        raise FileNotFoundError(path)
    image = cv2.resize(rgb, (384, 288), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(image.mean(2), (7, 7), 1.4)


def photo(work, i):
    confidence = cv2.imread(str(work / f"conf_{i:05}.png"), -1)
    depth = cv2.imread(str(work / f"depth_{i:05}.png"), -1)
    mask = (confidence > 0) & (depth > 100) & (depth < 5000)
    valid = cv2.resize(mask.astype("uint8"), (384, 288), interpolation=cv2.INTER_NEAREST) > 0
    return luminance(work / f"frame_{i:05}.jpg"), valid


def solve_powers(basis, target):
    """Standard display transform with the fixed -0.82 exposure from room_render."""
    def objective(power):
        linear = np.maximum(0, basis[..., 0] + basis[..., 1:] @ power) * (2 ** -0.82)
        srgb = np.where(linear <= 0.0031308, 12.92*linear, 1.055 * linear**(1/2.4) - 0.055)
        error = (255 * srgb.clip(0, 1)).mean(1) - target
        return np.sqrt(24**2 + error**2).mean() + 0.11 * np.square(np.log(power)).sum()

    start = np.ones(basis.shape[-1] - 1)
    result = minimize(objective, start, method="L-BFGS-B", bounds=[(0.22, 3.0)] * len(start))
    if not result.success:
        raise ValueError(result.message)
    return result.x


def illumination(work, directory, frames):
    import OpenEXR

    lights = ["Dome", "StudyLamp0", "StudyLamp1", "StudyLamp2"]
    basis, target = [], []
    for i in frames:
        image, mask = photo(work, i)
        file = OpenEXR.File(str(directory / f"{i}.exr"))
        layers = {k.split(".")[-1]: v.pixels[:, :, :3] for part in range(len(file.parts))
                  for k, v in file.channels(part).items()}
        columns = [layers["Combined_" + name] for name in lights]
        stack = np.stack([layers["Combined"] - sum(columns), *columns], axis=-1)
        basis.append(stack[mask][::16])
        target.append(image[mask][::16])
    powers = solve_powers(np.vstack(basis).astype(float), np.concatenate(target))
    atomic_json(directory / "powers.json", dict(powers=dict(zip(lights, powers.tolist()))))


def actual_fit(work, directory, frames):
    errors = []
    for i in frames:
        image, mask = photo(work, i)
        if not mask.any():
            continue
        values = []
        for prefix in ["", "solved-"]:
            render = luminance(directory / f"{prefix}{i}.png")
            values.append(float(np.abs(image - render)[mask].mean()))
        errors.append(values)
    before, after = np.mean(errors, axis=0)
    return dict(frames=frames, before=before, after=after, use_solved=bool(after < before),
                **read(directory / "powers.json"))


def run(root, stage):
    work = root / "modeling/jobs/room/work"
    settings, panes, rejected = panels(root)
    directory = root / "plates"
    plan = root / "passes.json"
    if stage == "setup":
        atomic_json(plan, settings)
        return
    if read(plan) != settings:
        raise ValueError("Unexpected modeling views or changed panes")
    if stage == "lights":
        illumination(work, directory, settings["lights"])
        return

    import torch
    torch.set_num_threads(2)
    start = time.time()
    lighting = actual_fit(work, directory, settings["lights"])
    results = {}
    for key, pane in panes.items():
        folder = directory / key
        data = pane_fit.observations(pane, work, folder)
        panel = dict(settings["panes"][key], prior=pane["prior"])
        for mode in ("shared", "dual"):
            try:
                path = folder / (mode + ".npz")
                solved = pane_fit.fit(pane, data, mode == "dual", path)
                panel[mode] = dict(solved, sha256=digest(path))
            except ValueError as error:
                panel[mode] = dict(unavailable=str(error))
        results[key] = panel
    inputs = file_index(root, [root / "modeling/draft.glb", work / "cameras.json",
                               work / "graph.json", work / "routing-used.json", plan])
    record = dict(inputs=inputs, lights=lighting, panes=results, unavailable=rejected,
                  start=start, end=time.time())
    atomic_json(root / "materials.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("setup", "lights", "solve"))
    args = parser.parse_args()
    run(args.root, args.stage)
