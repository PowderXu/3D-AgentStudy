"""Independent v3 scoring of a frozen supplement. No dispatch or candidate selection."""
import argparse
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

import final_metrics
import finish
import perceptual
import surface
from checkpoint import atomic_json, digest, file_index, valid_index
from contacts import contacts
from fit.scene_io import Scene
from score import compare, measure, valid_crop

HERE = Path(__file__).resolve().parent
VERIFY = HERE / "preview_blender.py"


def motion(rows):
    tested = [row for row in rows if row["moved"] is not None and "missing" not in row]
    resets = [row for row in rows if row["reset"] is not None]
    return dict(total=len(rows), tested=len(tested), moved=sum(row["moved"] for row in tested),
                resets=len(resets), restored=sum(row["reset"] for row in resets))


def optional(result, key, calculate):
    """Keep the observations that are available. Never convert a missing value to zero."""
    if result.get(key) is not None:
        return
    try:
        result[key] = calculate()
        result["missing"].pop(key, None)
    except TimeoutError:
        raise
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, subprocess.CalledProcessError, TypeError, IndexError) as exc:
        result[key] = None
        result["missing"][key] = f"{type(exc).__name__}: {exc}"


def partial_views(folder, meta, sha, missing):
    """Same depth mask as runner.score when one RGB image is unavailable."""
    with np.load(folder / "rays.npz") as rays:
        if str(rays["sha256"]) != sha:
            raise ValueError("GLB and projections differ")
        predictions = dict(zip(rays["frames"], rays["depth"], strict=True))
    frames = {}
    for frame in meta["review_frames"]:
        pred = predictions[frame]
        with Image.open(f"raw/depth_{frame:05}.png") as image:
            observed = np.rot90(np.asarray(image), -1)
        with Image.open(f"raw/conf_{frame:05}.png") as image:
            valid = (np.rot90(np.asarray(image), -1) >= 2) & (observed > 100) & (observed < 5000)
        hits = (pred[valid] > 0) & (pred[valid] < 65535)
        errors = np.abs(pred.astype(float) - observed)[valid]
        row = dict(held_out=True, valid=int(valid.sum()), hits=int(hits.sum()),
                   correct=int((errors <= 50).sum()),
                   median_hit_mm=float(np.median(errors[hits])) if hits.any() else None,
                   within_50mm=float((errors <= 50).mean()) if len(errors) else None)
        try:
            row.update(compare(folder, frame))
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            missing[f"rgb-{frame}"] = str(exc)
        frames[str(frame)] = row
    summarize(folder, frames)


def summarize(folder, frames):
    held = {}
    for key in ("within_50mm", "ssim_y", "psnr"):
        values = [row[key] for row in frames.values() if row.get(key) is not None]
        held[key] = dict(mean=float(np.mean(values)) if values else None,
                         scored=len(values), total=len(frames))
    if not held["ssim_y"]["scored"]:
        raise ValueError("No measurable camera render")
    atomic_json(folder / "metrics.json", dict(frames=frames, held=held))


def partial_lpips(scan, folder, frames, inputs, prior=None):
    """Retain the original split identity and publish exactly which RGB pairs were measured."""
    import torch

    scores = dict(prior["frames"]) if prior else {}
    metric = perceptual.network()
    for key, row in frames.items():
        if key in scores or "ssim_y" not in row:
            continue
        frame = int(key)
        camera = finish.read(scan / f"frame_{frame:05}.json")
        with Image.open(folder / f"frame-{frame}.png") as image:
            target = image.convert("RGB")
        with Image.open(scan / f"frame_{frame:05}.jpg") as image:
            photo = image.convert("RGB").resize(target.size, Image.Resampling.LANCZOS)
        a, b = valid_crop(photo, target, camera.get("valid_rect_depth"))
        with torch.inference_mode():
            scores[key] = float(metric(perceptual.tensor(a), perceptual.tensor(b)).item())
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("Nonfinite perceptual measurement")
    return dict(model=inputs["model"], split=inputs["split"], evidence=digest(folder / "evidence.json"),
                backbone=perceptual.BACKBONE, head=perceptual.HEAD,
                frames=scores, mean=float(np.mean(list(scores.values()))))


def reuse(frozen, inputs, folder):
    """Copy only verified readback evidence. No path into a primary trial is accepted."""
    ref = frozen["resume_scores"]
    if Path(ref["directory"]).name != ref["directory"] or ref["directory"] in ("", ".", ".."):
        raise ValueError("Invalid recovery directory")
    base = Path.cwd().parent / ref["directory"]
    path = base / "recovery.json"
    if base.is_symlink() or digest(path) != ref["receipt"]:
        raise ValueError("Changed prior recovery")
    receipt = finish.read(path)
    measurement = base / "measurement.json"
    if (not receipt["scored"] or receipt["dispatch"] != frozen["dispatch"]
            or digest(measurement) != receipt["measurement"]):
        raise ValueError("Invalid previous measurement")
    prior = finish.read(measurement)
    source = base / folder
    evidence = source / "evidence.json"
    if digest(evidence) != prior["evidence"] or prior["sha256"] != inputs["model"]:
        raise ValueError("Wrong readback evidence")
    index = finish.read(evidence)
    if (any(inputs[k] != index["inputs"][k] for k in ("model", "split", "groups", "scoring"))
            or not valid_index(source, index["files"])):
        raise ValueError("Changed readback input or output")
    for name in index["files"]:
        if Path(name).name != name:
            raise ValueError("Invalid evidence path")
        if name not in ("metrics.json", "render-errors.json"):
            finish.transfer(source / name, folder / name)
    inputs["previous_measurement"] = receipt["measurement"]
    return prior


def readback(role, views):
    with Path("readback.log").open("x") as log:
        subprocess.run([Path(os.environ["BLENDER_DIR"]) / "blender", "-b", "--factory-startup",
                        "--offline-mode", "--disable-autoexec", "-t", "4", "--python-exit-code", "1",
                        "-P", VERIFY, "--", finish.code, role, *views],
                       check=True, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)


def evaluate(data, role):
    start = time.monotonic()
    frozen = finish.read("frozen.json")
    room = frozen["room"]
    split = Path("split.json")
    row, scan, clean = final_metrics.registered_scan(data, room, split)
    groups = Path("jobs/room/work/groups.json")
    model = Path("jobs") / role / "work/scene.glb"
    inputs = dict(model=digest(model), split=digest(split), groups=digest(groups),
                  frozen=digest("frozen.json"), verifier=digest(VERIFY), evaluator=digest(__file__),
                  scoring=finish.scoring_version())
    if (inputs["model"] != frozen["sha256"] or frozen["protocol"] != "v3"
            or inputs["groups"] != frozen["groups_sha256"] or inputs["split"] != frozen["split"]
            or Path("raw").resolve(strict=True) != scan.resolve(strict=True)):
        raise ValueError("Wrong supplemental candidate or input")
    meta = finish.read(split)
    if not all(valid_index(scan, files) for files in meta["frame_files"].values()):
        raise ValueError("Changed scan")
    folder = Path("run/results") / role
    folder.mkdir(parents=True)
    prior = None
    if "resume_scores" in frozen:
        prior = reuse(frozen, inputs, folder)
        missing_views = [
            k for k, v in prior["frames"].items()
            if "ssim_y" not in v and not (folder / f"frame-{k}.png").is_file()
        ]
        if missing_views:
            readback(role, missing_views)
    else:
        readback(role, [])
    return score(data, row, scan, clean, role, room, inputs, meta, folder, start, prior)


def extend_views(folder, prior):
    """Earlier sensor and movement measurements remain immutable across repairs."""
    missing = prior["missing"].copy()
    frames = prior["frames"]
    for key, row in frames.items():
        if "ssim_y" in row:
            continue
        try:
            row.update(compare(folder, int(key)))
            missing.pop(f"rgb-{key}", None)
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            missing[f"rgb-{key}"] = str(exc)
    summarize(folder, frames)
    return missing


def bind_author(result):
    """Identify the already measured external scene for the frozen instance-box selector."""
    if result["endpoint"] != "author" or not result["frames"] or Path("outcome.json").exists():
        raise ValueError("Wrong or repeated author endpoint")
    atomic_json("outcome.json", dict(sha256=result["sha256"], scored=True, supplemental=True,
                                     published=False, evidence=result["evidence"]))


def score(data, row, scan, clean, role, room, inputs, meta, folder, start, prior=None):
    model = Path("jobs") / role / "work/scene.glb"
    groups = Path("jobs/room/work/groups.json")
    split = Path("split.json")
    verified = finish.read(folder / "verified.json")
    if (verified["sha"] != inputs["model"] or digest(model) != inputs["model"]
            or digest(groups) != inputs["groups"] or digest(split) != inputs["split"]
            or digest("frozen.json") != inputs["frozen"]):
        raise ValueError("Candidate changed during supplemental readback")
    if prior:
        missing = extend_views(folder, prior)
    else:
        missing = {}
        try:
            measure(folder, meta)
        except TimeoutError:
            raise
        except (OSError, KeyError, ValueError):
            if not all(valid_index(scan, files) for files in meta["frame_files"].values()):
                raise ValueError("Changed scan")
            partial_views(folder, meta, inputs["model"], missing)
    evidence = folder / "evidence.json"
    atomic_json(evidence, dict(inputs=inputs, files=file_index(folder, folder.iterdir())))
    metrics = finish.read(folder / "metrics.json")
    frames = {k: v for k, v in metrics["frames"].items() if v["held_out"]}
    if set(frames) != set(map(str, meta["review_frames"])):
        raise ValueError("Wrong held views")
    pixels = sum(v["valid"] for v in frames.values())
    nodes = motion(verified["objects"].values())
    result = dict(scene=room, endpoint=role, sha256=inputs["model"], split=inputs["split"],
                  evidence=digest(evidence), protocol="v3", held=metrics["held"], frames=frames,
                  mesh_nodes=nodes["total"], independently_moved=nodes["moved"], node_tests=nodes,
                  materials=verified["materials"], missing_images=verified["missing_images"],
                  pixel_coverage=sum(v["hits"] for v in frames.values()) / pixels if pixels else None,
                  missing=missing)
    if prior:
        for key in ("contacts", "surface", "lpips", "boxes", "laser", "independent_depth"):
            if key in prior:
                result[key] = prior[key]
    if not pixels:
        result["missing"]["pixel_coverage"] = "No valid reference depth"
    if role == "aligned":
        families = motion(verified["families"])
        result.update(families=families["total"], families_moved=families["moved"], group_tests=families)
        optional(result, "contacts", lambda: contacts(finish.read(groups), Scene(model).meshes))
    else:
        result["missing"]["group_tests"] = "No declared support groups"
        bind_author(result)

    def geometry():
        depth = surface.evaluate(scan, split, folder, model)
        if any(any(frames[k][field] != v for field, v in view.items()) for k, view in depth["frames"].items()):
            result["independent_depth"] = depth["frames"]
            result["missing"]["verified_depth"] = "Depth measurements disagree. Report separately."
        return depth["visible_surface"]

    optional(result, "surface", geometry)
    available = result["held"]["ssim_y"]["scored"]
    if result.get("lpips") and len(result["lpips"]["frames"]) < available:
        first = result.pop("lpips")
        optional(result, "lpips", lambda: partial_lpips(scan, folder, frames, inputs, first))
        if result["lpips"] is None:
            result["lpips"] = first
    elif available < len(frames):
        optional(result, "lpips", lambda: partial_lpips(scan, folder, frames, inputs))
    else:
        optional(result, "lpips", lambda: perceptual.evaluate(perceptual.network(), scan, split, folder, model))
    if row["source"] == "arkit":
        optional(result, "boxes", lambda: final_metrics.measure_instances(
            data, row, scan, clean, model, folder, Path.cwd(), None, None))
    if row["location"].startswith("mushroom/"):
        def laser():
            extra = surface.evaluate(scan, split, folder, model, data / "faro-linked" / clean.name)
            if extra["reference_archive"] != finish.read(final_metrics.HERE / "reference-audit.json")["archive_sha256"]:
                raise ValueError("Wrong laser source")
            return extra
        optional(result, "laser", laser)
    result["diagnostic_seconds"] = time.monotonic() - start
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("role", choices=("aligned", "author"))
    args = parser.parse_args()
    if Path("measurement.json").exists():
        raise FileExistsError("Preserve the original assessment")
    atomic_json("measurement.json", evaluate(args.data, args.role))
