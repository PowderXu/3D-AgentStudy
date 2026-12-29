"""Screen converted benchmark inputs before running any systems. No predicted scene is read."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

import instance_boxes
import perturb
from prepare_arkit import atomic_json, digest

HERE = Path(__file__).parent
ACTIVITY_KINECT = "7e5633939473a49bb54bb2e36652238e24a688edbb4efc251ca8cfe634dc9853"
SUBSET = {"arkit": 2, "mushroom": 2, "replica": 1}
LOCK = "46765bc1f2b1d91a0ec0efc26518d90f6c1a35bfbcc7ecbd5f61b62858c17140"
STRESS_LOCK = "f0e03ad940e21964cc2d571961dab4dd6456a6336fd49b08e99f78adb0632cf4"


def candidates():
    screen = json.loads((HERE / "input-screen.json").read_text())
    replace = screen["replacement"]
    held_back = {replace["excluded"], *replace["attempts"][:-1]}
    for name, row in screen["data"].items():
        if name in held_back:
            continue
        category = "arkit" if row["visit"] is not None else "mushroom"
        yield category, name, category, row["sha256"], row["visit"]
    yield "mushroom", "activity", "kinect-upright", ACTIVITY_KINECT, None
    for r in json.loads((HERE / "replica-audit.json").read_text())["scenes"]:
        yield "replica", r["scene"], "replica", r["split_sha256"], None


def camera_screen(folder, meta):
    train, held = meta["model_frames"], meta["review_frames"]
    if len(set(train + held)) != len(train) + len(held) or len(held) != 20:
        raise ValueError("Review frames are missing or overlap the input")
    if set(meta["frame_files"]) != set(map(str, train + held)):
        raise ValueError("Unexpected frame in the manifest")
    ratios, poses, photos = [], [], []
    for i in train + held:
        image, camera, depth, confidence = (
            f"frame_{i:05}.jpg",
            f"frame_{i:05}.json",
            f"depth_{i:05}.png",
            f"conf_{i:05}.png",
        )
        files = meta["frame_files"][str(i)]
        if set(files) != {image, camera, depth, confidence} or any(
            digest(folder / f) != v for f, v in files.items()
        ):
            raise ValueError(f"Corrupt input {folder.name}/{i}")
        photos.append(files[image])
        row = json.loads((folder / camera).read_text())
        pose = np.array(row["cameraPoseARFrame"]).reshape(4, 4)
        if (
            not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=0.001)
            or np.linalg.det(pose[:3, :3]) < 0
        ):
            raise ValueError("Invalid rigid transform")
        poses.append(pose)
        if i in held:
            z = np.array(Image.open(folder / depth))
            c = np.array(Image.open(folder / confidence))
            x, y, w, h = row["valid_rect_depth"]
            valid = (z > 100) & (z < 5000) & (c >= 2)
            ratios.append(float(valid[y : y + h, x : x + w].mean()))
    n = len(train)
    if set(photos[:n]).intersection(photos[n:]):
        raise ValueError("Repeated image between splits")
    poses = np.stack(poses)
    if np.median(poses[:n, 1, 0]) > -0.5:
        raise ValueError("Invalid survey orientation")
    distance = np.linalg.norm(poses[n:, None, :3, 3] - poses[None, :n, :3, 3], axis=-1)
    angle = poses[n:, :3, 2] @ poses[:n, :3, 2].T
    repeats = (distance <= 0.1) & (angle >= np.cos(np.deg2rad(5)))
    fractions = np.array(ratios)
    return dict(
        modeling=n,
        held=len(held),
        near_pairs=int(repeats.sum()),
        held_valid_median=float(np.median(fractions)),
        held_over_10pct=int(sum(fractions >= 0.1)),
        trajectory_length_m=float(np.linalg.norm(np.diff(poses[:n, :3, 3], axis=0), axis=1).sum()),
    )


def screen(root, output):
    rooms = {}
    visits = set()
    for family, name, directory, expected, visit in candidates():
        folder = root / "converted" / directory / name
        manifest = folder / "input-split.json"
        if digest(manifest) != expected:
            raise ValueError(f"Unapproved input {name}")
        meta = json.loads(manifest.read_text())
        if meta.get("layout") or "perturbation" in meta:
            raise ValueError("Expected raw sensors without a supplied layout")
        qc = camera_screen(folder, meta)
        if qc["modeling"] != (180 if family == "replica" else 56):
            raise ValueError("Wrong number of modeling observations")
        problems = []
        if qc["near_pairs"]:
            problems.append("near-duplicate views")
        if qc["held_valid_median"] < 0.2 or qc["held_over_10pct"] < 16:
            problems.append("insufficient held-out sensor coverage")
        if family == "mushroom":
            audit = meta["evaluation_only"]
            qc["cross_track"] = audit["cross_track"]
            qc["registration_p95_mm"] = audit["registration_p95_mm"]
            if max(qc["registration_p95_mm"]) > 150 or qc["cross_track"]["with_overlap"] < 16:
                problems.append("registration sensitivity")
        if family == "arkit":
            if visit in visits:
                raise ValueError("Repeated capture visit")
            visits.add(visit)
            labels = root / "arkit" / name / (name + "_3dod_annotation.json")
            stats = instance_boxes.evaluate(folder, labels)
            atomic_json(output / (name + "-boxes.json"), stats)
            qc["reference"] = dict(
                labels=stats["source"],
                total=stats["total"],
                observable=stats["observed"],
                evidence=digest(output / (name + "-boxes.json")),
            )
        # This is the exact serialization runner.run.freeze_inputs writes with layout disabled.
        frozen = json.dumps(dict(meta, layout=False), indent=2, allow_nan=False).encode()
        key = family + "-" + name
        rooms[key] = dict(
            source=family,
            location=directory + "/" + name,
            visit=visit,
            manifest=expected,
            split=hashlib.sha256(frozen).hexdigest(),
            qc=qc,
            flags=problems,
        )
        print(key, problems, flush=True)
    if len(visits) != 10 or len(rooms) != len(set(r["split"] for r in rooms.values())):
        raise ValueError("Duplicate or missing rooms")
    return rooms


def select(rooms):
    chosen = []
    for family, count in SUBSET.items():
        pool = [k for k, r in rooms.items() if r["source"] == family and not r["flags"]]
        if len(pool) < count:
            raise ValueError("Insufficient unflagged rooms for the fixed subset")
        order = sorted(pool, key=lambda k: hashlib.sha256(("20261220/" + k).encode()).digest())
        chosen.extend(order[:count])
    return chosen


def registered_rooms():
    lock = HERE / "candidate-inputs.json"
    if digest(lock) != LOCK:
        raise ValueError("Candidate list changed")
    table = json.loads(lock.read_text())
    if select(table["rooms"]) != table["subset"]:
        raise ValueError("Unexpected subgroup")
    return table


def registered_stress():
    registered = HERE / "robustness-inputs.json"
    if digest(registered) != STRESS_LOCK:
        raise ValueError("Perturbation list changed")
    expected = json.loads(registered.read_text())
    if (
        expected["clean"] != LOCK
        or expected["seed"] != perturb.SEED
        or expected["converter"] != digest(perturb.__file__)
    ):
        raise ValueError("Perturbation policy changed")
    return expected


def prepare_robustness(root, output):
    table = registered_rooms()
    expected = registered_stress()
    version = expected["converter"]
    variations = {}
    for name in table["subset"]:
        scene = table["rooms"][name]
        clean = root / "converted" / scene["location"]
        source = clean / "input-split.json"
        if digest(source) != scene["manifest"]:
            raise ValueError("Pristine scan differs from screening")
        original = json.loads(source.read_text())
        for mode in perturb.MODES:
            folder = output / name / mode
            manifest = folder / "input-split.json"
            stamp = folder / "conversion.json"
            if not folder.exists():
                sha = perturb.build(clean, folder, mode)
                atomic_json(stamp, dict(manifest=sha, converter=version))
            sha = expected["variants"][name][mode]["manifest"]
            if digest(manifest) != sha or json.loads(stamp.read_text()) != dict(
                manifest=sha, converter=version
            ):
                raise ValueError("Uncommitted or modified conversion")
            meta = json.loads(manifest.read_text())
            condition = meta["perturbation"]
            train = original["model_frames"]
            retained = perturb.subset(train) if mode == "half" else train
            lights = [train[i] for i in np.linspace(0, len(train) - 1, 3, dtype=int)]
            if (
                condition["mode"] != mode
                or condition["seed"] != perturb.SEED
                or condition["clean"] != scene["manifest"]
                or meta["model_frames"] != retained
                or meta["lighting_frames"] != lights
                or not set(lights).issubset(retained)
                or meta["review_frames"] != original["review_frames"]
                or any(
                    meta["frame_files"][str(i)] != original["frame_files"][str(i)]
                    for i in original["review_frames"]
                )
            ):
                raise ValueError("Wrong variant or altered evaluation views")
            qc = camera_screen(folder, meta)
            if scene["source"] == "arkit":
                labels = root / "arkit" / clean.name / (clean.name + "_3dod_annotation.json")
                counts = instance_boxes.evaluate(folder, labels, clean_scan=clean)
                reference = scene["qc"]["reference"]
                if (
                    counts["source"] != reference["labels"]
                    or counts["observed"] != reference["observable"]
                ):
                    raise ValueError("Unexpected clean annotation set")
                qc["observable_clean"] = counts["observed"]
                qc["observable_after"] = counts["still_observable"]
                atomic_json(output / f"{name}-{mode}-boxes.json", counts)
            variants = variations.setdefault(name, {})
            variants[mode] = dict(manifest=digest(manifest), qc=qc)
            print(name, mode, qc["modeling"], flush=True)
    if variations != expected["variants"]:
        raise ValueError("Perturbation measurements differ from registration")
    return expected


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--robustness", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.robustness:
        result = prepare_robustness(args.root, args.output)
        path = args.output / "robustness.json"
    else:
        scanned = screen(args.root, args.output)
        result = dict(rooms=scanned, subset=select(scanned))
        path = args.output / "cohort.json"
    atomic_json(path, result)
    print(path, digest(path))
