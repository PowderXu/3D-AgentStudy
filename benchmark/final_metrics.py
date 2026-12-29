"""Score the exact saved endpoint. This process never supplies measurements to editors."""

import argparse
from pathlib import Path
import os
import subprocess
import tempfile
import time

import cohort
import instance_boxes
import perceptual
import surface
from checkpoint import atomic_json, digest, valid_index
from contacts import contacts
from fit.scene_io import Scene
from finish import scoring_version
from report import read

HERE = Path(__file__).resolve().parent


def registered_scan(data, name, split):
    table = cohort.registered_rooms()
    row = table["rooms"][name]
    clean = data / "converted" / row["location"]
    if digest(clean / "input-split.json") != row["manifest"]:
        raise ValueError("Clean inputs changed")
    condition = read(split).get("perturbation")
    if condition:
        mode = condition["mode"]
        expected = cohort.registered_stress()["variants"][name][mode]
        scan = data / "dev/stress-15" / name / mode
        if digest(scan / "input-split.json") != expected["manifest"]:
            raise ValueError("Wrong perturbation")
    else:
        scan = clean
        if digest(split) != row["split"]:
            raise ValueError("Unexpected clean split")
    if read(split) != dict(read(scan / "input-split.json"), layout=False):
        raise ValueError("Unregistered inputs")
    return row, scan, clean


def measure_instances(data, row, scan, clean, model, results, run, repair, mode):
    labels = data / "arkit" / clean.name / (clean.name + "_3dod_annotation.json")
    expected = row["qc"]["reference"]
    if digest(labels) != expected["labels"]:
        raise ValueError("Annotation source mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        vertices = Path(tmp) / "vertices.npz"
        subprocess.run(
            [
                Path(os.environ["BLENDER_DIR"]) / "blender",
                "-b",
                "--factory-startup",
                "--offline-mode",
                "--disable-autoexec",
                "-t",
                "2",
                "--python-exit-code",
                "1",
                "-P",
                HERE / "mesh_vertices.py",
                "--",
                model,
                results / "verified.json",
                vertices,
            ],
            stdout=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            check=True,
        )
        counts = instance_boxes.evaluate(scan, labels, vertices, run, clean, repair, mode)
    if counts["observed"] != expected["observable"] or counts["total"] != expected["total"]:
        raise ValueError("Changed annotation denominator")
    return counts


def selection(run, role, repair):
    if role == "author":
        outcome = read(run / "outcome.json")
        if outcome["published"] != (outcome["candidate"] == "published"):
            raise ValueError("Inconsistent external publication status")
        return dict(
            candidate=outcome["candidate"],
            published=outcome["published"],
            meter_complete=outcome["meter_complete"],
            outcome=digest(run / "outcome.json"),
        )
    if repair is None:
        return dict(candidate="initial")
    if (repair / "no-repair.json").is_file():
        return dict(candidate="no_action", review_passed=read(repair / "no-repair.json")["passed"])
    return dict(candidate="rollback" if role == "aligned" else "repaired")


def evaluate(run, repair=None, mode=None, data=None, name=None):
    location, role, sha = instance_boxes.endpoint(run, repair, mode)
    return measure_scene(location, role, sha, data, name, run, repair, mode)


def measure_scene(location, role, sha, data, name, run=None, repair=None, mode=None):
    """Measure a verified scene. Unselected diagnostics have no delivery or box attribution."""
    start = time.time()
    if run is None and (role != "candidate-quality" or data is None):
        raise ValueError("Expected an isolated candidate readback")
    split = location / "split.json"
    model = location / "jobs" / role / "work/scene.glb"
    folder = location / "run/results" / role
    proof = read(folder / "evidence.json")
    groups = location / "jobs/room/work/groups.json"
    if (
        digest(model) != sha
        or digest(split) != proof["inputs"]["split"]
        or digest(groups) != proof["inputs"]["groups"]
        or not valid_index(folder, proof["files"])
        or not {"metrics.json", "verified.json", "rays.npz"}.issubset(proof["files"])
    ):
        raise ValueError("Unverified model, view set or group declaration")
    if data is None:
        # Office and Tea Room only. No out-of-cohort runs enter the benchmark.
        from external.stage import DEVELOPMENT

        if name or digest(split) not in DEVELOPMENT:
            raise ValueError("Expected a pinned development scan")
        scan = (run / "raw").resolve(strict=True)
        row = None
    else:
        if proof["inputs"]["scoring"] != scoring_version():
            raise ValueError("Formal scoring software differs from the readback")
        row, scan, clean = registered_scan(data, name, split)
    score = read(folder / "metrics.json")
    reopened = read(folder / "verified.json")
    held = {k: v for k, v in score["frames"].items() if v["held_out"]}
    surface_scores = surface.evaluate(scan, split, folder, model)
    views = surface_scores["frames"]
    if held.keys() != views.keys() or any(
        any(held[k][field] != v for field, v in view.items()) for k, view in views.items()
    ):
        raise ValueError("Independent held depth scores disagree")
    pixels = sum(v["valid"] for v in held.values())
    if not pixels:
        raise ValueError("No scorable depth")
    result = dict(
        scene=name,
        selection=selection(run, role, repair) if run is not None else dict(candidate="diagnostic"),
        endpoint=role,
        sha256=sha,
        split=digest(split),
        evidence=digest(folder / "evidence.json"),
        scorer=proof["inputs"]["scoring"],
        held=score["held"],
        frames=held,
        pixel_coverage=sum(v["hits"] for v in held.values()) / pixels,
        mesh_nodes=len(reopened["objects"]),
        independently_moved=sum(not o["carried"] for o in reopened["objects"].values()),
        materials=reopened["materials"],
        surface=surface_scores["visible_surface"],
        lpips=perceptual.evaluate(perceptual.network(), scan, split, folder, model),
    )
    if role != "author":
        result.update(
            families=len(reopened["families"]),
            families_moved=sum(g["moved"] for g in reopened["families"]),
            contacts=contacts(read(groups), Scene(model).meshes),
        )
    if run is not None and row and row["source"] == "arkit":
        result["boxes"] = measure_instances(
            data, row, scan, clean, model, folder, run, repair, mode
        )
    if row and row["location"].startswith("mushroom/"):
        faro = data / "faro-linked" / clean.name
        extra = surface.evaluate(scan, split, folder, model, faro)
        if extra["reference_archive"] != read(HERE / "reference-audit.json")["archive_sha256"]:
            raise ValueError("Wrong laser source")
        result["laser"] = extra
    result["diagnostic_seconds"] = time.time() - start
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repair", type=Path)
    parser.add_argument("--mode", choices=("full", "targeted"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--scene")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Keep the original measurement")
    result = evaluate(args.run, args.repair, args.mode, args.data, args.scene)
    atomic_json(args.output, result)
    print(result["sha256"], result["held"], digest(args.output))
