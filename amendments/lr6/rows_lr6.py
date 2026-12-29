"""Reconcile frozen job receipts once and assemble a portable numerical study table."""

import argparse
from pathlib import Path

import batch
from lr6 import schedule
import charges
import paired
from checkpoint import atomic_json, digest
from cohort import registered_rooms
from finish import read
from holdout import verdict
from measure_batch import completed, freeze_metrics


def endpoint_row(base, task, rooms, increments, ratings, seen):
    job = Path(task["key"])
    source = Path(base["key"])
    lineage = [source] if job == source else [source, job]
    used = [increments[p.name] for p in lineage if p.name in increments]
    row = dict(
        room=base["room"],
        source=source.name,
        condition=base["condition"],
        meter_complete=all(item["meter_complete"] for item in used),
        seconds=sum(item["seconds"] for item in used),
        cost=sum(item["cost"] for item in used),
        scored=False,
        qualified=False,
        published=False,
    )
    for directory in lineage:
        failure = directory / "failure.json"
        if failure.is_file():
            return dict(row, failure=read(failure)["reason"], failed_job=directory.name)
    if len(used) != len(lineage):
        raise ValueError("Unaccounted attempt")
    directory = Path("measurements")
    # Revalidate the terminal evidence without invoking the metric or model workers.
    link = read(directory / (job.name + ".link"))
    path = directory / (link["selected"] + ".json")
    if digest(path) != link["measurement"]:
        raise ValueError("Assessment changed")
    key, _, metrics = freeze_metrics(None, task, base, directory)
    if key not in ratings:
        folder = Path("ratings") / key
        rating = charges.rating(folder, seen)
        checked = verdict(
            (folder / "jobs/holdout/work/last.txt").read_text(), set(map(int, metrics["frames"]))
        )
        if rating["rating"] != checked:
            raise ValueError("Rating differs from the frozen model response")
        ratings[key] = rating
    status = link["selection"]
    checks = paired.screen(metrics, rooms[base["room"]]["qc"])
    row.update(
        scored=True,
        qualified=all(checks.values()),
        published=status.get("published", True),
        checks=checks,
        packet=key,
        sha256=metrics["sha256"],
        candidate=status["candidate"],
        measurement=link["measurement"],
        mesh_nodes=metrics["mesh_nodes"],
        independently_moved=metrics["independently_moved"],
        families=metrics.get("families"),
        families_moved=metrics.get("families_moved"),
        chamfer_mm=metrics["surface"]["chamfer_mm"],
        **paired.measurements(metrics),
        **ratings[key]["rating"]["scores"],
    )
    if "laser" in metrics:
        row["laser_f1"] = metrics["laser"]["visible_surface"]["f1"]
    if "boxes" in metrics:
        boxes = metrics["boxes"]
        row.update(
            still_observable=boxes["still_observable"],
            observable_clean=boxes["observed"],
            all_arkit_iou25_recall=boxes["0.25"]["all"]["recall"],
            observable_arkit_iou50_recall=boxes["0.5"]["observed"]["recall"],
            excess_overlaps25=boxes["0.25"]["observed"]["excess_overlaps"],
        )
    return row


def collect(registration):
    if digest("registration.json") != registration:
        raise ValueError("Wrong registration")
    record = read("registration.json")
    if batch.versions() != record["software"]:
        raise ValueError("Use the registered software to verify terminal jobs")
    plan = record["plan"]
    rooms = registered_rooms()["rooms"]
    bases = {task["key"]: task for task in plan["jobs"]}
    increments, ratings, outcomes = {}, {}, {}
    seen = set()
    for task in schedule():
        job = Path(task["key"])
        parent = bases[task.get("source", job.name)]
        if "source" in task and (Path(parent["key"]) / "failure.json").exists():
            if job.exists():
                raise ValueError("Unexpected repair of failed build")
        else:
            if not completed(task, registration):
                raise ValueError(f"Unfinished attempt {job}")
            increments[job.name] = charges.charged(job, task, seen)
        outcomes[job.name] = endpoint_row(parent, task, rooms, increments, ratings, seen)
    # Keep every 3DHome room. The 18 out-of-scope arms are absent, not failures.
    for pair in plan["pairs"].values():
        if pair["external"]["job"] not in outcomes:
            del pair["external"]
    return dict(
        registration=registration,
        scope_files={
            name: digest(Path(__file__).with_name(name))
            for name in ("lr6.py", "measure_lr6.py", "rows_lr6.py", "report_lr6.py")
        },
        analysis_files={
            name: record["software"]["benchmark/" + name]
            for name in ("candidate-inputs.json", "evaluation.json", "paired.py", "study_report.py")
        },
        attempts=increments,
        outcomes=outcomes,
        assessments=ratings,
        unique_responses=len(seen),
        arms={k: plan[k] for k in ("pairs", "ablations", "robustness", "repairs")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("registration")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = collect(args.registration)
    if args.output.exists() and read(args.output) != result:
        raise ValueError("Keep the original table for comparison")
    atomic_json(args.output, result)
    print("unique production and review responses", result["unique_responses"], digest(args.output))
