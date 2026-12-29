"""Read initial measurements without requiring the deferred jobs or visual reviews."""

import json
from pathlib import Path

import batch
import charges
import paired
from checkpoint import digest, valid_index
from cohort import registered_rooms
from finish import read
from matrix import order_key
from measure_batch import completed, freeze_metrics
from vanilla import PRIMARY
from vanilla_pairs import SIX_CONTROL
from vanilla_six import ROOMS


def selected_jobs(registration, plan, rooms):
    if registration == PRIMARY:
        selected = sorted(rooms, key=order_key)[:12]
        arm, suffix = "release", "release"
    elif registration == SIX_CONTROL:
        selected = ROOMS
        arm, suffix = "external", "vanilla"
    else:
        raise ValueError("Expected the primary registration or the sealed six-room control")
    tasks = {job["key"]: job for job in plan["jobs"]}
    for room in selected:
        key = f"{room}-{suffix}"
        if plan["pairs"][room][arm] != dict(job=key, endpoint="initial"):
            raise ValueError(f"Unexpected arm for {room}")
        task = tasks[key]
        if task["room"] != room or task["condition"] != "clean" or task["split"] != rooms[room]["split"]:
            raise ValueError(f"Wrong initial input for {room}")
        yield arm, task


def retained_views(job, task, failure, qc):
    """Read a frozen measurement that predates a failed native movement check."""
    folder = job / "run/results/aligned"
    proof = folder / "evidence.json"
    if digest(proof) != failure["evidence"] or digest(job / "split.json") != task["split"]:
        raise ValueError("Changed pre-failure evidence or camera split")
    evidence = read(proof)
    model = digest(job / "jobs/aligned/work/scene.glb")
    inputs = evidence["inputs"]
    if (inputs["model"] != model or inputs["split"] != task["split"]
            or inputs["groups"] != digest(job / "jobs/room/work/groups.json")
            or not {"verified.json", "metrics.json"} <= evidence["files"].keys()
            or not valid_index(folder, evidence["files"])):
        raise ValueError("Unverified pre-failure measurement")
    verified = read(folder / "verified.json")
    metrics = read(folder / "metrics.json")
    frames = {k: v for k, v in metrics["frames"].items() if v["held_out"]}
    expected = set(map(str, read(job / "split.json")["review_frames"]))
    if verified["sha"] != model or len(expected) != 20 or frames.keys() != expected:
        raise ValueError("Wrong pre-failure scenes or views")
    valid = sum(row["valid"] for row in frames.values())
    hits = sum(row["hits"] for row in frames.values())
    objects, groups = verified["objects"], verified["families"]
    row = dict(
        scored=True, published=False, failure=failure["reason"],
        candidate="measured_before_failure", measurement=digest(folder / "metrics.json"),
        evidence=failure["evidence"], sha256=model, held=metrics["held"],
        mesh_nodes=len(objects), independently_moved=sum(not o["carried"] for o in objects.values()),
        families=len(groups), families_moved=sum(g["moved"] for g in groups),
        depth_fraction=metrics["held"]["within_50mm"]["mean"],
        ssim_y=metrics["held"]["ssim_y"]["mean"], pixel_coverage=hits / valid if valid else None,
        missing={"surface_lpips_and_labels": "No native terminal for the independent audit"},
    )
    checks = None
    if valid and row["depth_fraction"] is not None and row["ssim_y"] is not None:
        checks = paired.screen(dict(row, frames=frames), qc)
    row.update(checks=checks, qualified=checks is not None and all(checks.values()))
    return row


def measurement(task, qc):
    job = Path(task["key"])
    if (job / "failure.json").is_file():
        failure = read(job / "failure.json")
        if "evidence" in failure:
            return retained_views(job, task, failure, qc)
        return dict(scored=False, qualified=False, published=False, failure=failure["reason"])

    # Reuse the sealed link. A missing measurement must be taken by the independent worker.
    directory = Path("measurements")
    link = read(directory / (job.name + ".link"))
    packet, _, result = freeze_metrics(None, task, task, directory)
    checks = paired.screen(result, qc)
    row = dict(
        scored=True, qualified=all(checks.values()), checks=checks, packet=packet,
        published=link["selection"].get("published", True), measurement=link["measurement"],
        sha256=result["sha256"], mesh_nodes=result["mesh_nodes"],
        independently_moved=result["independently_moved"],
        families=result.get("families"), families_moved=result.get("families_moved"),
        chamfer_mm=result["surface"]["chamfer_mm"], **paired.measurements(result),
    )
    if "laser" in result:
        row["laser_f1"] = result["laser"]["visible_surface"]["f1"]
    if "boxes" in result:
        boxes = result["boxes"]
        row.update(
            observable_clean=boxes["observed"],
            still_observable=boxes["still_observable"],
            all_arkit_iou25_recall=boxes["0.25"]["all"]["recall"],
            observable_arkit_iou50_recall=boxes["0.5"]["observed"]["recall"],
            excess_overlaps25=boxes["0.25"]["observed"]["excess_overlaps"],
        )
    return row


def collect():
    registration = digest("registration.json")
    record = read("registration.json")
    if batch.versions() != record["software"]:
        raise ValueError("Use the registered checkout for this arm")
    rooms = registered_rooms()["rooms"]
    attempts, outcomes, pairs = {}, {}, {}
    seen = set()
    for arm, task in selected_jobs(registration, record["plan"], rooms):
        key, room = task["key"], task["room"]
        job = Path(key)
        dispatch = read(job / "dispatch.json")
        if dispatch["exit"]:
            if not (job / "failed-usage.json").is_file() or not (job / "failure.json").is_file():
                raise ValueError(f"Unclosed failure for {key}")
        elif not (job / "terminal.json").is_file():
            raise ValueError(f"Unclosed delivery for {key}")
        if not completed(task, registration):
            raise ValueError(f"Missing receipt for {key}")
        cost = charges.charged(job, task, seen)
        attempts[key] = cost
        pairs[room] = {arm: dict(job=key, endpoint="initial")}
        outcomes[key] = dict(
            room=room, source=key, condition="clean", cost=cost["cost"],
            meter_complete=cost["meter_complete"], seconds=cost["seconds"],
            **measurement(task, rooms[room]["qc"]),
        )
    return dict(
        registration=registration, collector=digest(__file__), unique_responses=len(seen),
        analysis_files={
            name: record["software"]["benchmark/" + name]
            for name in ("candidate-inputs.json", "evaluation.json", "paired.py", "study_report.py")
        },
        arms=dict(pairs=pairs), outcomes=outcomes, attempts=attempts,
    )


if __name__ == "__main__":
    print(json.dumps(collect(), indent=2, allow_nan=False))
