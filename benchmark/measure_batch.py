"""Measure sealed, terminal jobs. Only --review can submit subscription evaluations."""

import argparse
from contextlib import chdir
import fcntl
import os
from pathlib import Path

import batch
from checkpoint import atomic_json, digest, valid_index
from finish import read
from final_metrics import evaluate, selection
from holdout import packet, review
from instance_boxes import endpoint


def freeze_metrics(data, task, base, directory):
    """Use the exact endpoint. A rollback reuses the original measurement and its evidence."""
    job = Path(task["key"])
    run = Path(base["key"])
    repair = None if job == run else job
    mode = task.get("mode")
    selected, role, sha = endpoint(run, repair, mode)
    frames = selected / "run/results" / role
    record = read(job / "terminal.json")["result"]
    if role != record["role"] or sha != record["sha256"]:
        raise ValueError("Selection differs from the terminal receipt")
    path = directory / (selected.name + ".json")
    receipt = directory / (selected.name + ".sha256")
    if not path.exists():
        if data is None or receipt.exists():
            raise ValueError("Lost frozen metric file")
        if selected != job:
            raise ValueError("Missing original measurement on rollback")
        result = evaluate(run, repair, mode, data, base["room"])
        atomic_json(path, result)
        atomic_json(receipt, digest(path))
    if read(receipt) != digest(path):
        raise ValueError("Changed measurement")
    result = read(path)
    if (
        result["scene"] != base["room"]
        or result["sha256"] != sha
        or result["split"] != base["split"]
        or result["evidence"] != digest(frames / "evidence.json")
        or not valid_index(frames, read(frames / "evidence.json")["files"])
    ):
        raise ValueError("Wrong measurement or modified evidence")
    key, _, _ = packet(frames, result)
    link = dict(
        job=job.name,
        terminal=digest(job / "terminal.json"),
        selected=selected.name,
        selection=selection(run, role, repair),
        measurement=digest(path),
        packet=key,
    )
    destination = directory / (job.name + ".link")
    if destination.exists() and read(destination) != link:
        raise ValueError("Frozen assessment link changed")
    if not destination.exists():
        atomic_json(destination, link)
        print(job, "measured", selected, sha, flush=True)
    return key, frames, result


def completed(task, registration):
    job = Path(task["key"])
    if not any((job / filename).is_file() for filename in ("terminal.json", "failure.json")):
        return False
    batch.close_attempt(task, job, registration)
    return True


def measure(data, registration, budget):
    if digest("registration.json") != registration:
        raise ValueError("Wrong registration")
    record = read("registration.json")
    if batch.versions() != record["software"]:
        raise ValueError("Use the registered version for assessment")
    directory = Path("measurements")
    directory.mkdir(exist_ok=True)
    tasks = record["plan"]["jobs"]
    bases = {task["key"]: task for task in tasks}
    pending = []
    archive = Path("ratings").resolve()
    packets = {}
    for task in [*tasks, *record["plan"]["repairs"].values()]:
        parent = task.get("source", task["key"])
        if "source" in task and (Path(parent) / "failure.json").exists():
            if Path(task["key"]).exists():
                raise ValueError("Unexpected work after failed parent")
            continue
        if not completed(task, registration):
            pending.append(task["key"])
            continue
        if (Path(task["key"]) / "failure.json").exists():
            continue
        key, folder, result = freeze_metrics(data, task, bases[parent], directory)
        packets.setdefault(key, (folder, result))
    print("unique review packets", len(packets), "pending jobs", len(pending), flush=True)
    if budget is None:
        return
    if pending:
        raise ValueError("Wait for the entire modeling and repair queue before reviewing")
    # Rating order contains neither method nor room identifiers. Reuse identical image sets.
    for key in sorted(packets):
        if not (archive / key / "rating.json").exists():
            batch.resources()
            batch.check_budget(budget)
        folder, result = packets[key]
        with chdir(Path.cwd()):
            checked = review(folder.resolve(), result, archive, prepare_only=False)
        if checked != key:
            raise ValueError("Review packet changed")
        print("reviewed", key, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("registration")
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--budget", type=Path)
    args = parser.parse_args()
    if args.review != bool(args.budget):
        parser.error("Use --review and --budget together for post-freeze assessment")
    with Path("measurement.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        measure(args.data.resolve(), args.registration, args.budget)
