"""Register and run the raw-view editor against the 24 original clean release inputs."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import batch
from checkpoint import atomic_json, digest
from cohort import registered_rooms
from finish import read

PRIMARY = "f6524ee080836c6ce9b10896b8b5a2bcc7307427fd997d54588ace710089644c"
# Sorted file index after applying vanilla.diff to the registered 2a6e76c tree.
SOFTWARE = "5d72967021568f9ddf833498b0b03d6c0c8a18c2d30fa75f776b1ac7ef2129d1"
CONFIG = dict(packet="standard", workflow="vanilla", fit=False, repair="none")


def registration(formal, data):
    parent = formal / "registration.json"
    if digest(parent) != PRIMARY:
        raise ValueError("Different primary registration")
    original = read(parent)
    software = batch.versions()
    if hashlib.sha256(json.dumps(software, sort_keys=True).encode()).hexdigest() != SOFTWARE:
        raise ValueError("Use the isolated, patched control checkout")
    rooms = registered_rooms()["rooms"]
    jobs, pairs = [], {}
    for task in original["plan"]["jobs"]:
        room = task["room"]
        if task["key"] != original["plan"]["pairs"][room]["release"]["job"]:
            continue
        row = rooms[room]
        manifest = data / "converted" / row["location"] / "input-split.json"
        if (
            task["condition"] != "clean"
            or task["split"] != row["split"]
            or task["manifest"] != row["manifest"]
            or digest(manifest) != row["manifest"]
        ):
            raise ValueError(f"Changed release input for {room}")
        split = dict(read(manifest), layout=False)
        train, held = split["model_frames"], split["review_frames"]
        if not train or len(held) != 20 or len(set(train + held)) != len(train + held):
            raise ValueError(f"Invalid camera partition for {room}")
        encoded = json.dumps(split, indent=2, allow_nan=False).encode()
        if hashlib.sha256(encoded).hexdigest() != task["split"]:
            raise ValueError(f"Different submitted split for {room}")
        key = room + "-vanilla"
        jobs.append(dict(task, key=key, config=CONFIG))
        pairs[room] = {"external": dict(job=key, endpoint="initial")}
    if len(jobs) != 24 or pairs.keys() != rooms.keys():
        raise ValueError("Expected exactly one clean control per registered room")
    plan = dict(jobs=jobs, pairs=pairs, repairs={}, ablations={}, robustness={})
    return dict(primary=PRIMARY, control=digest(__file__), software=software, plan=plan)


def seal(record):
    path = Path("registration.json")
    if path.exists():
        if read(path) != record:
            raise ValueError("Preserve the existing registration")
    else:
        if any(Path(".").iterdir()):
            raise ValueError("Register in an empty control directory")
        atomic_json(path, record)
    print("Vanilla registration", digest(path), len(record["plan"]["jobs"]), flush=True)


def run(formal, data, record, expected, budget):
    # Never queue behind a running controller. A live or interrupted attempt is not retried.
    if digest("registration.json") != expected or read("registration.json") != record:
        raise ValueError("Verify the sealed Vanilla registration")
    with ExitStack() as locks:
        for root, mode in ((formal, "r"), (Path.cwd(), "a")):
            for name in ("queue.lock", "measurement.lock"):
                stream = locks.enter_context((root / name).open(mode))
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        batch.check_budget(budget)
        queued = Path("queued")
        if not queued.exists():
            queued.write_text(str(time.time()))
        start = float(queued.read_text())
        for task in record["plan"]["jobs"]:
            batch.run_one(task, data, expected, budget, start)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("formal", type=Path)
    parser.add_argument("data", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seal", action="store_true")
    mode.add_argument("--run", metavar="VANILLA_SHA256")
    parser.add_argument("--budget", type=Path)
    args = parser.parse_args()
    if bool(args.run) != bool(args.budget):
        parser.error("--run requires a reviewed --budget and --seal takes none")
    formal, data = args.formal.resolve(), args.data.resolve()
    record = registration(formal, data)
    if args.seal:
        seal(record)
    else:
        run(formal, data, record, args.run, args.budget.resolve())
