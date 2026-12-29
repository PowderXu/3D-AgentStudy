"""Seal a separate six-room control without changing the original 24-room record."""

import argparse
import os
from pathlib import Path

import vanilla
from checkpoint import digest
from finish import read

PARENT = "4b02d5edfe567c67c2cef5940ce50c3ebf86f9b4cc49abc12109adacd2f0abfd"
ROOMS = (
    "mushroom-kokko",
    "arkit-42444953",
    "arkit-45663149",
    "replica-room1",
    "replica-room2",
    "mushroom-honka",
)


def restrict(original):
    plan = original["plan"]
    jobs = [job for job in plan["jobs"] if job["room"] in ROOMS]
    if tuple(job["room"] for job in jobs) != ROOMS:
        raise ValueError("Missing, reordered or duplicate six-room control")
    pairs = {room: plan["pairs"][room] for room in ROOMS}
    return dict(
        original,
        original_control=PARENT,
        selection=digest(__file__),
        plan=dict(jobs=jobs, pairs=pairs, repairs={}, ablations={}, robustness={}),
    )


def registration(formal, data):
    parent = Path.cwd().parent / "registered"
    source = parent / "registration.json"
    if Path.cwd().name != "paired-six" or digest(source) != PARENT:
        raise ValueError("Use the paired-six directory beside the original registration")
    if set(parent.iterdir()) != {source}:
        raise ValueError("Inspect existing work in the 24-room control before dispatch")
    original = vanilla.registration(formal, data)
    if original != read(source):
        raise ValueError("Control environment differs from the 24-room registration")
    return restrict(original)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("formal", type=Path)
    parser.add_argument("data", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seal", action="store_true")
    mode.add_argument("--run", metavar="SIX_SHA256")
    parser.add_argument("--budget", type=Path)
    args = parser.parse_args()
    if bool(args.run) != bool(args.budget):
        parser.error("Only --run takes a reviewed --budget")
    formal, data = args.formal.resolve(strict=True), args.data.resolve(strict=True)
    record = registration(formal, data)
    if args.seal:
        vanilla.seal(record)
    else:
        vanilla.run(formal, data, record, args.run, args.budget.resolve(strict=True))
