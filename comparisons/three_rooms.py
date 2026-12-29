"""Seal and run only the three selected cases. Never resume the old dispatch loop."""

import argparse
from contextlib import ExitStack, chdir
import fcntl
import os
from pathlib import Path
import subprocess
import time

import batch
from checkpoint import atomic_json, digest, file_index, valid_index
from cohort import registered_rooms
from finish import check_job, read, transfer

PRIMARY = "f6524ee080836c6ce9b10896b8b5a2bcc7307427fd997d54588ace710089644c"
VANILLA = "5a035bcfb0115a8cb8e2a17bff5202bff6ff6048896be63f2bd272d863640201"
ROOMS = ("arkit-42444953", "mushroom-honka", "replica-room1")
FIRST = "4327b5a32d945cb8e560df3f8b6243c742b3b48933a9a9d8b501e7a79e6c3787"
HONKA = "mushroom-honka-routed"


def honka_checkpoint(study):
    """Reuse the completed perception and planner only, before any asset or editor work."""
    old = study / "trio-04/runs" / HONKA
    pins = {
        "dispatch.json": "2c74292c0a9af6f3138a1dfa2214963d8a43e4f9a993d27b747563489d1b7126",
        "jobs/planner/receipt.json": "8922a466be49f8162866fd28bc7bf6aaee74efc3118a964e426ce470b5080f1f",
        "jobs/survey/receipt.json": "96f39a1406c2b235ddb41fd3cd866d7125612c52bac45fb8ffbe1e6df279d5bb",
        "run/scan/inventory.json": "d44a895801b7859c25ec1759489fc14bd3329ac1c3a4971d04bf2128e6be5311",
    }
    if (digest(old.parent / "registration.json") != FIRST or not valid_index(old, pins)
            or read(old / "run/discovery.json")["status"] != "complete"
            or any((old / f).exists() for f in ("jobs/room/start", "run/assets", "terminal.json"))):
        raise ValueError("Different or already consumed discovery checkpoint")
    files = [old / "run/discovery.json", old / "run/survey.lock", old / "run/survey-rejected.json"]
    files.extend((old / "run/scan").iterdir())
    for role in ("survey", "planner"):
        job = old / "jobs" / role
        check_job(job / "work")
        files.extend(job / f for f in ("start", "end", "input.json", "receipt.json", "lock",
                                       "events.jsonl", "status.log"))
        files.extend((job / "work").rglob("*"))
        files.extend((job / "account/sessions").rglob("rollout*.jsonl"))
    dispatch = read(old / "dispatch.json")
    return dict(files=file_index(old, files), dispatch=pins["dispatch.json"],
                failed_usage=digest(old / "failed-usage.json"),
                active_seconds=dispatch["end"] - dispatch["start"])


def restore(study, job, checkpoint):
    old = study / "trio-04/runs" / HONKA
    if job.name != HONKA or honka_checkpoint(study) != checkpoint:
        raise ValueError("Unexpected recovery attempt")
    for name in checkpoint["files"]:
        transfer(old / name, job / name)
    if not valid_index(job, checkpoint["files"]):
        raise ValueError("Incomplete perception handoff")
    for role in ("survey", "planner"):
        check_job(job / "jobs" / role / "work")
    atomic_json(job / "resumed.json", checkpoint)


def tasks(original):
    jobs = []
    for room in ROOMS:
        key = room + "-release"
        source, = [job for job in original["jobs"] if job["key"] == key]
        if source["room"] != room or source["condition"] != "clean":
            raise ValueError("Only original clean splits are eligible")
        build = room + "-routed"
        config = dict(packet="tools", workflow="routed", fit=True, repair="targeted")
        jobs.append(dict(source, key=build, config=config))
        jobs.append(dict(key=build + "-targeted", source=build, mode="targeted"))
    return jobs


def registration(study, resume=False):
    formal = study / "formal"
    source = formal / "registration.json"
    control = study / "comparisons/vanilla-7beff4ab/paired-six/registration.json"
    if digest(source) != PRIMARY or digest(control) != VANILLA:
        raise ValueError("Unexpected parent cohort")
    jobs = tasks(read(source)["plan"])
    cohort = registered_rooms()["rooms"]
    for task in jobs[::2]:
        room = task["room"]
        manifest = study / "inputs/converted" / cohort[room]["location"] / "input-split.json"
        split = formal / ("lr-" + room) / "split.json"
        data = read(manifest)
        train, held = data["model_frames"], data["review_frames"]
        if (
            digest(manifest) != task["manifest"] or digest(split) != task["split"]
            or read(split) != dict(data, layout=False) or len(held) != 20
            or not train or len(set(train + held)) != len(train + held)
        ):
            raise ValueError(f"Changed evidence for {room}")
    record = dict(
        primary=PRIMARY, vanilla=VANILLA, controller=digest(__file__),
        software=batch.versions(), plan=dict(jobs=jobs)
    )
    if resume:
        prior = study / "trio-04/runs" / HONKA
        if jobs[2]["key"] != HONKA or jobs[2]["split"] != digest(prior / "split.json"):
            raise ValueError("Changed Honka registration")
        record["resume"] = honka_checkpoint(study)
        record["plan"]["jobs"] = jobs[2:]
    return record


def run(study, record, expected):
    from replay_audit import audit

    budget = study / "ledgers/verified-current.json"
    if digest("registration.json") != expected or read("registration.json") != record:
        raise ValueError("The code or the authorized schedule changed")
    with ExitStack() as stack:
        for root in (study / "formal", study / "comparisons/vanilla-7beff4ab/paired-six", Path.cwd()):
            for name in ("queue.lock", "measurement.lock"):
                lock = stack.enter_context((root / name).open("a" if root == Path.cwd() else "r"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.run(["pgrep", "-x", "nvidia-smi"], stdout=subprocess.DEVNULL).returncode != 1:
            raise RuntimeError("GPU accounting still active")
        batch.check_budget(budget)
        batch.resources()
        queued = Path("queued")
        if not queued.exists():
            queued.write_text(str(time.time()))
        start = float(queued.read_text())
        for task in record["plan"]["jobs"]:
            if task["key"] == HONKA and "resume" in record:
                batch.run_one(task, study / "inputs", expected, budget, start,
                              initialize=lambda job: restore(study, job, record["resume"]))
            else:
                batch.run_one(task, study / "inputs", expected, budget, start)
            if "source" in task:
                base, repair = Path(task["source"]), Path(task["key"])
                if (repair / "terminal.json").is_file():
                    with chdir(base):
                        audit("jobs/room/work/scene.glb", "jobs/rebuild/work/scene.glb")
                    if (repair / "jobs/targeted/rebuild.json").is_file():
                        with chdir(repair):
                            audit("jobs/targeted/work/candidate.glb",
                                  "jobs/targeted-replay/work/candidate.glb")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("--resume-honka", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seal", action="store_true")
    mode.add_argument("--run")
    args = parser.parse_args()
    study = args.study.resolve(strict=True)
    record = registration(study, args.resume_honka)
    if args.seal:
        if any(Path(".").iterdir()):
            raise ValueError("Seal in a new empty directory")
        atomic_json("registration.json", record)
        print(digest("registration.json"))
    else:
        run(study, record, args.run)
