"""Run a sealed study serially. Persist the submission before invoking any cloud model."""

import argparse
from datetime import datetime, timezone
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from editor_study import resources, partial_cost
from matrix import checked_inputs, schedule
from cohort import registered_rooms
from checkpoint import atomic_json, digest, file_index, valid_index
from finish import read
from instance_boxes import endpoint

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "runner"
EXTERNAL = ROOT / "benchmark/external"


def versions():
    paths = []
    for name in ("prompts", "runner", "benchmark"):
        paths.extend(
            p for p in (ROOT / name).rglob("*") if "__pycache__" not in p.parts and p.is_file()
        )
    return file_index(ROOT, sorted(paths))


def seal(data, decision):
    """Only run this after checking the development decision and the pinned external build."""
    release = read(decision)
    if release["development_complete"] is not True or release["external_scored"] is not True:
        raise ValueError("Development evidence incomplete")
    study = schedule(checked_inputs(data), release["release"])
    source = read("external-source.json")
    if not valid_index(Path("repo"), source["files"]):
        raise ValueError("Unverified upstream build")
    record = dict(
        release=release,
        software=versions(),
        upstream=digest("external-source.json"),
        plan=study,
    )
    path = Path("registration.json")
    if path.exists():
        if read(path) != record:
            raise ValueError("Registration changed")
    else:
        if any(Path(".").glob("*/dispatch.json")):
            raise ValueError("Cannot register over completed work")
        atomic_json(path, record)
    print("registration", digest(path), len(study["jobs"]), len(study["repairs"]))


def check_budget(path):
    """The operator supplies dated headroom covering both servers, idle time and open work."""
    budget = read(path)
    now = datetime.now(timezone.utc)
    if budget["utc_day"] != now.date().isoformat() or budget["subscription_only"] is not True:
        raise ValueError("Refresh daily billing and subscription verification")
    costs = [budget[key] for key in ("incurred", "in_flight", "reserved")]
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in costs):
        raise ValueError("Invalid resource allowance")
    if sum(costs) > 500 or budget["reserved"] < 2.24208 * (24 - now.hour):
        raise ValueError("Insufficient daily reservation")
    return digest(path)


def command(task, data, job):
    if "source" in task:
        parent = Path(task["source"])
        if not valid_index(parent, read(parent / "run/delivery-files.json")):
            raise ValueError("Initial delivery changed")
        return [RUNNER / "refine_room.py", parent, job, "--through", task["mode"]]
    room = task["room"]
    raw = data / "converted" / registered_rooms()["rooms"][room]["location"]
    if task["condition"] != "clean":
        raw = data / "dev/stress-15" / room / task["condition"]
    manifest = raw / "input-split.json"
    if digest(manifest) != task["manifest"]:
        raise ValueError("Wrong input before dispatch")
    settings = task["config"]
    if settings is None:
        split = job / "approved.json"
        atomic_json(split, dict(read(manifest), layout=False))
        if digest(split) != task["split"]:
            raise ValueError("Different clean split supplied to comparison")
        return [EXTERNAL / "trial.py", raw, split, job]
    args = [
        RUNNER / "run.py",
        raw,
        manifest,
        job,
        "--editor-packet",
        settings["packet"],
        "--workflow",
        settings["workflow"],
    ]
    if not settings["fit"]:
        args.append("--no-fit")
    return args


def verified_endpoint(task, job):
    if "source" in task:
        parent = Path(task["source"])
        selected = endpoint(parent, job, task["mode"])
        docs = [job / "origin.json", job / "accounting.json"]
        if (job / "no-repair.json").exists():
            docs.append(job / "no-repair.json")
        else:
            docs.extend([job / "targeted.json", job / "targeted-evidence.json"])
    else:
        if digest(job / "split.json") != task["split"]:
            raise ValueError("Unexpected submitted split")
        selected = endpoint(job)
        cfg = task["config"]
        if cfg is None:
            summary = read(job / "outcome.json")
            if not summary["meter_complete"] or summary["usage"]["receipt_sha256"] != digest(
                job / "meter.json"
            ):
                raise ValueError("Incomplete external accounting")
            docs = [job / "outcome.json", job / "meter.json"]
        else:
            for key, filename in (
                ("packet", "editor-packet"),
                ("workflow", "workflow"),
                ("fit", "fit"),
            ):
                if read(job / "run" / (filename + ".json")) != cfg[key]:
                    raise ValueError("Unexpected experimental condition")
            if not valid_index(job, read(job / "run/delivery-files.json")):
                raise ValueError("Delivery evidence missing")
            docs = [job / "delivery.json", job / "run/delivery-files.json"]
    folder, role, sha = selected
    evidence = folder / "run/results" / role / "evidence.json"
    if (
        digest(folder / "jobs" / role / "work/scene.glb") != sha
        or read(evidence)["inputs"]["model"] != sha
    ):
        raise ValueError("Endpoint differs from selected bytes")
    proofs = [*docs, evidence, folder / "jobs" / role / "work/scene.glb"]
    proofs.extend(job.glob("jobs/*/receipt.json"))
    if not all(path.is_file() and not path.is_symlink() for path in proofs):
        raise ValueError("Missing or indirect records")
    return dict(sha256=sha, role=role, records=file_index(Path("."), proofs))


def failure_receipts(job, task, state):
    """Record observed charges. Credentials, quota and unfinished accounting need inspection."""
    if "source" in task:
        roles = ("review", "targeted", "targeted-review")
    elif task["config"] is None:
        roles = ("layout", "native")
    elif task["config"]["workflow"] == "routed":
        roles = ("survey", "planner", "room")
    else:
        roles = ("survey", "builder", "room")
    report = partial_cost(job, state, roles)
    report["elapsed_s"] = state["end"] - state["start"]
    report["meter_complete"] = False
    atomic_json(job / "failed-usage.json", report)


def close_attempt(task, job, registration):
    """Can be re-entered after an interrupted verification. Never launches a model."""
    marker = job / "terminal.json"
    state = read(job / "dispatch.json")
    if state["task"] != task or state["registration"] != registration:
        raise ValueError("Mismatched dispatch")
    if "exit" not in state:
        raise RuntimeError(f"Check running attempt {job}, no resubmission")
    failed = job / "failure.json"
    if state["exit"]:
        if not (job / "failed-usage.json").exists():
            failure_receipts(job, task, state)
        if not failed.exists():
            raise RuntimeError(f"Preserve {job} and its partial receipts for failure review")
        failure = read(failed)
        if (
            marker.exists()
            or failure["dispatch"] != digest(job / "dispatch.json")
            or failure["usage"] != digest(job / "failed-usage.json")
            or not failure["reason"].strip()
            or failure["terminal_method_failure"] is not True
        ):
            raise ValueError("Missing evidence for terminal failure")
        return
    if failed.exists():
        raise ValueError("Successful attempt marked as failed")
    result = verified_endpoint(task, job)
    record = dict(registration=registration, dispatch=digest(job / "dispatch.json"), result=result)
    if marker.exists():
        if read(marker) != record:
            raise ValueError(f"Changed existing result: {job}")
        return
    atomic_json(marker, record)
    print(job, "verified", result["role"], result["sha256"], flush=True)


def run_one(task, data, registration, budget, queued, *, initialize=None):
    job = Path(task["key"])
    if digest("registration.json") != registration:
        raise ValueError("Registration changed after dispatch")
    if (job / "dispatch.json").is_file():
        return close_attempt(task, job, registration)
    if "source" in task and (Path(task["source"]) / "failure.json").exists():
        if job.exists():
            raise ValueError("Repair started despite missing initial delivery")
        print(job, "not attempted due to failed initial delivery", flush=True)
        return
    if job.exists():
        raise RuntimeError(f"Inspect {job} before resuming. No automatic resubmission.")
    if versions() != read("registration.json")["software"]:
        raise ValueError("Runner changed after registration")
    resources()
    allowance = check_budget(budget)
    job.mkdir()
    atomic_json(job / "reservation.json", read(budget))
    if digest(budget) != allowance:
        raise ValueError("Budget changed during authorization")
    args = command(task, data, job)
    state = dict(
        task=task, queued=queued, start=time.time(), budget=allowance, registration=registration
    )
    atomic_json(job / "dispatch.json", state)
    if initialize is not None:
        initialize(job)
    print(job, "start", state["start"], flush=True)
    with (job / "gpu.csv").open("x") as gpu, (job / "controller.log").open("x") as log:
        tracker = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-l",
                "3",
            ],
            stdout=gpu,
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-u", *args],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            state.update(exit=proc.returncode, end=time.time())
            atomic_json(job / "dispatch.json", state)
        finally:
            tracker.terminate()
            tracker.wait()
    close_attempt(task, job, registration)


def run(data, registration, budget):
    if digest("registration.json") != registration:
        raise ValueError("Wrong authorization digest")
    record = read("registration.json")
    if digest("external-source.json") != record["upstream"] or versions() != record["software"]:
        raise ValueError("Different local or upstream software")
    queue = Path("queued")
    if not queue.exists():
        queue.write_text(str(time.time()))
    queued = float(queue.read_text())
    plan = record["plan"]
    for task in [*plan["jobs"], *plan["repairs"].values()]:
        run_one(task, data, registration, budget, queued)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seal", type=Path)
    group.add_argument("--run")
    parser.add_argument("--budget", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with Path("queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.seal:
            seal(args.data.resolve(), args.seal)
        else:
            if not args.budget:
                parser.error("--run requires --budget")
            run(args.data.resolve(), args.run, args.budget)
