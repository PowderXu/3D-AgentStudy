"""Measure the untouched first Vanilla export after a native replay failure, without fitting."""

import argparse
from contextlib import chdir
import os
from pathlib import Path
import signal
import time

import batch
from charges import charged
from checkpoint import atomic_json, digest
from control_window import control_path, exclusive
import finish
from finish import read
from room1_fit import expire, measure
from vanilla import CONFIG
from vanilla_six import ROOMS


def source(job, task, failure):
    if (
        task["config"] != CONFIG
        or task["condition"] != "clean"
        or digest(job / "split.json") != task["split"]
    ):
        raise ValueError("Wrong control inputs")
    if read(job / "run/fit.json") is not False or read(job / "run/workflow.json") != "vanilla":
        raise ValueError("Calibration is excluded from Vanilla")
    replay = job / "replay.json"
    if (
        failure.get("replay") != digest(replay)
        or (job / "delivery.json").exists()
        or "Source did not replay the original GLB" not in (job / "controller.log").read_text()
    ):
        raise ValueError("Requires a specific closed native replay failure")
    work = job / "jobs/room/work"
    finish.check_job(work)
    pair = read(replay)
    rebuilt = job / "jobs/rebuild/work/scene.glb"
    if digest(work / "scene.glb") != pair["source"] or digest(rebuilt) != pair["rebuilt"]:
        raise ValueError("Different editor or replay artifact")
    return work, pair


def score(study, room, budget):
    control = control_path(study)
    job = control / (room + "-vanilla")
    (task,) = [t for t in read(control / "registration.json")["plan"]["jobs"] if t["key"] == job.name]
    failure = read(job / "failure.json")
    out = study / "recovery" / job.name
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    record = dict(
        start=started,
        room=room,
        dispatch=failure["dispatch"],
        failure_record=digest(job / "failure.json"),
        evaluator=digest(__file__),
        budget=budget,
        supplementary=True,
        native_published=False,
        protocol="v3",
        split=task["split"],
        candidate="first_editor_export",
        fit=False,
    )
    atomic_json(out / "start.json", record)
    try:
        first = charged(job, task, set())
        record["first"] = first
        work, pair = source(job, task, failure)
        # "aligned" is the grouped scene input slot of the common scorer. No transform is applied.
        original = pair["source"]
        groups = digest(work / "groups.json")
        with chdir(out):
            finish.transfer(work / "scene.glb", finish.target / "scene.glb")
            finish.transfer(work / "groups.json", finish.editor / "groups.json")
            if (
                digest(finish.target / "scene.glb") != original
                or digest(finish.editor / "groups.json") != groups
            ):
                raise ValueError("Changed candidate in transit")
            record.update(sha256=original, replay=pair, groups_sha256=groups)
            atomic_json("frozen.json", record)
            record.update(measure(job, study / "inputs", original, room))
        record["scored"] = True
    except BaseException as exc:
        record.update(scored=False, error=type(exc).__name__, reason=str(exc)[:300])
        raise
    finally:
        seconds = time.time() - started
        increment = seconds * 2.24208 / 3600
        record.update(
            seconds=seconds,
            responses=0,
            instance_estimate_usd=increment,
            model_equivalent_usd=0,
            paid_api_usd=0,
            aws_billed_usd=None,
        )
        if "first" in record:
            record.update(
                cumulative_seconds=first["seconds"] + seconds,
                cumulative_observed_usd=first["cost"] + increment,
                cumulative_meter_complete=first["meter_complete"],
            )
        atomic_json(out / "recovery.json", record)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("room", choices=ROOMS)
    args = parser.parse_args()
    root = args.study.resolve(strict=True)
    signal.signal(signal.SIGALRM, expire)
    with exclusive(root) as ledger:
        if ledger != batch.check_budget(root / "ledgers/verified-current.json"):
            raise ValueError("Changed ledger")
        # No fit or model. Allow for the earlier read-only audit and worker cleanup.
        limit = min(3600, int(86400 - time.time() % 86400) - 60)
        if limit < 300:
            raise RuntimeError("Recheck the budget after UTC rollover")
        signal.alarm(limit)
        try:
            score(root, args.room, ledger)
        finally:
            signal.alarm(0)
