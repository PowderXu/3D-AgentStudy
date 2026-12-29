"""One cold trial of the research adaptation. Preserve billed failures and unpublished previews."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from stage import HERE, layout_policy, stage
from audit import usage, verify_coverage
from checkpoint import atomic_json, digest, valid_index, isolate_partial
from finish import read, readback, transfer


def scope(job, action):
    outcome = job / (action + ".json")
    if outcome.exists() and action != "acceptance":
        result = read(outcome)
        if "exit" not in result:
            raise RuntimeError(f"Inspect {job}/{action} before resuming")
        return result["exit"]
    result = {"start": time.time()}
    atomic_json(outcome, result)
    with (job / (action + ".log")).open("a" if action == "acceptance" else "x") as log:
        proc = subprocess.run(
            ["bash", HERE / "scope.sh", job.name, action],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
    result.update(end=time.time(), exit=proc.returncode)
    atomic_json(outcome, result)
    return proc.returncode


def assess(job, report):
    scene = job / "work/runs/sample"
    pipeline = scene / ".litereality/pipeline.json"
    if not pipeline.is_file():
        raise RuntimeError("No external pipeline record")
    stages = read(pipeline)["stages"]
    report["stages"] = {
        k: dict(
            status=v["status"], seconds=v.get("duration_seconds"), error=v.get("error")
        )
        for k, v in stages.items()
    }
    published = stages.get("publish", {}).get("status") == "completed"
    author = scene / "realism_authoring"
    options = [
        ("preview", author / "room_preview/Room.glb"),
        ("seed", scene / "scene_init/scene_stage/room_init/room_preview/Room.glb"),
    ]
    if published and report["native_exit"] == 0:
        checked = digest(options[0][1])
        report["native_acceptance"] = scope(job, "acceptance")
        if checked != digest(options[0][1]):
            raise ValueError("Published GLB changed during verification")
        report["published"] = report["native_acceptance"] == 0
    elif (author / "room/Room.py").is_file():
        report["rebuild_exit"] = scope(job, "freeze")
        if report["rebuild_exit"] == 0:
            rebuilt = author / "frozen_preview"
            if digest(author / "room/Room.py") != digest(rebuilt / "build_room.py"):
                raise ValueError("Rebuilt scene differs from the final author source")
            options.insert(0, ("unpublished_rebuild", rebuilt / "Room.glb"))
    if report["published"] and not options[0][1].is_file():
        raise ValueError("Native publication has no matching GLB")
    for label, path in options:
        if path.is_file():
            if path.is_symlink() or not path.resolve().is_relative_to(scene.resolve()):
                raise ValueError("Invalid export location")
            report["candidate"] = "published" if report["published"] else label
            report["source"] = str(path.relative_to(job))
            break
    else:
        raise RuntimeError("No whole-room export")
    sha = digest(path)
    dest = job / "jobs/author"
    if not (dest / "receipt.json").exists():
        isolate_partial(dest)
        transfer(path, dest / "work/scene.glb")
        atomic_json(dest / "receipt.json", dict(artifacts={"scene.glb": sha}))
    (job / "jobs/room/work").mkdir(parents=True, exist_ok=True)
    atomic_json(job / "jobs/room/work/groups.json", [])
    if digest(dest / "work/scene.glb") != sha:
        raise ValueError("Different frozen artifacts")
    root = Path.cwd()
    try:
        os.chdir(job)
        info = readback("author")
        scores = read("run/results/author/metrics.json")
        report.update(
            sha256=sha,
            held=scores["held"],
            meshes=len(info["objects"]),
            groups_assessed=False,
        )
    finally:
        os.chdir(root)


def trial(raw, split, job, report):
    split = split.resolve(strict=True)
    policy = layout_policy(split)
    if policy != "inferred":
        raise ValueError("The existing Office comparison is archived, do not relaunch")
    subprocess.run(
        [sys.executable, HERE / "infer_layout.py", raw, split, job], check=True
    )
    print("layout verified", time.time(), flush=True)
    report["layout"] = read(job / "layout-report.json")
    if not (job / "staged.json").exists():
        stage(job)
    staged = read(job / "staged.json")
    if (
        staged["source"] != digest("external-source.json")
        or staged["split"] != digest(split)
        or not valid_index(job / "application", staged["files"])
        or not valid_index(Path("repo"), read("external-source.json")["files"])
        or not valid_index(
            job / "inputs/sample", read(job / "application/allowed.json")
        )
    ):
        raise ValueError("External trial inputs changed")
    if scope(job, "preflight") != 0:
        raise RuntimeError("Subscription or dependency preflight failed")
    print("start native", time.time(), flush=True)
    report["native_exit"] = scope(job, "run")
    print("native ended", report["native_exit"], time.time(), flush=True)
    if "Logged in using ChatGPT" not in (job / "run.log").read_text().splitlines():
        raise ValueError("No subscription login confirmation")
    assess(job, report)
    report["scored"] = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    job = args.job
    if job.parent != Path(".") or not job.name.startswith("lr-"):
        raise ValueError("Use an lr- prefixed job name in a prepared external root")
    job.mkdir(exist_ok=True)
    with (job / "trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (job / "outcome.json").exists() and read(job / "outcome.json")["scored"]:
            raise ValueError("Already scored")
        start = time.time()
        path = job / "cold-start"
        if not path.exists():
            path.write_text(str(start))
        report = dict(
            start=float(path.read_text()),
            published=False,
            scored=False,
            meter_complete=False,
            aws_billed_usd=None,
        )
        try:
            trial(args.raw, args.split, job, report)
        except BaseException as exc:
            report["error"] = str(exc)
            raise
        finally:
            try:
                report["usage"] = usage(job)
                report["api_paid_usd"] = 0
                if report["scored"]:
                    verify_coverage(job, report)
            except Exception as exc:
                report["meter_error"] = str(exc)
                raise
            finally:
                report["end"] = time.time()
                report["elapsed_s"] = report["end"] - report["start"]
                report["instance_estimate_usd"] = report["elapsed_s"] * 2.24208 / 3600
                atomic_json(job / "outcome.json", report)
        print(job, report["candidate"], report["sha256"], flush=True)


if __name__ == "__main__":
    main()
