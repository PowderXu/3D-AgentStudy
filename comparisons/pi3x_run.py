"""Run one registered Pi3X preprocessing job in isolation. Default to a CPU-only input check."""

import argparse
from contextlib import ExitStack
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import time

from checkpoint import atomic_json, digest
import pi3x_scene

VOLUME = Path("/opt/dlami/nvme")
STUDY = VOLUME / "3dhome-research-1220/study-store/rev2"
ENV = VOLUME / "office-worldmirror-1215-01"
CAPTURES = tuple(f"capture-{i:02}" for i in range(6))
# 42444953, Honka and room1 in the original camera index.
INFERENCE_CAPTURES = ("capture-01", "capture-05", "capture-03")
CAMERAS = "70cf47655a827d448e898042e83f28e9d3145f54643b04871df94241f0bdb5f5"
PRODUCER = "b087667751034bd3b3870f012294bd1105a9d00debc6a5d3678245bf49cb3d27"
HERE = Path(__file__).resolve()


def exact_files(root, names):
    entries = list(root.rglob("*"))
    if (
        root.is_symlink()
        or any(p.is_symlink() for p in entries)
        or {str(p.relative_to(root)) for p in entries if not p.is_dir()} != set(names)
    ):
        raise ValueError(f"Unexpected files in {root.name}")


def camera_receipt(scene):
    hashes = {key: digest(scene.parent / (key + ".json")) for key in CAPTURES}
    if hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != CAMERAS:
        raise ValueError("Different registered camera receipts")
    return hashes[scene.name]


def inside(name, receipt, export):
    """Run without the dispatcher's environment, account, raw scans or assessment files."""
    if export:
        # systemd-run --pipe inherits the open lock descriptions even if the parent exits.
        for fd in (0, 1):
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise RuntimeError("Missing queue or measurement lock")
            os.dup2(fd, fd + 3)
            fcntl.flock(fd + 3, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        os.dup2(2, 1)
    elif Path("/dev/nvidia0").exists() or Path("/output").exists():
        raise ValueError("CPU check has access to a GPU or output directory")
    if STUDY.exists() or Path("/home/ubuntu/.codex").exists() or os.access("/account", os.R_OK):
        raise ValueError("Unmasked study or account")
    scene = Path("/input") / name
    bundle = Path("/bundle")
    meta = scene.with_suffix(".json")
    if digest(meta) != receipt or set(scene.parent.iterdir()) != {scene, meta}:
        raise ValueError("Expected exactly one registered capture")
    allowed = {
        "conditioning.npz",
        "dslr/train_test_lists.json",
        "dslr/nerfstudio/transforms_undistorted.json",
    }
    allowed.update(
        "dslr/resized_undistorted_images/" + key for key in json.loads(meta.read_text())["photos"]
    )
    exact_files(scene, allowed)
    index = bundle / "source-index.json"
    if digest(index) != pi3x_scene.SOURCE or digest(pi3x_scene.__file__) != PRODUCER:
        raise ValueError("Changed predictor")
    exact_files(bundle / "source", json.loads(index.read_text())["files"])
    for path in (scene, meta, bundle / "model.safetensors", bundle / "source", HERE):
        if not os.statvfs(path).f_flag & os.ST_RDONLY:
            raise ValueError(f"Writable mount {path}")
    if (bundle / "model.safetensors").stat().st_size != 5440325620:
        raise ValueError("Unexpected checkpoint size")
    pi3x_scene.run(scene, receipt, bundle, Path("/output/cloud") if export else None)


def command(scene, receipt, output=None):
    method = STUDY / "method"
    bundle = STUDY / "comparisons/pi3x-bb1deea4"
    mounts = [
        str(ENV / "env"),
        str(ENV / "python"),
        f"{HERE}:/app/pi3x_run.py",
        f"{HERE.with_name('pi3x_scene.py')}:/app/pi3x_scene.py",
        f"{method}/runner/checkpoint.py:/app/checkpoint.py",
        f"{scene}:/input/{scene.name}",
        f"{scene}.json:/input/{scene.name}.json",
    ]
    mounts.extend(
        f"{method}/benchmark/{key}.py:/app/{key}.py" for key in ("mushroom", "arkit", "fetch")
    )
    mounts.extend(
        f"{bundle}/{key}:/bundle/{key}"
        for key in ("source", "source-index.json", "model.safetensors")
    )
    if any(not re.fullmatch(r"/[\w./+-]+(?::/[\w./+-]+)?", mount) for mount in mounts):
        raise ValueError("Unsafe mount path")
    options = [
        "WorkingDirectory=/app",
        "PrivateNetwork=yes",
        "PrivateIPC=yes",
        "PrivateTmp=yes",
        "NoNewPrivileges=yes",
        "CapabilityBoundingSet=",
        "ProtectHome=tmpfs",
        "ProtectSystem=strict",
        "ProtectProc=invisible",
        "UMask=0077",
        "RuntimeMaxSec=1800",
        "TemporaryFileSystem=/opt/dlami/nvme:ro /var/lib:ro /var/log:ro /run:ro /bundle:ro /input:ro /app:ro",
        "InaccessiblePaths=-/account -/usr/local/lib/3dhome-run-ops -/usr/local/lib/3dhome-product-search",
        "BindReadOnlyPaths=" + " ".join(mounts),
    ]
    if output is None:
        options.extend(
            [
                "PrivateDevices=yes",
                "CPUQuota=35%",
                "CPUSchedulingPolicy=idle",
                "IOSchedulingClass=idle",
                "MemoryMax=6G",
            ]
        )
    else:
        options.extend(["MemoryMax=28G", f"BindPaths={output}:/output"])
    return [
        "sudo",
        "-n",
        "/usr/bin/systemd-run",
        "--quiet",
        "--pipe",
        "--wait",
        "--collect",
        "--service-type=exec",
        "--uid=ubuntu",
        "--gid=ubuntu",
        ("--unit=home-pi3x-check-" if output is None else "--unit=home-pi3x-infer-") + scene.name,
        *("--property=" + value for value in options),
        "/usr/bin/env",
        "-i",
        "HOME=/tmp",
        "PATH=/usr/bin:/bin",
        "LANG=C.UTF-8",
        "XDG_CACHE_HOME=/tmp",
        "HF_HUB_OFFLINE=1",
        "TRANSFORMERS_OFFLINE=1",
        "PYTHONNOUSERSITE=1",
        "OMP_NUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "PYTHONDONTWRITEBYTECODE=1",
        str(ENV / "env/bin/python"),
        "-B",
        "/app/pi3x_run.py",
        scene.name,
        receipt,
        *(["--run"] if output else []),
    ]


def sampled_peak(path, sampler_exit):
    """An early sampler exit or incomplete line invalidates the peak, never the expense."""
    if sampler_exit is not None:
        return None
    peak = None
    try:
        with path.open() as stream:
            for stamp, memory, utilization in csv.reader(stream, strict=True):
                if not stamp or int(memory) < 0 or not 0 <= int(utilization) <= 100:
                    return None
                peak = max(peak or 0, int(memory))
    except (ValueError, csv.Error):
        return None
    return peak


def verify_inference(scene, receipt, output, inference_sha):
    """Authenticate an already sealed prediction before the separate GAMES reader opens it."""
    job = output.parent.parent
    report = job / "inference.json"
    if output != job / "output/cloud" or job.name != scene.name or digest(report) != inference_sha:
        raise ValueError("Wrong Pi3X output or metering receipt")
    item = json.loads(report.read_text())
    dispatch = job / "dispatch.json"
    start = json.loads(dispatch.read_text())
    if (
        digest(dispatch) != item["dispatch"]
        or start["capture"] != scene.name
        or start["inputs"] != receipt
        or receipt != camera_receipt(scene)
        or start["worker"] != digest(HERE)
        or start["producer"] != PRODUCER
        or start["source"] != pi3x_scene.SOURCE
        or start["weights"] != pi3x_scene.WEIGHT
        or start["budget"] != digest(job / "reservation.json")
    ):
        raise ValueError("Changed Pi3X dispatch, budget or inputs")
    gpu = job / "gpu.csv"
    if (
        item["exit"] != 0
        or not item["geometry"]
        or not item["seconds"] > 0
        or not math.isclose(item["instance_estimate_usd"], item["seconds"] * 2.24208 / 3600)
        or item["api_paid_usd"] != 0
        or item["model_responses"] != 0
        or item["gpu"] != digest(gpu)
        or item["sampled_peak_mib"] is None
        or item["sampled_peak_mib"] != sampled_peak(gpu, item["sampler_early_exit"])
        or item["geometry"] != digest(output / "geometry.json")
    ):
        raise ValueError("Incomplete Pi3X prediction or metering")
    return item


def run(name, budget, execute):
    import batch

    if execute and name not in INFERENCE_CAPTURES:
        raise ValueError("Capture deferred by the three-room GAMES scope")
    base = STUDY / "comparisons"
    scene = base / "projected-rgb-1e0f9dd7/games" / name
    job = base / "pi3x-bb1deea4/inference" / name
    with ExitStack() as stack:
        locks = []
        if execute:
            for key in ("queue.lock", "measurement.lock"):
                lock = stack.enter_context((STUDY / "formal" / key).open("r"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locks.append(lock)
            if job.exists():
                raise FileExistsError(f"Preserve the existing dispatch for {name}")
        allowance = batch.check_budget(budget)
        receipt = camera_receipt(scene)
        if not execute:
            subprocess.run(command(scene, receipt), check=True, stdin=subprocess.DEVNULL)
            return
        batch.resources()
        job.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=job.parent) as pending:
            staged = Path(pending) / name
            (staged / "output").mkdir(parents=True)
            shutil.copyfile(budget, staged / "reservation.json")
            if (
                batch.check_budget(staged / "reservation.json") != allowance
                or digest(budget) != allowance
            ):
                raise ValueError("Ledger changed during reservation")
            start = time.monotonic()
            atomic_json(
                staged / "dispatch.json",
                dict(
                    capture=name,
                    inputs=receipt,
                    budget=allowance,
                    start=time.time(),
                    worker=digest(HERE),
                    producer=PRODUCER,
                    source=pi3x_scene.SOURCE,
                    weights=pi3x_scene.WEIGHT,
                ),
            )
            staged.rename(job)
        with (job / "gpu.csv").open("x") as gpu, (job / "model.log").open("x") as log:
            tracker = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=timestamp,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                    "-l",
                    "2",
                ],
                stdout=gpu,
            )
            try:
                proc = subprocess.run(
                    command(scene, receipt, job / "output"),
                    stdin=locks[0],
                    stdout=locks[1],
                    stderr=log,
                )
            finally:
                early_exit = tracker.poll()
                tracker.terminate()
                tracker.wait()
        seconds = time.monotonic() - start
        geometry = job / "output/cloud/geometry.json"
        peak = sampled_peak(job / "gpu.csv", early_exit)
        summary = dict(
            dispatch=digest(job / "dispatch.json"),
            exit=proc.returncode,
            seconds=seconds,
            instance_estimate_usd=seconds * 2.24208 / 3600,
            api_paid_usd=0,
            model_responses=0,
            gpu=digest(job / "gpu.csv"),
            sampler_early_exit=early_exit,
            sampled_peak_mib=peak,
            geometry=digest(geometry) if geometry.is_file() else None,
        )
        atomic_json(job / "inference.json", summary)
        print(json.dumps(summary), digest(job / "inference.json"), flush=True)
        if proc.returncode or not summary["geometry"] or peak is None:
            raise RuntimeError(f"Inspect {name} before independent readback. Do not resubmit.")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=CAPTURES)
    parser.add_argument("ledger_or_receipt")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.run and args.name not in INFERENCE_CAPTURES:
        parser.error("Capture deferred by the three-room GAMES scope")
    if HERE == Path("/app/pi3x_run.py"):
        inside(args.name, args.ledger_or_receipt, args.run)
    elif HERE.is_relative_to(STUDY / "comparisons"):
        run(args.name, Path(args.ledger_or_receipt), args.run)
    else:
        parser.error("Use the isolated study volume")
