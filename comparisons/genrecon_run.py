"""Run the supplemental GenRecon geometry control on the study machine."""

import argparse
from contextlib import ExitStack
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import tempfile
import time

import batch
from checkpoint import atomic_json, digest, valid_index
from cohort import registered_rooms
from finish import read
import genrecon
from matrix import order_key
import tsdf_summary
from three_rooms import ROOMS as PAIRED_ROOMS

WORKER = Path(__file__).with_name("genrecon_worker.sh").resolve()
WORKER_SHA = "c2b6006bb5dec6878db608952524eb13a3ee2d90f8664eac077d1e54a37e1afd"
AUX_SHA = "94f392b73be11a181915dd8e6861852debef19c26c16a2a898663039b686f632"
READBACK_SHA = "1289ba6de3f3e94139a219e9823a18fcfd0e0fb19d5324f1c7565233e5eee52a"
# Aggregate of the corrected, independently checked RGB camera receipts, in room order.
INPUTS = "aefa369b2e1a326855296d5b14e8f1d07cfa9d4e379b314cf793363d6f923178"
CONFIGS = {
    "pipeline.json": "4f7fe915b7874c123b060a0a58ff7ccd8a93ee8367191c9db296f6ac1d9b9e0f",
    "sparse_structure/config.json": "31911f91e279dd369a7a6487498a1bd88a7b59ecb2b55a365785a20106de7094",
    "shape_slat/config.json": "82429e9c6191659edc566fd2ff7d795b279f5062c164a5f1665c6722e041e69a",
    "texture_slat/config.json": "bd1d1054414519d2f4b9c904baafde547c435c7dd746b8791b6c36133f56e7d8",
}


def checked_mounts(m3, stages):
    """Hash the large files once. Check the file identities again in every worker."""
    weights = Path("/opt/dlami/nvme/3dhome-native-office-ubuntu/weights")
    mounts = {}

    def register(path, target):
        stat = path.stat()
        mounts[str(target)] = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns]
        return digest(path)

    for name, expected in CONFIGS.items():
        if register(m3 / "gr_tmp" / name, Path("/work") / name) != expected:
            raise ValueError(f"Different configuration for {name}")
    for name, expected in stages.items():
        target = f"/work/{name}/ckpts/{name}.pt"
        if register(m3 / "gen-weights" / (name + ".pt"), target) != expected:
            raise ValueError(f"Different {name} weights")

    files = ["dinov3/config.json", "dinov3/preprocessor_config.json", "dinov3/model.safetensors"]
    for name, path in read(m3 / "gr_tmp/pipeline.json")["args"]["models"].items():
        if "decoder" in name:
            for ext in (".json", ".safetensors"):
                files.append(str(Path(path + ext).relative_to("/weights")))
    aux = {name: register(weights / name, Path("/weights") / name) for name in files}
    if hashlib.sha256(json.dumps(aux, sort_keys=True).encode()).hexdigest() != AUX_SHA:
        raise ValueError("Different DINOv3 or decoder weights")
    return mounts


def preflight(study, m3, prepared, rooms):
    if digest(WORKER) != WORKER_SHA or digest(tsdf_summary.__file__) != READBACK_SHA:
        raise ValueError("Changed worker or depth readback")
    pilot = study / "method/benchmark/genrecon-office.json"
    if digest(pilot) != "6194c9cc209e0e5d13a78be0e12ec82b11058e8f72f916814750634cf420d6fc":
        raise ValueError("Different Office protocol")
    office = read(pilot)
    repo = m3 / "GenRecon"
    git = ["git", "--no-optional-locks", "-C", repo]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != office[
        "commit"
    ] or subprocess.check_output([*git, "status", "--porcelain", "--ignored"]):
        raise ValueError("Expected a clean pinned GenRecon checkout")
    if (
        digest(genrecon.__file__)
        != "45c5df74f2273345f0a1f8c003fc7a9e1532a85850de0e764726f7cc54bf5cd5"
    ):
        raise ValueError("Score with the frozen evaluator")
    args = m3 / "gr_tmp/test-01/args.json"
    if digest(args) != office["export_inputs"]["args.json"]:
        raise ValueError("Unexpected Office arguments")
    hashes = {room: digest(prepared / room / "receipt.json") for room in rooms}
    if hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != INPUTS:
        raise ValueError("Changed or missing camera receipts")
    mounts = checked_mounts(m3, office["weight_sha256"])
    return hashes, dict(read(args), path="/work/input", output_path="/output"), mounts


def check_input(root, receipt_sha, split, manifest):
    receipt = root / "receipt.json"
    if digest(receipt) != receipt_sha or digest(split) != manifest:
        raise ValueError("Staging receipt or scan changed")
    record = read(receipt)
    data = root / "input"
    entries = list(data.rglob("*"))
    files = {str(p.relative_to(data)) for p in entries if p.is_file()}
    if (
        record["room"] != root.name
        or record["manifest"] != manifest
        or root.is_symlink()
        or data.is_symlink()
        or any(p.is_symlink() or not (p.is_file() or p.is_dir()) for p in entries)
        or files != record["files"].keys()
        or not valid_index(data, record["files"])
    ):
        raise ValueError(f"Different files for {root.name}")
    return record


def sample_peak(path):
    with path.open() as stream:
        values = [int(row[1]) for row in csv.reader(stream)]
    if not values:
        raise ValueError("No GPU samples")
    return max(values)


def infer(job, m3, capture, identity, budget, mounts, locks):
    batch.resources()
    if digest(WORKER) != WORKER_SHA:
        raise ValueError("Changed worker before launch")
    allowance = batch.check_budget(budget)
    out = job / "output"
    # A failed UTC handoff must not create a job that appears to have been dispatched.
    with tempfile.TemporaryDirectory(dir=job.parent) as pending:
        staged = Path(pending) / job.name
        (staged / "output").mkdir(parents=True)
        copy = staged / "reservation.json"
        shutil.copyfile(budget, copy)
        if batch.check_budget(copy) != allowance or digest(budget) != allowance:
            raise ValueError("Budget changed during reservation")
        start = time.monotonic()
        atomic_json(staged / "dispatch.json", dict(identity, budget=allowance, start=time.time()))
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
                ["/bin/bash", WORKER, "infer", m3, capture, out, json.dumps(mounts)],
                stdin=locks[0],
                stdout=locks[1],
                stderr=log,
            )
        finally:
            tracker.terminate()
            tracker.wait()
    seconds = time.monotonic() - start
    files = {
        name: digest(out / name)
        for name in ("args.json", "mesh.ply")
        if (out / name).is_file() and not (out / name).is_symlink()
    }
    atomic_json(
        job / "inference.json",
        dict(
            dispatch=digest(job / "dispatch.json"),
            exit=proc.returncode,
            seconds=seconds,
            instance_estimate_usd=seconds * 2.24208 / 3600,
            api_paid_usd=0,
            model_responses=0,
            gpu=digest(job / "gpu.csv"),
            files=files,
        ),
    )


def check_inference(job, identity, settings):
    report = read(job / "inference.json")
    state = read(job / "dispatch.json")
    if (
        any(state[k] != value for k, value in identity.items())
        or digest(job / "dispatch.json") != report["dispatch"]
        or digest(job / "reservation.json") != state["budget"]
        or digest(job / "gpu.csv") != report["gpu"]
    ):
        raise ValueError("Mismatched dispatch, reservation or telemetry")
    if not (
        0 < report["seconds"]
        and abs(report["seconds"] * 2.24208 / 3600 - report["instance_estimate_usd"]) < 1e-8
    ):
        raise ValueError("Invalid inference duration or instance estimate")
    failed = job / "failure.json"
    if report["exit"] or set(report["files"]) != {"args.json", "mesh.ply"}:
        if not failed.exists():
            raise RuntimeError(f"Inspect failed attempt {job}. Retain costs and do not resubmit.")
        review = read(failed)
        if (
            (job / "verified.json").exists()
            or review["dispatch"] != report["dispatch"]
            or review["usage"] != digest(job / "inference.json")
            or not review["reason"].strip()
            or review["terminal_method_failure"] is not True
        ):
            raise ValueError("Invalid failure review")
        return None
    if failed.exists():
        raise ValueError("Successful inference marked as failed")
    if (
        not valid_index(job / "output", report["files"])
        or read(job / "output/args.json") != settings
    ):
        raise ValueError("Arguments or raw mesh differ from the recorded run")
    return report


def score(job, split, manifest, mesh_sha):
    final = evaluation = job / "evaluation"
    if not final.exists():
        if (job / "verified.json").exists():
            raise ValueError("Missing frozen evaluation")
        # A failed CPU readback leaves its own log and cannot block the next readback.
        trial = Path(tempfile.mkdtemp(dir=job, prefix="readback-"))
        evaluation = trial / "evaluation"
        with (trial / "readback.log").open("x") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    genrecon.__file__,
                    split.parent,
                    split,
                    evaluation,
                    "--measure-ply",
                    job / "output/mesh.ply",
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            )
    metrics = evaluation / "mesh-metrics.json"
    result = read(metrics)
    meta = read(split)
    if (
        digest(split) != manifest
        or result["split"] != manifest
        or result["mesh"] != mesh_sha
        or digest(job / "output/mesh.ply") != mesh_sha
        or digest(evaluation / "held.npz") != result["depth"]
        or set(result["held"]) != set(map(str, meta["review_frames"]))
    ):
        raise ValueError("Measurement and inputs do not match")
    tsdf_summary.verify_views(split.parent, meta, evaluation, result["held"])
    usable = [v for v in result["held"].values() if v["valid"]]
    summary = dict(
        measurement=digest(metrics),
        scorable=len(usable),
        depth_fraction=mean(v["within_50mm"] for v in usable),
        coverage=sum(v["hits"] for v in usable) / sum(v["valid"] for v in usable),
    )
    if evaluation != final:
        evaluation.rename(final)
    return summary


def run(study, budget, execute):
    formal = study / "formal"
    m3 = study.parent.parent / "m3"
    prepared = study / "comparisons/projected-rgb-1e0f9dd7/geometry"
    rooms = registered_rooms()["rooms"]
    results = study / "comparisons/genrecon-eaf1468/rooms"
    with ExitStack() as stack:
        locks = []
        if execute:
            for name in ("queue.lock", "measurement.lock"):
                lock = stack.enter_context((formal / name).open("r"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locks.append(lock)
            results.mkdir(parents=True, exist_ok=True)
        batch.check_budget(budget)
        hashes, settings, mounts = preflight(study, m3, prepared, rooms)
        # All 24 camera receipts remain pinned. Only the three selected cases may run inference.
        selected = PAIRED_ROOMS if execute else sorted(rooms, key=order_key)
        for name in selected:
            row = rooms[name]
            split = study / "inputs/converted" / row["location"] / "input-split.json"
            root = prepared / name
            prep = check_input(root, hashes[name], split, row["manifest"])
            if not execute:
                continue
            identity = dict(
                room=name, capture=hashes[name], worker=digest(WORKER), runner=digest(__file__)
            )
            job = results / name
            if not job.exists():
                infer(job, m3, root / "input", identity, budget, mounts, locks)
            report = check_inference(job, identity, settings)
            if report is None:
                print(name, "reviewed failure", flush=True)
                continue
            marker = job / "verified.json"
            recovering = (job / "evaluation").exists() or any(job.glob("readback-*"))
            start = time.monotonic()
            stats = score(job, split, row["manifest"], report["files"]["mesh.ply"])
            evidence = dict(
                **stats,
                inference=digest(job / "inference.json"),
                sampled_peak_mib=sample_peak(job / "gpu.csv"),
                conversion_s=prep["conversion_s"],
                input_verification_s=prep["verification_s"],
                inference_s=report["seconds"],
            )
            if marker.exists():
                saved = read(marker)
                if any(saved[k] != v for k, v in evidence.items()):
                    raise ValueError(f"Changed measurement for {name}")
            else:
                # A previous process may have finished rendering but stopped before verification.
                elapsed = None if recovering else time.monotonic() - start
                atomic_json(marker, dict(evidence, readback_s=elapsed))
            print(name, stats, flush=True)
        print("Verified", len(selected), "input sets", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("--budget", required=True, type=Path)
    parser.add_argument("--run", action="store_true", help="Start the exclusive offline queue")
    args = parser.parse_args()
    run(args.study.resolve(), args.budget, args.run)
