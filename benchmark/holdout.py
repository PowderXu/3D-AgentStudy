"""One method-blind model assessment per distinct, frozen set of held-out comparisons."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runner"))
from budget import equivalent
from checkpoint import atomic_json, digest, file_index, isolate_partial, valid_index
from finish import read, transfer
from run import invoke

PROMPT = Path(__file__).with_suffix(".txt")
CRITERIA = {"layout", "objects", "geometry", "support", "appearance"}


def verdict(text, frames):
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[1][:-3]
    result = json.loads(raw)
    if set(result) != {"scores", "findings", "unverified"}:
        raise ValueError("Unexpected rating fields")
    scores = result["scores"]
    if set(scores) != CRITERIA or any(
        v is not None and (type(v) is not int or not 0 <= v <= 4) for v in scores.values()
    ):
        raise ValueError("Invalid or incomplete rubric")
    findings = result["findings"]
    if not isinstance(findings, list) or len(findings) > 8:
        raise ValueError("Expected at most eight findings")
    for item in findings:
        if (
            item["criterion"] not in CRITERIA
            or not isinstance(item["observation"], str)
            or not item["observation"].strip()
            or not isinstance(item["frames"], list)
            or not item["frames"]
            or any(type(i) is not int or i not in frames for i in item["frames"])
        ):
            raise ValueError("Untraceable visual finding")
    unknown = result["unverified"]
    if not isinstance(unknown, list) or any(not isinstance(s, str) for s in unknown):
        raise ValueError("Invalid list of limitations")
    return result


def packet(folder, metrics):
    if digest(folder / "evidence.json") != metrics["evidence"]:
        raise ValueError("Wrong render evidence")
    proof = read(folder / "evidence.json")
    if (
        proof["inputs"]["model"] != metrics["sha256"]
        or proof["inputs"]["split"] != metrics["split"]
    ):
        raise ValueError("Wrong model or split")
    views = read(folder / "metrics.json")
    if digest(folder / "metrics.json") != proof["files"]["metrics.json"]:
        raise ValueError("Modified measurement")
    held = {k: v for k, v in views["frames"].items() if v["held_out"]}
    if not held or metrics["frames"] != held:
        raise ValueError("Expected all held-out frames and no training frames")
    pages = {f"page{int(i):05}.jpg": folder / f"pair-{i}.jpg" for i in held}
    inputs = {key: proof["files"][p.name] for key, p in pages.items()}
    if any(digest(p) != inputs[key] for key, p in pages.items()):
        raise ValueError("Changed comparison image")
    pages["task.txt"] = PROMPT
    inputs["task.txt"] = digest(PROMPT)
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    return key, pages, inputs


def review(folder, metrics, archive, prepare_only):
    key, pages, inputs = packet(folder, metrics)
    path = archive / key
    path.mkdir(parents=True, exist_ok=True)
    os.chdir(path)
    with Path(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        job = Path("jobs/holdout")
        work = job / "work"
        manifest = job / "input.json"
        dest = Path("rating.json")
        started = (job / "start").exists()
        if dest.exists():
            prior = read(dest)
            if (
                prior["packet"] != key
                or not started
                or not (job / "end").exists()
                or prior["receipt"] != digest(job / "receipt.json")
            ):
                raise ValueError("Incomplete previous assessment, cannot resubmit")
        if (
            not started
            and job.exists()
            and any(p.name not in ("input.json", "work") for p in job.iterdir())
        ):
            raise ValueError("Lost assessment start, inspect existing receipts")
        if not manifest.exists():
            if started:
                raise ValueError("Existing assessment lost its inputs")
            isolate_partial(job)
            for name, src in pages.items():
                transfer(src, work / name)
            atomic_json(manifest, inputs)
        if read(manifest) != inputs or not valid_index(work, inputs):
            raise ValueError("Different assessment packet")
        if not started and set(work.iterdir()) != {work / k for k in inputs}:
            raise ValueError("Unexpected information in the reviewer workspace")
        if prepare_only:
            return key
        invoke("holdout", seconds=480, hard_seconds=600)
        receipt = read(job / "receipt.json")
        if receipt["tools"] or receipt["count"] != 1:
            raise ValueError("Expected one tool-free subscription evaluation")
        rating = verdict((work / "last.txt").read_text(), set(map(int, metrics["frames"])))
        result = dict(
            packet=key,
            rating=rating,
            receipt=digest(job / "receipt.json"),
            seconds=receipt["seconds"],
            tokens=receipt["tokens"],
            model_equivalent_usd=equivalent(receipt["tokens"]),
            instance_estimate_usd=receipt["seconds"] * 2.24208 / 3600,
            api_paid_usd=0,
            aws_billed_usd=None,
        )
        if dest.exists() and read(dest) != result:
            raise ValueError("Review changed")
        atomic_json(dest, result)
        return key


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    print(
        review(
            args.results.resolve(), read(args.metrics), args.archive.resolve(), args.prepare_only
        )
    )
