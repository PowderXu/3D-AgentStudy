"""Adapt a public RGB-D split with no RoomPlan to the pinned LiteReality-Agent reader."""

import argparse
import fcntl
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "runner")]

from budget import equivalent
from checkpoint import atomic_json, digest, file_index, isolate_partial
from finish import check_job, offline, read, transfer
from layout_transport import pack
from run import freeze_inputs, invoke, run_python


def prepare():
    from scan import split, train

    job = Path("jobs/layout")
    if (job / "input.json").is_file():
        return
    if (job / "start").exists():
        raise ValueError("Layout inference has already started with an unknown input")
    isolate_partial(job)
    isolate_partial(Path("jobs/survey"))
    run_python(
        "prepare"
    )  # Only assembles pages. No survey call or generated inventory.
    Path("jobs/survey").rename(job)
    work = job / "work"
    transfer(HERE / "layout.txt", work / "task.txt")
    for frame in train:
        for name, expected in split["frame_files"][str(frame)].items():
            transfer(Path("raw") / name, work / name)
            if digest(work / name) != expected:
                raise ValueError(name)
    atomic_json(job / "input.json", file_index(work, work.iterdir()))


def verify():
    job = Path("jobs/layout")
    work = job / "work"
    check_job(work)
    receipt = read(job / "receipt.json")
    for name in ("layout.json", "derive.py"):
        if name not in receipt["artifacts"]:
            raise ValueError(f"Missing {name}")
    replay = Path("jobs/layout-replay")
    isolate_partial(replay)
    dest = replay / "work"
    for name in [*read(job / "input.json"), "derive.py"]:
        transfer(work / name, dest / name)
    offline("layout-replay", "derive.py")
    layout = read(work / "layout.json")
    if read(dest / "layout.json") != layout:
        raise ValueError("Layout not reproducible without model access")
    candidate = dest / "measured.usdz"
    pack(layout, candidate)
    target = Path("measured.usdz")
    if target.exists() and digest(target) != digest(candidate):
        raise ValueError("Layout changed since first readback")
    if not target.exists():
        candidate.replace(target)
    return dict(
        scan=digest("split.json"),
        receipt=digest(job / "receipt.json"),
        layout=digest(work / "layout.json"),
        roomplan_proxy=digest(target),
        measurements=len(layout),
        responses=receipt["count"],
        tokens=receipt["tokens"],
        subscription_equivalent_usd=equivalent(receipt["tokens"]),
        api_paid_usd=0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    raw, split = args.raw.resolve(strict=True), args.split.resolve(strict=True)
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(args.output)
    with Path(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Path("run").mkdir(exist_ok=True)
        if not Path("cold-start").exists():
            Path("cold-start").write_text(str(time.time()))
        freeze_inputs(raw, split, False)
        paths = [
            HERE / "layout.txt",
            HERE / "infer_layout.py",
            HERE.parent / "layout_transport.py",
        ]
        code = file_index(HERE.parent, paths)
        stamp = Path("adapter.json")
        if stamp.exists() and read(stamp) != code:
            raise ValueError("Changed layout adapter")
        atomic_json(stamp, code)
        prepare()
        if args.prepare_only:
            return
        invoke("layout", seconds=700)
        report = verify()
        result = Path("layout-report.json")
        if result.exists():
            if any(read(result)[k] != v for k, v in report.items()):
                raise ValueError("Changed layout report")
        else:
            report["elapsed_seconds"] = time.time() - float(
                Path("cold-start").read_text()
            )
            atomic_json(result, report)
        print(report, flush=True)


if __name__ == "__main__":
    main()
