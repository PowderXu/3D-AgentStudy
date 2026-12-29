"""Dispatch the registered cold development trials on one worker. Never resubmit a started session."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from report import reconcile, read
from checkpoint import atomic_json, digest, valid_index, file_index
from budget import equivalent

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "runner/run.py"


def pin_study(protocol):
    root = HERE.parent
    files = [
        p
        for folder in ("prompts", "runner")
        for p in sorted((root / folder).rglob("*"))
        if "__pycache__" not in p.parts
    ]
    software = dict(
        runner=file_index(root, files),
        study=file_index(
            HERE, [protocol, Path(__file__).resolve(), HERE / "report.py"]
        ),
    )
    path = Path("study-source.json")
    if path.exists():
        if read(path) != software:
            raise ValueError("Study software changed between trials")
    elif any(Path(".").glob("*/dispatch.json")):
        raise ValueError("Missing study fingerprint")
    else:
        atomic_json(path, software)


def resources():
    if shutil.disk_usage(".").free < 45 * 1024**3:
        raise RuntimeError("Save the pending evidence before provisioning more trials")
    used = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    if max(map(int, used.split())) > 512:
        raise RuntimeError("GPU already occupied")
    result = subprocess.run(
        [Path(os.environ["CODEX_BIN"]) / "codex", "login", "status"],
        capture_output=True,
        text=True,
    )
    if (
        result.returncode
        or "Logged in using ChatGPT" not in (result.stdout + result.stderr).splitlines()
    ):
        raise RuntimeError("Subscription unavailable")


def partial_cost(job, state, roles=("survey", "builder", "room")):
    rows = {}
    missing = []
    for role in roles:
        folder = job if role == "native" else job / "jobs" / role
        if not (folder / "start").exists() and not (folder / "account").exists():
            continue
        path = folder / "receipt.json"
        if path.is_file() and read(path)["verified"]:
            for rid, data in read(path)["receipts"].items():
                if rid in rows:
                    raise ValueError("Repeated model response")
                rows[rid] = dict(role=role, usage=data)
            continue
        missing.append(role)
        # Retain already observed tokens even when the CLI died before its final receipt.
        for log in (folder / "account/sessions").rglob("rollout*.jsonl"):
            with log.open() as stream:
                for line in stream:
                    if '"token_usage_record"' not in line or not line.endswith("\n"):
                        continue
                    event = json.loads(line)
                    if event["type"] == "token_usage_record":
                        data = event["payload"]
                        entry = dict(role=role, usage=data["usage"])
                        if rows.setdefault(data["response_id"], entry) != entry:
                            raise ValueError("Conflicting response in partial session")
    return dict(
        incomplete_roles=missing,
        observed=rows,
        model_equivalent_observed_usd=sum(
            equivalent(r["usage"]) for r in rows.values()
        ),
        instance_estimate_usd=(state["end"] - state["start"]) * 2.24208 / 3600,
        stages={
            name: read(job / "run" / (name + ".json"))
            for name in ("discovery", "editing", "delivery")
            if (job / "run" / (name + ".json")).is_file()
        },
    )


def settings(mode):
    if mode in ("private-survey", "handoff"):
        return "standard", mode
    if mode in ("tools", "selected"):
        return mode, "unified"
    raise ValueError("Unknown registered intervention")


def incomplete_build(job, manifest):
    """Only a verified builder that ended without the required files can fail and advance here."""
    path = job / "jobs/builder/receipt.json"
    if not path.is_file() or (job / "jobs/room/start").exists():
        return False
    state = read(job / "dispatch.json")
    if (
        state.get("exit") in (None, 0)
        or state["mode"] != "handoff"
        or state["software"] != digest("study-source.json")
        or state["split"] != digest(manifest)
    ):
        return False
    receipt = read(path)
    missing = sorted(
        {"build.py", "scene.glb", "groups.json"} - set(receipt["artifacts"])
    )
    if not missing or not receipt["verified"] or not receipt["inputs_unchanged"]:
        return False
    usage = read(job / "failed-usage.json")
    if usage["incomplete_roles"] or usage != partial_cost(job, state):
        raise ValueError("Incomplete usage after missing handoff")
    result = dict(
        status="failed",
        missing=missing,
        builder=digest(path),
        dispatch=digest(job / "dispatch.json"),
        usage=digest(job / "failed-usage.json"),
    )
    marker = job / "terminal-failure.json"
    if marker.exists() and read(marker) != result:
        raise ValueError("Terminal evidence changed")
    atomic_json(marker, result)
    print(job, "failed handoff", missing, flush=True)
    return True


def dispatch(source, job, mode, queued):
    manifest = source / "split.json"
    raw = (source / "raw").resolve(strict=True)
    packet, workflow = settings(mode)
    command = [
        sys.executable,
        "-u",
        RUN,
        raw,
        manifest,
        job,
        "--editor-packet",
        packet,
        "--workflow",
        workflow,
    ]
    if read(manifest)["layout"]:
        command.append("--roomplan")
    resources()
    if job.exists():
        raise ValueError(
            f"Job already started. Inspect its recovery point first: {job}"
        )
    job.mkdir()
    start = time.time()
    state = dict(
        software=digest("study-source.json"),
        split=digest(manifest),
        mode=mode,
        queued=queued,
        start=start,
    )
    atomic_json(job / "dispatch.json", state)
    print(job, "start", start, flush=True)
    with (job / "gpu.csv").open("x") as log, (job / "controller.log").open(
        "x"
    ) as controller:
        tracker = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-l",
                "3",
            ],
            stdout=log,
        )
        try:
            rc = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=controller,
                stderr=subprocess.STDOUT,
            ).returncode
        finally:
            tracker.terminate()
            tracker.wait()
    state.update(end=time.time(), exit=rc)
    atomic_json(job / "dispatch.json", state)
    if rc:
        atomic_json(job / "failed-usage.json", partial_cost(job, state))
        if mode == "handoff" and incomplete_build(job, manifest):
            return
        raise RuntimeError(f"Preserve {job}, inspect its receipts and controller.log")
    summarize(job, manifest, mode)


def inspections(job):
    path = job / "jobs/room/events.jsonl"
    if digest(path) != read(job / "jobs/room/receipt.json")["sha"]["events.jsonl"]:
        raise ValueError("Editor event log changed")
    calls = []
    with path.open() as stream:
        for line in stream:
            if "Inspection completed " not in line:
                continue
            event = json.loads(line)
            if (
                event["type"] != "item.completed"
                or event["item"]["type"] != "command_execution"
            ):
                continue
            item = event["item"]
            if "/measure/inspect_room.py" in item["command"]:
                for row in item["aggregated_output"].splitlines():
                    if row.startswith("Inspection completed "):
                        calls.append(
                            json.loads(row.removeprefix("Inspection completed "))
                        )
    return calls


def summarize(job, manifest, mode):
    state = read(job / "dispatch.json")
    source = read(job / "source.json")
    kind, workflow = settings(mode)
    for name, expected_value in (("editor-packet", kind), ("workflow", workflow), ("fit", True)):
        key = "run/" + name + ".json"
        if source.pop(key) != digest(job / key) or read(job / key) != expected_value:
            raise ValueError(f"Unexpected {name}")
    if (
        state["software"] != digest("study-source.json")
        or source != read(Path("study-source.json"))["runner"]
        or state["mode"] != mode
        or state["split"] != digest(manifest)
        or digest(job / "split.json") != digest(manifest)
    ):
        raise ValueError("Different protocol, input or unfinished trial")
    if not valid_index(job, read(job / "run/delivery-files.json")):
        raise ValueError("Incomplete delivery")
    summary = reconcile(job)
    if workflow == "private-survey":
        for name in ("objects.txt", "observations.json", "points.npz"):
            if name in read(job / "jobs/room/input.json"):
                raise ValueError("Unexpected inventory exposure")
    packet = read(job / "jobs/room/overview.json")
    expected = read(manifest)["model_frames"]
    frames = packet["frames"]
    if (
        packet["mode"] != kind
        or not set(frames).issubset(expected)
        or len(frames) != len(set(frames))
    ):
        raise ValueError("Unexpected training overview")
    if (kind != "selected" and frames != expected) or (
        kind == "selected" and not 0 < len(frames) <= 20
    ):
        raise ValueError("Overview differs from treatment")
    samples = [
        int(line.split(",")[1])
        for line in (job / "gpu.csv").read_text().splitlines()
        if line.count(",") == 2
    ]
    summary.update(
        packet=packet,
        recovered=state.get("exit") != 0,
        confirmed_inspections=inspections(job),
        dispatch=state,
        peak_sampled_gpu_mib=max(samples) if samples else None,
        sampling_interval_s=3,
        materials=read(job / "delivery.json")["materials"],
    )
    atomic_json(job / "summary.json", summary)
    print(job, "verified", summary["sha256"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference_inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--study", choices=("editor", "workflow"), default="editor")
    args = parser.parse_args()
    protocol = HERE / (args.study + "-study.json")
    os.umask(0o077)
    originals = args.reference_inputs.resolve(strict=True)
    args.output.mkdir(exist_ok=True, parents=True)
    os.chdir(args.output)
    with Path("study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = Path("queued")
        if not queue.exists():
            queue.write_text(str(time.time()))
        for room, mode in read(protocol)["order"]:
            pin_study(protocol)
            source = originals / (room + "-01")
            job = Path(room + "-" + mode)
            if (job / "dispatch.json").exists() and (
                job / "run/delivery-files.json"
            ).is_file():
                summarize(job, source / "split.json", mode)
            elif mode == "handoff" and incomplete_build(job, source / "split.json"):
                continue
            else:
                dispatch(source, job, mode, float(queue.read_text()))


if __name__ == "__main__":
    main()
