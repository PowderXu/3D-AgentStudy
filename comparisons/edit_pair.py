"""One development-only serial and two-way edit probe under the study's exclusive locks."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event, Thread
import time

import batch
from budget import equivalent
from checkpoint import atomic_json, digest
from finish import read
import ledger
import rollout_audit
from control_window import exclusive

INPUTS = {
    "office": "f5de2f3534d41515d314c914be0f3aa3a3e53bfb09e4871f36d27b7c7d229e33",
    "tea": "ff5b452d4d298eaa54018089835d5aa379565bfb90f4dbd1d8594cfc9b153921",
}
TASK = """Development edit on a disposable copy. Use exactly one shell call. In Blender
(blender -b -t 2 --factory-startup --offline-mode), clear the scene, import input.glb,
select the lexicographically first mesh object by name, move its world origin +0.01 m
on world X, update, then restore and update. Write result.json in /work with keys
name, meshes (integer count), before, moved, restored (three world XYZ arrays).
No rendering, saving scenes, GPU, network, or other tasks. Reply only DONE."""
RATE = 2.24208 / 3600
OWNER = "home-dev-edit-pair.service"
READ_TARGET = """
import bpy, json, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[-1])
objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
first = min(objects, key=lambda o: o.name)
print('TARGET ' + json.dumps(dict(name=first.name, meshes=len(objects),
                                 before=list(first.matrix_world.translation))))
"""


def prepare(root, runner, dev):
    # Patch only a disposable copy. Use exactly the same subscription and CLI as the study.
    root.mkdir()
    tools = root / "tools"
    tools.mkdir()
    for name in ("invoke", "tools/session"):
        shutil.copyfile(runner / name, root / name)
    shutil.copyfile(Path(__file__).with_name("probe_session"), tools / "probe_session")
    isolate = runner / "isolate"
    if digest(isolate) != "c813ed4323ff1608d19fcbeb02c899ad0b470f6eddc8d755e30a624fea35440a":
        raise ValueError("Check the frozen sandbox before adapting it")
    source = isolate.read_text().replace("/tools/session", "/tools/probe_session")
    source = source.replace(
        "MemoryMax=13G",
        "MemoryMax=6G -p CPUQuota=200% -p PrivateDevices=yes" f" -p BindsTo={OWNER} -p After={OWNER}",
    )
    (root / "isolate").write_text(source)
    for room, sha in INPUTS.items():
        for mode in ("serial", "parallel"):
            work = root / mode / room / "jobs/room/work"
            work.mkdir(parents=True)
            shutil.copyfile(dev / (room + "-01") / "jobs/room/work/scene.glb", work / "input.glb")
            if digest(work / "input.glb") != sha:
                raise ValueError("Wrong development input")
            (work / "task.txt").write_text(TASK)


def verify_target(root, room):
    """Read only a pinned original with Blender, never a script from the editor."""
    model = root / "serial" / room / "jobs/room/work/input.glb"
    if digest(model) != INPUTS[room]:
        raise ValueError("Unregistered GLB")
    log = subprocess.check_output(
        [
            Path(os.environ["BLENDER_DIR"]) / "blender",
            "-b",
            "-t",
            "2",
            "--factory-startup",
            "--offline-mode",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python-expr",
            READ_TARGET,
            "--",
            model,
        ],
        text=True,
        timeout=90,
    )
    (target,) = [json.loads(line[7:]) for line in log.splitlines() if line.startswith("TARGET ")]
    atomic_json(root / (room + "-target.json"), target)


def sample_gpu(stop, samples):
    """The four scheduler locks also exclude any other whole-card sampler."""
    while not stop.is_set():
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        )
        if out.returncode:
            samples.append(dict(error=out.returncode))
            return
        try:
            memory, utilization = map(int, out.stdout.split(","))
        except ValueError:
            samples.append(dict(error="unexpected GPU telemetry"))
            return
        samples.append(dict(time=time.time(), mib=memory, utilization=utilization))
        stop.wait(1)


def validate(result, target):
    initial, moved, restored = (result[k] for k in ("before", "moved", "restored"))
    if not result["name"] or result["meshes"] < 1 or any(len(v) != 3 for v in (initial, moved, restored)):
        raise ValueError("Missing mesh or position")
    for i, delta in enumerate((0.01, 0, 0)):
        if not abs(initial[i] - target["before"][i]) <= 1e-5:
            raise ValueError("Wrong imported position")
        if not (abs(moved[i] - initial[i] - delta) <= 1e-5 and abs(restored[i] - initial[i]) <= 1e-5):
            raise ValueError("Incomplete edit or reset")
    if result["name"] != target["name"] or result["meshes"] != target["meshes"]:
        raise ValueError("Different target from independent readback")


def verify_command(path):
    commands = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["type"] == "item.completed" and row["item"]["type"] == "command_execution":
            commands.append(row["item"])
    if (
        len(commands) != 1
        or commands[0]["exit_code"] != 0
        or "blender" not in commands[0]["command"]
        or "Blender" not in commands[0]["aggregated_output"]
    ):
        raise ValueError("Missing successful Blender command and output")


def inspect(folder, room):
    rec = ledger.receipt(folder)
    if not (folder / "receipt.json").exists():
        atomic_json(folder / "receipt.json", rec)
    elif read(folder / "receipt.json") != rec:
        raise ValueError("Changed original receipt")
    work = folder / "work"
    (log,) = (folder / "account/sessions").rglob("rollout*.jsonl")
    thread, responses, audit = rollout_audit.session(log)
    if (
        not rec["verified"]
        or audit["effort"] != "high"
        or audit["issues"]
        or rec["receipts"].keys() != responses.keys()
        or not thread
        or digest(work / "input.glb") != INPUTS[room]
        or (work / "task.txt").read_text() != TASK
    ):
        raise ValueError("Unverified model, usage or input")
    status = (folder / "status.log").read_text()
    if any(
        word in status.lower() for word in ("rate limit", "quota exceeded", "usage limit", "429 too many")
    ):
        raise RuntimeError("Subscription limit")
    resources = {}
    for line in status.splitlines():
        if line.startswith(("probe_cpu_us ", "probe_peak_bytes ")):
            key, value = line.split()
            resources[key] = int(value)
    edit = read(work / "result.json")
    verify_command(folder / "events.jsonl")
    validate(edit, read(folder.parents[3] / (room + "-target.json")))
    return dict(
        thread=thread,
        start=rec["start"],
        end=rec["end"],
        seconds=rec["seconds"],
        responses=list(responses),
        tokens=rec["tokens"],
        model_equivalent_usd=equivalent(rec["tokens"]),
        cpu_s=resources["probe_cpu_us"] / 1e6,
        peak_bytes=resources["probe_peak_bytes"],
        input_sha256=INPUTS[room],
        edit=edit,
        tools=rec["tools"],
        gpu_access=False,
    )


def edit_one(root, mode, room):
    job = root / mode / room
    # An existing claim, even after a crash, requires review. Never replay a subscription call.
    (job / "claimed").touch(exist_ok=False)
    start = time.time()
    try:
        result = subprocess.run(
            ["bash", root / "invoke", "room"], cwd=job, env=dict(os.environ, ROLE_LIMIT="150")
        )
        atomic_json(job / "exit.json", dict(code=result.returncode, end=time.time()))
        result.check_returncode()
        return readback(job, room)
    except Exception:
        state = dict(start=start, end=time.time())
        usage = batch.partial_cost(job, state, roles=("room",))
        usage.pop("instance_estimate_usd")  # Mode-wide wall time is billed only once.
        for path in (job / "jobs/room/account/sessions").rglob("rollout*.jsonl"):
            try:
                _, responses, audit = rollout_audit.session(path)
            except (KeyError, ValueError) as exc:
                usage["audit_error"] = str(exc)[:100]
                continue
            usage["audit"] = audit
            for rid, tokens in responses.items():
                if rid not in usage["observed"]:
                    usage["observed"][rid] = dict(role="room", usage=tokens)
                    usage["model_equivalent_observed_usd"] += equivalent(tokens)
        atomic_json(job / "incomplete.json", dict(**state, meter_complete=False, **usage))
        raise


def readback(job, room):
    """Finish a missed verification from closed files, without invoking the editor."""
    if read(job / "exit.json")["code"] != 0:
        raise RuntimeError("Review the retained failed job")
    row = inspect(job / "jobs/room", room)
    target = job / "verified.json"
    if not target.exists():
        atomic_json(target, row)
    elif read(target) != row:
        raise ValueError("Changed verified record")
    return row


def joint(rows, start, end):
    left, right = rows.values()
    overlap = max(0, min(left["end"], right["end"]) - max(left["start"], right["start"]))
    active = sum(row["seconds"] for row in rows.values()) - overlap
    overhead = end - start - active
    if overhead < -0.001 or any(not start <= r["start"] < r["end"] <= end for r in rows.values()):
        raise ValueError("Inconsistent clocks")
    for row in rows.values():
        row["queue_s"] = row["start"] - start
        row["allocated_instance_usd"] = (row["seconds"] - overlap / 2) * RATE
    return dict(
        rooms=rows,
        start=start,
        end=end,
        overlap_s=overlap,
        wall_s=end - start,
        overhead_usd=overhead * RATE,
        instance_estimate_usd=(end - start) * RATE,
        rooms_per_hour=7200 / (end - start),
        aws_billed_usd=None,
    )


def run_mode(root, mode):
    start = time.time()
    if mode == "serial":
        rows = {room: edit_one(root, mode, room) for room in INPUTS}
    elif mode == "parallel":
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {room: pool.submit(edit_one, root, mode, room) for room in INPUTS}
            rows = {room: job.result() for room, job in jobs.items()}
    else:
        raise ValueError(mode)
    return joint(rows, start, time.time())


def monitored(root, mode):
    samples, stop = [], Event()
    sampler = Thread(target=sample_gpu, args=(stop, samples))
    sampler.start()
    start = time.time()
    try:
        run = run_mode(root, mode)
    except Exception:
        end = time.time()
        atomic_json(
            root / (mode + "-failure.json"),
            dict(
                start=start,
                end=end,
                instance_estimate_usd=(end - start) * RATE,
                usage_files=[str(p.relative_to(root)) for p in (root / mode).glob("*/*.json")],
            ),
        )
        raise
    finally:
        stop.set()
        sampler.join()
        atomic_json(root / (mode + "-gpu.json"), samples)
    atomic_json(root / (mode + "-timing.json"), run)
    if not samples or any(s.get("mib") != 0 or s["utilization"] for s in samples):
        raise RuntimeError("Check unexpected whole-card activity or missing samples")
    run["gpu_samples"] = len(samples)
    run["peak_gpu_mib"] = max(s["mib"] for s in samples)
    return run


def check_sessions(runs):
    threads, responses = set(), set()
    for run in runs.values():
        for room, row in run["rooms"].items():
            if row["thread"] in threads or responses.intersection(row["responses"]):
                raise ValueError("Session or billing collision")
            threads.add(row["thread"])
            responses.update(row["responses"])
            baseline = runs["serial"]["rooms"][room]
            if any(baseline["edit"][k] != row["edit"][k] for k in ("name", "meshes")):
                raise ValueError("Different target")
            if len(row["tools"]) != 1 or row["cpu_s"] <= 0 or row["peak_bytes"] <= 0:
                raise ValueError("Different task or missing instrumentation")


def check_owner():
    if OWNER not in Path("/proc/self/cgroup").read_text().strip().split("/") or not os.environ.get(
        "INVOCATION_ID"
    ):
        raise RuntimeError("Use the dedicated development service")


def experiment(study, dev):
    study = study.resolve(strict=True)
    root = study / "comparisons/dev-edit-pair"
    ledger_path = study / "ledgers/verified-current.json"
    with exclusive(study) as budget:
        check_owner()
        if 86400 - time.time() % 86400 < 1200:
            raise RuntimeError("Recheck the budget after UTC rollover")
        prepare(root, study / "method/runner", dev)
        for room in INPUTS:
            verify_target(root, room)
        atomic_json(
            root / "protocol.json",
            dict(
                budget=budget,
                inputs=INPUTS,
                task=TASK,
                probe=digest(__file__),
                wrapper=digest(root / "tools/probe_session"),
            ),
        )
        preflight = root / "preflight"
        preflight.mkdir()
        with (preflight / "status.log").open("x") as out:
            subprocess.run(
                ["bash", root / "isolate", "room", "preflight"],
                cwd=preflight,
                stdout=out,
                stderr=subprocess.STDOUT,
                check=True,
            )
        runs = {}
        for mode in ("serial", "parallel"):
            if batch.check_budget(ledger_path) != budget:
                raise ValueError("Ledger changed")
            batch.resources()
            runs[mode] = monitored(root, mode)
            atomic_json(root / (mode + ".json"), runs[mode])
            check_sessions(runs)
            print(mode, runs[mode]["wall_s"], runs[mode]["overlap_s"], flush=True)
        sequential, concurrent = runs["serial"], runs["parallel"]
        atomic_json(
            root / "comparison.json",
            dict(
                budget=budget,
                probe=digest(__file__),
                overlap_s=concurrent["overlap_s"],
                speedup=sequential["wall_s"] / concurrent["wall_s"],
                wall_change_s=concurrent["wall_s"] - sequential["wall_s"],
            ),
        )


if __name__ == "__main__":
    os.umask(0o077)
    experiment(Path(sys.argv[1]), Path(sys.argv[2]))
