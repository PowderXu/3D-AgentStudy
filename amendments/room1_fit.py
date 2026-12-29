"""Supplemental recovery on the registered worker during a verified handoff.

Only the original Honka and Replica room1 editor exports may proceed, entirely offline.
The original run and its publication status are immutable.
"""

import argparse
from contextlib import chdir
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import finish
import recovery_window
from checkpoint import atomic_json, build_sources, digest, valid_index
from finish import read
from paired import screen
from replay_receipts import EVIDENCE, honka_records

HERE = Path(__file__).resolve().parent
ROOM = "replica-room1"
HONKA = "mushroom-honka"
JOB = ROOM + "-release"
# Preflight receipts 66c8253b and c4c5def3. The index includes all copied dependencies.
SOURCES = "116b08e0d2b412ecd8ff233fc414fd829aca2efcebff1123e53c4764247e4ad3"
# Both deadlines leave room for measured diagnostics and isolated process shutdown.
TIMEOUT = {ROOM: 6000, HONKA: 5800}
# The offline service has its own 1,200 s timer and may need to stop its child processes.
DRAIN = 1300
HOURLY = 2.24208


def prior_usage(room):
    extra = read(HERE / "observed-2146.json")["posthoc_checks"]
    shared = sum(extra["shared_checks_seconds"].values())
    if room == HONKA:
        audit = read(HERE / "honka-continuation.json")
        host = sum(extra["honka_close_seconds"].values()) + audit["metadata_host_s"]
        local = audit["fixture_elapsed_estimate_s"] + audit["local_check_s"]
        return shared + host + local, shared / 2 + host
    case = read(HERE / "recovery-evidence.json")
    transfers = [t for t in case["charges"]["shared_exports"] if JOB in t["jobs"]]
    host = shared / 2 + sum(t["seconds"] / len(t["jobs"]) for t in transfers)
    elapsed = shared + sum(t["seconds"] for t in transfers)
    elapsed += case["cases"][JOB]["local_seconds"] + extra["local_room1_v1_seconds"]
    return elapsed, host


def accounting(room, first, seconds, previous=0.0):
    elapsed, host = prior_usage(room)
    host += previous
    elapsed += previous
    increment = (host + seconds) * HOURLY / 3600
    return dict(
        fit_and_evaluation_seconds=seconds,
        round_instance_estimate_usd=seconds * HOURLY / 3600,
        previous_worker_s=previous,
        recovery_seconds=elapsed + seconds,
        recovery_instance_estimate_usd=increment,
        recovery_model_responses=0,
        recovery_model_equivalent_usd=0,
        cumulative_seconds=first["seconds"] + elapsed + seconds,
        cumulative_observed_usd=first["model"] + first["instance"] + increment,
        cumulative_meter_complete=False,
        paid_api_usd=0,
        aws_billed_usd=None,
    )


def checkpoint(room):
    """Normalize the two frozen ledgers while retaining their original failure receipts."""
    if room == HONKA:
        prior = read(HERE / "observed-2146.json")["honka"]
        audit, proof = honka_records(HERE, prior)
        replay = prior["replay"]
        usage = prior["charged"]
        first = dict(dispatch=prior["dispatch"], failed=replay["failure"], seconds=usage["seconds"],
                     model=usage["model_equivalent_usd"], instance=usage["instance_estimate_usd"])
        files = {**audit["files"], "replay.json": replay["receipt"]}
        return first, proof, files, audit["source_index"]
    if room != ROOM:
        raise ValueError("No verified replay for this room")
    snapshot = read(HERE / "interim.json")
    replay = snapshot["failure_evidence"][JOB]
    first = next(r for r in snapshot["attempts"] if r["name"] == JOB)
    files = {
        "failed-usage.json": replay["meter_sha256"],
        "replay.json": replay["replay_sha256"],
        "jobs/room/receipt.json": "01eed5cdbb3b14218aa3726c2d274d1f20be3e69a882c2dbaf78cb2d211ea30f",
        "jobs/room/input.json": "3a90d4efd95e90b76eecdcd9f924fefa737bb1aaf5e7b17f9f59cecc296439b8",
    }
    return first, read(HERE / "replay-room1-v1.json"), files, SOURCES


def verify_source(job, first, proof, pins, source_index):
    """Verify the same script, data and both outputs before copying only the editor GLB."""
    files = {**pins, "dispatch.json": first["dispatch"], "failure.json": first["failed"],
             "split.json": proof["split"]}
    for i, role in enumerate(("room", "rebuild")):
        files[f"jobs/{role}/work/scene.glb"] = proof["static"]["exports"][i]["sha256"]
        files[f"jobs/{role}/work/groups.json"] = proof["groups_sha256"]
    if not valid_index(job, files) or (job / "delivery.json").exists():
        raise ValueError("Changed or already delivered replay checkpoint")
    if (
        proof["dispatch"] != first["dispatch"]
        or not read(job / "run/fit.json")
        or read(job / "run/workflow.json") != "unified"
    ):
        raise ValueError("Wrong fit or replay condition")
    editor = job / "jobs/room"
    receipt = read(editor / "receipt.json")
    recorded = {**read(editor / "input.json"), **receipt["artifacts"]}
    names = [str(p.relative_to(editor / "work")) for p in build_sources(editor / "work")]
    refs = {name: recorded[name] for name in names}
    if hashlib.sha256(json.dumps(refs, sort_keys=True).encode()).hexdigest() != source_index:
        raise ValueError("Wrong program and input index")
    if not all(valid_index(job / "jobs" / role / "work", refs) for role in ("room", "rebuild")):
        raise ValueError("Different editor and replay program dependencies")
    return files


def training_index(split, inputs, cameras):
    train, held = split["model_frames"], split["review_frames"]
    if split["layout"] or set(train) & set(held) or set(cameras) != set(map(str, train)):
        raise ValueError("Unexpected modeling cameras or RoomPlan")
    expected = {"cameras.json": inputs["cameras.json"]}
    for frame in train:
        for name in (f"frame_{frame:05}.jpg", f"depth_{frame:05}.png", f"conf_{frame:05}.png"):
            expected[name] = split["frame_files"][str(frame)][name]
    received = {
        k: v
        for k, v in inputs.items()
        if k.startswith(("frame_", "conf_", "depth_")) or k == "cameras.json"
    }
    if received != expected:
        raise ValueError("Missing, changed or held frame in fitter inputs")
    return expected


def fit(job, proof):
    """The isolated work directory receives only fit inputs. No held scan is linked yet."""
    src = job / "jobs/room"
    selected = training_index(
        read(job / "split.json"), read(src / "input.json"), read(src / "work/cameras.json")
    )
    editor = Path("jobs/room/work")
    for name in [*selected, "groups.json", "scene.glb"]:
        finish.transfer(src / "work" / name, editor / name)
    atomic_json(editor.parent / "input.json", selected)
    original = proof["static"]["exports"][0]["sha256"]
    if not valid_index(
        editor, {**selected, "scene.glb": original, "groups.json": proof["groups_sha256"]}
    ):
        raise ValueError("Staged fit differs from the original editor")
    finish.align()
    target = Path("jobs/aligned/work")
    record = read(target / "refine.json")
    sha = digest(target / "scene.glb")
    if (
        record.get("skipped")
        or record["checks"]["input_sha256"] != original
        or record["checks"]["output_sha256"] != sha
    ):
        raise ValueError("Wrong calibration endpoint")
    return sha


def measure(job, data, sha, room, role="aligned"):
    """Open only the fixed version to the independent supplemental scorer."""
    import final_metrics

    if role == "aligned":
        atomic_json("delivery.json", dict(sha256=sha, supplemental=True, native_published=False))
    finish.transfer(job / "split.json", Path("split.json"))
    row, scan, _ = final_metrics.registered_scan(data, room, Path("split.json"))
    Path("raw").symlink_to(scan, target_is_directory=True)
    # A deadline must also terminate Blender, which is a child of the scoring worker.
    with subprocess.Popen(
        [sys.executable, "-B", HERE / "preview_score.py", data, role],
        start_new_session=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"),
    ) as worker:
        try:
            code = worker.wait()
        except BaseException:
            if worker.poll() is None:
                os.killpg(worker.pid, signal.SIGKILL)
            raise
        if code:
            raise subprocess.CalledProcessError(code, worker.args)
    result = read("measurement.json")
    held = {str(i) for i in read(job / "split.json")["review_frames"]}
    if (result["sha256"] != sha or result["endpoint"] != role or result["split"] != digest(job / "split.json")
            or result["scene"] != room or len(held) != 20 or set(result["frames"]) != held):
        raise ValueError("Independent score points to another scene")
    strict = None
    if (result["pixel_coverage"] is not None and result["held"]["within_50mm"]["mean"] is not None
            and result["held"]["ssim_y"]["mean"] is not None
            and result["node_tests"]["tested"] == result["mesh_nodes"]):
        strict = screen(result, row["qc"])
    return dict(measurement=digest("measurement.json"), checks=strict, missing=result["missing"])


def fitter_active():
    result = subprocess.check_output(
        [
            "systemctl",
            "list-units",
            "--no-legend",
            "--no-pager",
            "--plain",
            "--state=activating,active,reloading,deactivating",
            "office-ablation-aligned-*.service",
            "research-lr-supplement-*.service",
        ],
        text=True,
        timeout=5,
    )
    return bool(result.strip())


def wait_for_fitter():
    """The launcher can exit before its isolated systemd unit. Keep both locks until drained."""
    deadline = time.monotonic() + DRAIN
    while time.monotonic() < deadline:
        try:
            if not fitter_active():
                return True
        except (subprocess.SubprocessError, OSError):
            # Failure to read the service state is not proof that the service exited.
            pass
        time.sleep(3)
    return False


def carry_forward(previous, job, proof):
    """Continue a failed readback on its locked fit, or expose the original preview after a failed fit."""
    prior = read(previous / "recovery.json")
    groups = Path("jobs/room/work/groups.json")
    finish.transfer(job / "jobs/room/work/groups.json", groups)
    if digest(groups) != proof["groups_sha256"]:
        raise ValueError("Changed support groups")
    if "sha256" in prior:
        source = previous / "jobs/aligned/work/scene.glb"
        sha = prior["sha256"]
        endpoint = prior["candidate"]
    elif prior["phase"] == "fit":
        source = job / "jobs/room/work/scene.glb"
        sha = proof["static"]["exports"][0]["sha256"]
        endpoint = "editor-preview"
    else:
        raise ValueError("No frozen candidate to resume")
    target = Path("jobs/aligned/work/scene.glb")
    finish.transfer(source, target)
    if digest(target) != sha:
        raise ValueError("Changed frozen candidate")
    atomic_json(target.parent.parent / "receipt.json", dict(artifacts={"scene.glb": sha}))
    return sha, endpoint


def allowance(room, spent, retry):
    elapsed, host = prior_usage(room)
    drain = 0 if retry else DRAIN
    remaining = min(7500 - elapsed - spent, 100 * 3600 / HOURLY - host - spent)
    deadline = min(TIMEOUT[room], int(remaining) - drain - 10)
    if deadline <= 0:
        raise RuntimeError("No remaining supplemental budget")
    utc_limit = int(86400 - time.time() % 86400) - drain - 10
    # Allow the fitter its native 1,200 s timeout and leave a readback window.
    if min(deadline, utc_limit) < (300 if retry else 1500):
        raise RuntimeError("Insufficient supplemental or UTC budget for the next stage")
    return min(deadline, utc_limit)


def recover(root, budget, room=ROOM, *, after=None, reason=None, primary=None):
    first, proof, pins, source_index = checkpoint(room)
    job = root / "formal" / (room + "-release")
    base = root / "recovery" / job.name
    dest, number, spent, source = recovery_window.next_round(base, first["dispatch"], after, reason)
    if primary is not None:
        if primary.get(job.name) != first["failed"]:
            raise ValueError("Missing source failure in handoff")
        signal.alarm(allowance(room, spent, source is not None))
    dest.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    record = dict(
        start=time.time(),
        dispatch=first["dispatch"],
        room=room,
        replay_protocol=proof["protocol"],
        groups_sha256=proof["groups_sha256"],
        split=proof["split"],
        protocol="v3",
        worker=digest(__file__),
        scheduler=digest(recovery_window.__file__),
        round=number,
        previous=after,
        reason=reason.strip() if reason else "continue the interrupted fit",
        primary=primary,
        budget=budget,
        supplementary=True,
        native_published=False,
    )
    atomic_json(dest / "start.json", record)
    record["scored"] = False
    record["start_record"] = digest(dest / "start.json")
    record["phase"] = "source"
    drained = True
    try:
        files = verify_source(job, first, proof, pins, source_index)
        with chdir(dest):
            if source is None:
                record["phase"] = "fit"
                try:
                    sha = fit(job, proof)
                except BaseException:
                    signal.alarm(0)
                    drained = wait_for_fitter()
                    raise
                record.update(candidate="fitted", fit_seconds=time.monotonic() - start)
            else:
                record["phase"] = "resume"
                sha, record["candidate"] = carry_forward(source, job, proof)
                if read(source / "recovery.json")["scored"]:
                    record["resume_scores"] = dict(directory=source.name, receipt=digest(source / "recovery.json"))
            record.update(sha256=sha, phase="measure")
            atomic_json("frozen.json", record)
            record.update(measure(job, root / "inputs", sha, room))
        if not valid_index(job, files):
            raise ValueError("Source changed during supplemental execution")
        record.update(scored=True, phase="closed")
    except BaseException as error:
        record["failure"] = type(error).__name__
        record["error"] = str(error)[:500]
        raise
    finally:
        signal.alarm(0)
        record["usage"] = accounting(room, first, time.monotonic() - start, spent)
        record["usage"]["worker_exit_confirmed"] = drained
        record["usage"]["worker_meter_complete"] = drained
        # outcome.json is reserved by the frozen scorer for external author exports.
        atomic_json(dest / "recovery.json", record)


def run_once(room, after, reason):
    if room not in (HONKA, ROOM):
        raise ValueError("Only offline 3DHome fitting is authorized")
    import batch
    from lr6.lr6 import REGISTRATION, schedule

    formal = Path.cwd().resolve()
    root = formal.parent
    if formal.name != "formal" or batch.ROOT != root / "method":
        raise ValueError("Use the frozen method from the rev2 formal directory")
    tasks = schedule()
    primary = recovery_window.handoff(tasks, REGISTRATION)
    if fitter_active():
        raise RuntimeError("A supplemental worker is still running")
    if subprocess.run(["pgrep", "-x", "nvidia-smi"], stdout=subprocess.DEVNULL).returncode != 1:
        raise RuntimeError("GPU sampling may still be active")
    batch.resources()
    if subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    ).strip():
        raise RuntimeError("GPU has a compute client")
    if not valid_index(HERE, EVIDENCE):
        raise ValueError("Unrecognized recovery records")
    budget = batch.check_budget(root / "ledgers/verified-current.json")
    try:
        recover(root, budget, room, after=after, reason=reason, primary=primary)
    finally:
        if recovery_window.handoff(tasks, REGISTRATION) != primary:
            raise RuntimeError("Primary dispatches changed during supplemental execution")
        print("Primary receipts unchanged", len(primary), flush=True)


def expire(signum, frame):
    raise TimeoutError("Supplemental recovery deadline reached")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room", choices=[HONKA, ROOM], required=True)
    parser.add_argument("--after", help="SHA-256 of the preceding failed recovery.json")
    parser.add_argument("--reason", help="New correction, independent of held scores")
    args = parser.parse_args()
    os.umask(0o077)
    signal.signal(signal.SIGALRM, expire)
    with Path("queue.lock").open("r") as queue, Path("measurement.lock").open("r") as measurement:
        for handle in (queue, measurement):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_once(args.room, args.after, args.reason)
