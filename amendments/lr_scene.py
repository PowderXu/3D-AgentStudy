"""Continue failed LR stages in a private copy under the two study locks."""
from contextlib import chdir
from math import isclose
from pathlib import Path
import sys
import signal
import subprocess
import time

import batch
from checkpoint import atomic_json, digest, valid_index
from external import audit
from finish import read, transfer
import lr_assets
import lr_resume
import lr_sofa
import recovery_window

HERE = Path(__file__).resolve().parent
# Reserve time for the last editor export, a clean systemd shutdown and independent scoring.
READBACK_S = 1200
IN_FLIGHT_USD = 20


def reconcile_cutoff(path, row):
    """Reconcile stopped model sessions solely for read-only completion of a frozen scene."""
    if row.get("run", {}).get("exit") != 75:
        raise ValueError("Inspect incomplete model usage")
    job = path / ("supplement-" + row["job"])
    # This is the independent auditor used by the external comparisons.
    sys.path.insert(0, str(HERE.parent / "comparisons"))
    try:
        import rollout_audit
    finally:
        sys.path.pop(0)
    usage = row["model_usage"]
    receipts, report = rollout_audit.audit(job / "account")
    stored = read(job / "meter.json")
    counts = {key: rollout_audit.counts(r["usage"]) for key, r in stored.items()}
    if (digest(job / "meter.json") != usage["receipt_sha256"] or receipts != counts
            or not report["starts"] == report["unique_threads"] == report["logs"] == usage["started"]
            or any(g["issues"] != ["incomplete_turn"] for g in report["gaps"])
            or not isclose(report["observed_model_equivalent_usd"], row["usage"]["round_model_equivalent_usd"])):
        raise ValueError("Unreconciled cutoff")
    return dict(prior=digest(path / "recovery.json"), auditor=digest(rollout_audit.__file__),
                report=report, readback_only=True)


def allocations(root, name, after, reason):
    """Use an existing asset once and debit diagnostics and all previous rounds."""
    first, elapsed, host = lr_sofa.original_usage(name)
    folder = root / "recovery" / name
    receipt = None
    if name == lr_sofa.JOB:
        base = folder / "sofa"
        receipt = sorted([base, *folder.glob("sofa.round-*")])[-1] / "recovery.json"
        _, _, seconds, _ = recovery_window.history(base, first["dispatch"], completed_asset=receipt)
        elapsed += seconds
        host += seconds
    base = folder / "scene"
    dest, number, spent, source = recovery_window.next_round(base, first["dispatch"], after, reason)
    model = 0
    audits = []
    for path in [base, *folder.glob("scene.round-*")]:
        if path.exists():
            row = read(path / "recovery.json")
            if not row["usage"]["worker_meter_complete"]:
                if not source:
                    raise ValueError("Audit the prior meter before committing more time")
                audits.append(reconcile_cutoff(path, row))
            model += row["usage"]["round_model_equivalent_usd"]
    return first, receipt, dest, number, source, elapsed + spent, host + spent, model, audits


def prepare_scope(original, dest, name, receipt, model_limit):
    job = dest / name
    staged = lr_resume.prepare(original, job, model_limit=model_limit, sofa_receipt=receipt)
    for directory in ("account", "work/home", "work/cache"):
        (job / directory).mkdir(parents=True)
    (dest / "repo").symlink_to(job / "repo", target_is_directory=True)
    (dest / "trellis.lock").symlink_to(original.parent / "trellis.lock")
    if not valid_index(lr_sofa.EXTERNAL, {
        "scope.sh": "4957378ecdddab1a596d2a7879b5cbef1775096be54096c88c7e803f93d187fb",
    }):
        raise ValueError("Unrecognized systemd scope")
    if not valid_index(job, {"application/codex": digest(lr_sofa.EXTERNAL / "codex")}):
        raise ValueError("Wrong subscription wrapper")
    return staged


def scoped(job, action, seconds, record):
    """Keep the upstream isolation, mount policy and subscription. Bound only this command."""
    if seconds < 1:
        raise TimeoutError("No time remaining for the service")
    scope = (lr_sofa.EXTERNAL / "scope.sh").read_text()
    scope = scope.replace("RuntimeMaxSec=7500", f"RuntimeMaxSec={seconds} -p TimeoutStopSec=15")
    script = job.parent / f"{action}.sh"
    script.write_text(scope)
    log = job / f"{action}.log"
    receipt = dict(limit_s=seconds, source=digest(script), start=time.time())
    record[action] = receipt
    atomic_json(job / (action + ".start.json"), receipt)
    deadline = time.monotonic() + seconds + 45
    try:
        with log.open("x") as output:
            code = subprocess.run(["bash", script, job.name, action], cwd=job.parent, stdout=output,
                                  stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
    finally:
        receipt["drained"] = lr_sofa.wait_for_exit(deadline, units_idle)
        if not receipt["drained"]:
            raise RuntimeError("Supplemental service exit unconfirmed")
    receipt.update(exit=code, end=time.time(), log=digest(log))
    atomic_json(job / (action + ".json"), receipt)
    return code


def select(job, record, remaining):
    """Precedence follows the native trial. No held measurements exist at selection."""
    scene = job / lr_assets.SCENE
    pipeline = scene / ".litereality/pipeline.json"
    stages = read(pipeline)["stages"] if pipeline.is_file() else {}
    record["stages"] = {k: v["status"] for k, v in stages.items()}
    author = scene / "realism_authoring"
    preview = author / "room_preview/Room.glb"
    seed = scene / "scene_init/scene_stage/room_init/room_preview/Room.glb"
    candidates = [("preview", preview), ("seed", seed)]
    source = author / "room/Room.py"
    if record["stages"].get("publish") == "completed" and record["run"]["exit"] == 0:
        before = digest(preview)
        verified = scoped(job, "acceptance", remaining, record) == 0
        if digest(preview) != before:
            raise ValueError("Preview changed during acceptance")
        record["adapted_acceptance"] = verified
    elif source.is_file() and remaining > 0:
        before = digest(source)
        if scoped(job, "freeze", remaining, record) == 0:
            rebuilt = author / "frozen_preview"
            if digest(source) != before or digest(rebuilt / "build_room.py") != before:
                raise ValueError("Rebuilt a different editor script")
            candidates.insert(0, ("unpublished_rebuild", rebuilt / "Room.glb"))
    for label, model in candidates:
        if model.is_file():
            if model.resolve() != job.resolve() / model.relative_to(job):
                raise ValueError("Export escapes the isolated scene")
            record.update(candidate=label, source=str(model.relative_to(job)), sha256=digest(model))
            return model
    raise RuntimeError("No whole-room export from this continuation")


def meter(job, record):
    """Record observed tokens even after an interrupted command. Inherited assets cost zero here."""
    usage = audit.usage(job)
    rows = read(job / "meter.json")
    starts = job / "account/starts"
    count = starts.read_text().splitlines() if starts.exists() else []
    usage["started"] = len(count)
    threads = {r["thread"] for r in rows.values()}
    usage["complete"] = count == ["exec"] * len(threads)
    if "run" in record:
        log = (job / "run.log").read_text(errors="replace").splitlines()
        usage["complete"] &= "Logged in using ChatGPT" in log and "exit" in record["run"]
        if record["run"].get("exit") not in (0, 1):
            usage["complete"] = False
        if "author" in record.get("stages", {}) and "author" not in usage["roles"]:
            usage["complete"] = False
    if "image" in usage["roles"]:
        try:
            usage["references"] = audit.references(job, rows)
        except (KeyError, OSError, ValueError):
            usage["complete"] = False
    return usage


def units_idle():
    output = subprocess.check_output([
        "systemctl", "list-units", "--no-legend", "--plain", "--no-pager",
        "--state=activating,active,reloading,deactivating", "research-lr-supplement-*.service",
    ], timeout=5)
    return not output.strip()


def generate(original, job, asset, limit, deadline, record):
    staged = prepare_scope(original, job.parent, job.name, asset, limit)
    record.update(stage=staged["stage"], continuation=digest(job / "continuation.json"))
    ledger = original.parent.parent / "ledgers/verified-current.json"
    if batch.check_budget(ledger) != record["budget"] or not units_idle():
        raise RuntimeError("Allowance or resource availability changed")
    record["phase"] = "native"
    # Systemd reaps the whole supplemental cgroup, including the protected model supervisor.
    scoped(job, "run", int(deadline - time.monotonic()) - READBACK_S - 360, record)
    remaining = int(deadline - time.monotonic()) - READBACK_S
    record["phase"] = "select"
    model = select(job, record, remaining)
    if (not valid_index(job / "application", staged["application"])
            or not valid_index(job / "repo", staged["repo"])
            or not valid_index(job / "inputs/sample", read(job / "application/allowed.json"))):
        raise ValueError("Continuation inputs changed")
    return model


def freeze(original, dest, source, record):
    work = dest / "jobs/author/work"
    transfer(source, work / "scene.glb")
    if digest(work / "scene.glb") != record["sha256"]:
        raise ValueError("Changed selected scene")
    groups = dest / "jobs/room/work/groups.json"
    groups.parent.mkdir(parents=True)
    atomic_json(groups, [])
    record.update(groups_sha256=digest(groups), phase="measure")
    if digest(original / "split.json") != record["split"]:
        raise ValueError("Changed training split")
    atomic_json(dest / "frozen.json", record)


def accounting(first, elapsed, host, model, seconds, usage, idle):
    increment = usage["subscription_equivalent_usd"]
    estimate = (host + seconds) * lr_sofa.RATE
    cumulative = model + increment + estimate if increment is not None else None
    return dict(fit_and_evaluation_seconds=seconds, worker_exit_confirmed=idle,
                worker_meter_complete=idle and usage["complete"], cumulative_meter_complete=False,
                round_model_equivalent_usd=increment, round_instance_estimate_usd=seconds * lr_sofa.RATE,
                recovery_seconds=elapsed + seconds, recovery_observed_usd=cumulative,
                cumulative_seconds=first["seconds"] + elapsed + seconds,
                cumulative_observed_usd=first["model"] + first["instance"] + cumulative
                if cumulative is not None else None,
                paid_api_usd=0, aws_billed_usd=None)


def recover(root, name, budget, after, reason, primary, measure):
    """Entry from room1_fit with an already-checked device, subscription, ledger and both locks."""
    original = root / "formal" / name
    first, asset, dest, number, prior, elapsed, host, model, audits = allocations(root, name, after, reason)
    if primary.get(name) != first["failed"] or not units_idle():
        raise ValueError("Unverified handoff")
    remaining = int(min(7500 - elapsed, 86400 - time.time() % 86400)) - 60
    limit = 100 - model - (host + remaining) * lr_sofa.RATE - IN_FLIGHT_USD
    if (remaining < (300 if prior else READBACK_S + 900) or
            (not prior and limit <= 0) or model + (host + remaining) * lr_sofa.RATE > 100):
        raise RuntimeError("Insufficient remaining time or model allowance")
    if prior is None and number > 1:
        last = dest.parent / ("scene" if number == 2 else f"scene.round-{number - 1:04}")
        if "run" in read(last / "recovery.json"):
            raise RuntimeError("Inspect the interrupted native checkpoint before any new model call")
    start = time.monotonic()
    job = dest / ("supplement-" + name)
    record = dict(job=name, room=name[3:], dispatch=first["dispatch"], primary=primary,
                  start=time.time(), previous=after, budget=budget, round=number,
                  protocol="v3", supplementary=True, native_published=False, worker=digest(__file__),
                  split=digest(original / "split.json"), limit_s=remaining, cutoff_audits=audits,
                  reason=reason.strip() if reason else "continue the retained stage in an isolated copy")
    dest.mkdir(parents=True)
    atomic_json(dest / "start.json", record)
    record.update(start_record=digest(dest / "start.json"), phase="prepare", scored=False)
    if audits:
        atomic_json(dest / "cutoff-audits.json", audits)
    try:
        if prior is None:
            source = generate(original, job, asset, limit, start + remaining, record)
        else:
            previous = read(prior / "recovery.json")
            record.update(candidate=previous["candidate"], sha256=previous["sha256"])
            source = prior / "jobs/author/work/scene.glb"
            if previous["scored"]:
                record["resume_scores"] = dict(directory=prior.name, receipt=digest(prior / "recovery.json"))
        freeze(original, dest, source, record)
        signal.alarm(max(1, int(start + remaining - time.monotonic())))
        with chdir(dest):
            record.update(measure(original, root / "inputs", record["sha256"], name[3:], "author"))
        # No LR support-group declaration exists. Do not attempt to synthesize one on retry.
        record["missing"].pop("group_tests", None)
        record.update(scored=True, phase="closed")
    except BaseException as exc:
        record.update(failure=type(exc).__name__, error=str(exc)[:400])
        raise
    finally:
        signal.alarm(0)
        idle = False
        usage = dict(complete=False, subscription_equivalent_usd=None)
        try:
            idle = units_idle()
            if idle and not job.exists():
                usage = dict(complete=True, subscription_equivalent_usd=0, responses=0)
            elif idle:
                usage = meter(job, record)
        except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
            record["meter_error"] = type(exc).__name__
        record["model_usage"] = usage
        record["usage"] = accounting(first, elapsed, host, model, time.monotonic() - start, usage, idle)
        atomic_json(dest / "recovery.json", record)
