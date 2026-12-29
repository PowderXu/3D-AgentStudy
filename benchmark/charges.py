"""Recompute unique production and evaluation usage from sealed per-response records."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
from math import isclose

from budget import equivalent
from checkpoint import digest, valid_index
from finish import read


def usage(records, seen):
    rows = defaultdict(Counter)
    for rid, role, item in records:
        if not rid or rid in seen:
            raise ValueError("Duplicate or missing response ID")
        seen.add(rid)
        fresh = item["input_tokens"] - item["cached_input_tokens"]
        if min(fresh, item["cached_input_tokens"], item["output_tokens"]) < 0:
            raise ValueError("Invalid token counts")
        rows[role].update(
            responses=1,
            fresh_input=fresh,
            cached_input=item["cached_input_tokens"],
            output=item["output_tokens"],
            model_equivalent_usd=equivalent(item),
        )
    return dict(rows)


def verified(job, roles):
    for role in roles:
        record = read(job / "jobs" / role / "receipt.json")
        if (
            not record["verified"]
            or not record["inputs_unchanged"]
            or record["account"] != "ChatGPT"
            or record["models"] != ["gpt-6.3-astra"]
            or len(record["receipts"]) != record["count"]
        ):
            raise ValueError(f"Unverified receipt for {job.name}/{role}")
        for rid, item in record["receipts"].items():
            yield rid, role, item


def entries(records):
    for rid, item in records.items():
        yield rid, item["role"], item["usage"]


def check_amount(actual, recorded):
    if not isclose(actual, recorded, rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError("Per-response accounting differs from the run ledger")


def metered(job, task, dispatch, seen):
    """Return only this attempt's increment. Never count its parent again."""
    complete = True
    if dispatch["exit"] != 0:
        failure = read(job / "failed-usage.json")
        rows = usage(entries(failure["observed"]), seen)
        seconds = failure["elapsed_s"]
        model = failure["model_equivalent_observed_usd"]
        complete = failure["meter_complete"]
        compute = failure["instance_estimate_usd"]
    elif "source" in task:
        report = read(job / "accounting.json")
        stages = [report["common_review"]]
        # Development jobs run both arms after a single review. A formal job runs just one.
        executed = {"full", "targeted"}.intersection(report)
        requested = {"full", "targeted"} if task["mode"] == "both" else {task["mode"]}
        if executed != requested and (executed or not (job / "no-repair.json").is_file()):
            raise ValueError("Repair branches differ from the requested experiment")
        stages.extend(report[name]["increment"] for name in sorted(executed))
        rows = usage(verified(job, report["roles"]), seen)
        seconds = sum(s["elapsed_s"] for s in stages)
        model = sum(s["subscription_equivalent_usd"] for s in stages)
        compute = sum(s["instance_estimate_usd"] for s in stages)
    elif task["config"] is None:
        report = read(job / "outcome.json")
        if digest(job / "meter.json") != report["usage"]["receipt_sha256"]:
            raise ValueError("Meter receipt changed")
        rows = usage(entries(read(job / "meter.json")), seen)
        complete = report["meter_complete"]
        seconds = report["elapsed_s"]
        model = report["usage"]["subscription_equivalent_usd"]
        compute = report["instance_estimate_usd"]
    else:
        costs = read(job / "delivery.json")["costs"]
        rows = usage(verified(job, costs["roles"]), seen)
        seconds = costs["elapsed_s"]
        model = costs["subscription_equivalent_usd"]
        compute = costs["instance_estimate_usd"]
    check_amount(sum(row["model_equivalent_usd"] for row in rows.values()), model)
    check_amount(seconds * 2.24208 / 3600, compute)
    if seconds <= 0:
        raise ValueError("Missing delivery duration")
    return dict(
        roles=rows,
        meter_complete=complete,
        seconds=seconds,
        model_equivalent_usd=model,
        instance_estimate_usd=compute,
        cost=model + compute,
        aws_billed_usd=None,
    )


def charged(job, task, seen):
    dispatch = read(job / "dispatch.json")
    result = metered(job, task, dispatch, seen)
    with (job / "gpu.csv").open() as stream:
        peak = max((int(row[1]) for row in csv.reader(stream) if row), default=None)
    result.update(
        gpu_peak_mib=peak,
        queue_seconds=dispatch["start"] - dispatch["queued"],
        process_seconds=dispatch["end"] - dispatch["start"],
        dispatch=digest(job / "dispatch.json"),
    )
    return result


def rating(folder, seen):
    record = read(folder / "rating.json")
    job = folder / "jobs/holdout"
    inputs = read(job / "input.json")
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    if key != folder.name or not valid_index(job / "work", inputs):
        raise ValueError("Unverified review inputs")
    if record["packet"] != folder.name or record["receipt"] != digest(job / "receipt.json"):
        raise ValueError("Wrong assessment receipt")
    receipt = read(job / "receipt.json")
    if (
        receipt["tools"]
        or receipt["sha"]["work/last.txt"] != digest(job / "work/last.txt")
        or receipt["tokens"] != record["tokens"]
        or receipt["seconds"] != record["seconds"]
        or record["api_paid_usd"] != 0
    ):
        raise ValueError("Review differs from the original response")
    roles = usage(verified(folder, ["holdout"]), seen)
    if roles["holdout"]["responses"] != 1:
        raise ValueError("Unexpected assessment count")
    check_amount(roles["holdout"]["model_equivalent_usd"], record["model_equivalent_usd"])
    check_amount(record["seconds"] * 2.24208 / 3600, record["instance_estimate_usd"])
    return record
