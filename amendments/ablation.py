"""Audit five matched contrasts from a verified rows_lr6 table and the original receipts."""

import argparse
import json
from pathlib import Path

import numpy as np

import charges
from checkpoint import digest
from cohort import registered_rooms
from finish import read
import paired
import study_report

COUNTS = ("responses", "fresh_input", "cached_input", "output")
REGISTRATION = "f6524ee080836c6ce9b10896b8b5a2bcc7307427fd997d54588ace710089644c"


def audit_attempt(folder, task, study, seen):
    """Reconcile each dispatch once. A failed session can have usage but no final clock."""
    dispatch = read(folder / "dispatch.json")
    if dispatch["task"] != task or dispatch["registration"] != REGISTRATION:
        raise ValueError(f"Different dispatch for {folder.name}")
    item = charges.charged(folder, task, seen)
    if item != study["attempts"][folder.name]:
        raise ValueError(f"Changed charges for {folder.name}")
    timings = {}
    allowed = {"review", "targeted", "targeted-review"} if "source" in task else {"survey", "room"}
    if task.get("config", {}).get("workflow") == "handoff":
        allowed.add("builder")
    if not item["roles"].keys() <= allowed:
        raise ValueError(f"Unexpected role for {folder.name}")
    for role in item["roles"]:
        path = folder / "jobs" / role
        timings[role] = None
        receipt = path / "receipt.json"
        record = read(receipt) if receipt.exists() else {}
        if dispatch["exit"] and not (record.get("verified") and record.get("inputs_unchanged")):
            continue  # The partial ledger still carries all observed tokens.
        if charges.usage(charges.verified(folder, [role]), set())[role] != item["roles"][role]:
            raise ValueError(f"Role differs from the ledger for {folder.name}/{role}")
        start = float((path / "start").read_text())
        end = float((path / "end").read_text().split()[0])
        seconds = end - start
        if seconds <= 0 or (record["start"], record["end"], record["seconds"]) != (
            start,
            end,
            seconds,
        ):
            raise ValueError(f"Inconsistent session clock for {folder.name}/{role}")
        timings[role] = seconds
    return dict(item, session_seconds=timings, task=task)


def endpoint(row, jobs):
    """Keep only genuinely dispatched increments, including edits later rolled back."""
    for field in ("cost", "seconds"):
        charges.check_amount(sum(job[field] for job in jobs.values()), row[field])
    if row["meter_complete"] != all(job["meter_complete"] for job in jobs.values()):
        raise ValueError("Endpoint and increment metering disagree")
    roles = [role for job in jobs.values() for role in job["roles"].values()]
    totals = {name: sum(role[name] for role in roles) for name in COUNTS}
    return dict(increments=list(jobs), observed=totals, result=row)


def contrasts(rooms, endpoints):
    """Use the registered stratified room draws. Missing outcomes never become zero scores."""
    table = {r: {k: arm["result"] for k, arm in group.items()} for r, group in endpoints.items()}
    changes = study_report.differences(table, "complete")
    names = sorted(rooms)
    index = paired.draws([rooms[r]["source"] for r in names])
    summaries = {}
    for arm in changes[names[0]]:
        for room in names:
            ref, trial = endpoints[room]["complete"], endpoints[room][arm]
            complete = ref["result"]["meter_complete"] and trial["result"]["meter_complete"]
            diff = changes[room][arm]["change"]
            for name in COUNTS:
                diff[name] = trial["observed"][name] - ref["observed"][name] if complete else None
        summary = {}
        for name in changes[names[0]][arm]["change"]:
            values = np.array([changes[r][arm]["change"][name] for r in names], dtype=float)
            summary[name] = paired.paired_values(
                values, np.zeros_like(values), index, np.isfinite(values)
            )
        summaries[arm] = summary
    return dict(arm_minus_complete=changes, paired_means=summaries)


def check_analysis(software, reported):
    benchmark = Path(paired.__file__).parent
    for path in (
        benchmark / "candidate-inputs.json",
        benchmark / "evaluation.json",
        Path(paired.__file__),
        Path(study_report.__file__),
    ):
        expected = software["benchmark/" + path.name]
        if reported[path.name] != expected or digest(path) != expected:
            raise ValueError(f"Use the registered version of {path.name}")


def audit(formal, study):
    registration = formal / "registration.json"
    if digest(registration) != REGISTRATION or study["registration"] != REGISTRATION:
        raise ValueError("Wrong study")
    record = read(registration)
    check_analysis(record["software"], study["analysis_files"])
    plan = record["plan"]
    for name in ("ablations", "repairs"):
        if study["arms"][name] != plan[name]:
            raise ValueError(f"Different registered {name}")
    cohort = registered_rooms()
    rooms = {key: cohort["rooms"][key] for key in cohort["subset"]}
    if rooms.keys() != plan["ablations"].keys():
        raise ValueError("Expected the five preselected rooms")
    tasks = {task["key"]: task for task in plan["jobs"]}
    rows = paired.rows(study, "ablations")
    attempts, endpoints, seen = {}, {}, set()
    for room, arms in plan["ablations"].items():
        endpoints[room] = {}
        for arm, ref in arms.items():
            base = ref["job"]
            row = rows[room][arm]
            if row["source"] != base or row["condition"] != "clean":
                raise ValueError(f"Wrong initial build for {room}/{arm}")
            lineage = [tasks[base]]
            if ref["endpoint"] == "targeted":
                repair = plan["repairs"][base]
                if (formal / base / "failure.json").exists():
                    if repair["key"] in study["attempts"] or (formal / repair["key"]).exists():
                        raise ValueError("Repair of failed parent")
                else:
                    lineage.append(repair)
            jobs = {}
            for task in lineage:
                key = task["key"]
                if key not in attempts:
                    attempts[key] = audit_attempt(formal / key, task, study, seen)
                jobs[key] = attempts[key]
            endpoints[room][arm] = endpoint(row, jobs)
    return dict(
        registration=REGISTRATION,
        distinct_attempts=attempts,
        unique_responses=len(seen),
        observed_equivalent_usd=sum(item["cost"] for item in attempts.values()),
        endpoints=endpoints,
        **contrasts(rooms, endpoints),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("formal", type=Path)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.formal, read(args.study)), indent=2, allow_nan=False))
