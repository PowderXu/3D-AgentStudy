"""Read-only primary handoff check and append-only supplemental attempts.

Both primary locks must be held by the caller for the entire operation.
"""
import math
from pathlib import Path

from checkpoint import digest
from finish import read


def handoff(tasks, registration):
    """Pending tasks are fine. An in-flight or unaccounted dispatch is not a gap."""
    expected = {task["key"] for task in tasks}
    if any(p.parent.name not in expected for p in Path(".").glob("*/dispatch.json")):
        raise RuntimeError("Unknown primary dispatch")
    closed = {}
    for task in tasks:
        job = Path(task["key"])
        if not job.exists():
            continue
        if "source" in task and (Path(task["source"]) / "failure.json").exists():
            raise RuntimeError("Unexpected repair of failed parent")
        path = job / "dispatch.json"
        if not path.is_file() or job.is_symlink():
            raise RuntimeError(f"Missing primary dispatch in {job}")
        state = read(path)
        if (state["task"] != task or state["registration"] != registration
                or "exit" not in state or "end" not in state):
            raise RuntimeError(f"Unclosed or mismatched dispatch in {job}")
        terminal, failure = job / "terminal.json", job / "failure.json"
        if terminal.exists() == failure.exists():
            raise RuntimeError(f"Missing or conflicting terminal evidence in {job}")
        marker = failure if state["exit"] else terminal
        row = read(marker)
        if row["dispatch"] != digest(path):
            raise ValueError(f"Wrong dispatch for {job}")
        if state["exit"]:
            if (row["terminal_method_failure"] is not True or not row["reason"].strip()
                    or digest(job / "failed-usage.json") != row["usage"]):
                raise ValueError(f"Unreviewed primary failure in {job}")
        elif row["registration"] != registration or not row["result"]:
            raise ValueError(f"Wrong primary receipt in {job}")
        closed[job.name] = digest(marker)
    return closed


def history(base, dispatch, *, completed_asset=None):
    """Bind each retry to the previous closed run. Never read held scores to select a file."""
    previous = None
    asset = None
    total = 0.0
    reasons = set()
    paths = [base, *sorted(base.parent.glob(base.name + ".round-*"))] if base.exists() else []
    if not paths and any(base.parent.glob(base.name + ".round-*")):
        raise ValueError("Missing first recovery")
    for number, path in enumerate(paths, 1):
        expected = base if number == 1 else base.with_name(f"{base.name}.round-{number:04}")
        result = path / "recovery.json"
        if path != expected or path.is_symlink() or not result.is_file():
            raise RuntimeError("Inspect incomplete recovery before continuing")
        row = read(result)
        start = read(path / "start.json")
        if (row["dispatch"] != dispatch or row["previous"] != previous
                or row["round"] != number or row["start_record"] != digest(path / "start.json")
                or any(row[k] != v for k, v in start.items())):
            raise ValueError("Wrong recovery history")
        ready = row["phase"] == "asset_ready"
        if ready:
            if result != completed_asset or path != paths[-1]:
                raise FileExistsError("Reuse the verified asset in assembly")
            asset = result
        if row["scored"] and not row.get("missing"):
            raise FileExistsError("Keep the first measured recovery")
        seconds = row["usage"]["fit_and_evaluation_seconds"]
        if ((not row["scored"] and not ready and not row.get("failure")) or not row["usage"]["worker_exit_confirmed"]
                or not math.isfinite(seconds) or seconds <= 0):
            raise RuntimeError("Unclosed recovery or unknown spend")
        total += seconds
        previous = digest(result)
        reasons.add(row["reason"])
    if completed_asset != asset:
        raise ValueError("Missing completed asset in recovery history")
    return paths, previous, total, reasons


def next_round(base, dispatch, after, reason):
    paths, previous, spent, reasons = history(base, dispatch)
    if not paths:
        if after or reason:
            raise ValueError("Retry supplied without a previous attempt")
        return base, 1, spent, None
    if not after:
        raise FileExistsError("A retry requires the last receipt and a new reason")
    if after != previous or not reason or not reason.strip() or reason.strip() in reasons:
        raise ValueError("A retry needs the previous receipt and a distinct correction")
    number = len(paths) + 1
    # Failed staging in a later round must not obscure an earlier frozen output.
    source = None
    for path in reversed(paths):
        prior = read(path / "recovery.json")
        if prior["scored"]:
            source = path
            break
        if source is None and ("sha256" in prior or prior["phase"] == "fit"):
            source = path
    return base.with_name(f"{base.name}.round-{number:04}"), number, spent, source
