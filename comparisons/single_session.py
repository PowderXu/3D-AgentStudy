"""Keep the decision thread across stages. Reviewers always start from scratch."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

from checkpoint import atomic_json, digest


def read(path):
    return json.loads(path.read_text())


def history(job):
    log, = (job / "account/sessions").rglob("rollout*.jsonl")
    return log


def continue_thread(job, previous):
    """Copy only this arm's own conversation. Keep prior stage receipts immutable."""
    if (job / "start").exists():
        raise FileExistsError(job)
    prior = read(previous / "receipt.json")
    if not prior["verified"] or not prior["inputs_unchanged"]:
        raise ValueError("Unverified previous stage")
    log = history(previous)
    with log.open() as stream:
        meta = json.loads(next(stream))
    thread = str(uuid.UUID(meta["payload"]["id"]))
    if meta["type"] != "session_meta" or log.is_symlink():
        raise ValueError("Invalid history")
    dest = job / log.relative_to(previous)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    shutil.copyfile(log, dest)
    if digest(dest) != digest(log):
        raise ValueError("Incomplete handoff")
    # The resumed CLI appends to its own copy. No prior filesystem or account is mounted.
    with log.open() as stream:
        records = {}
        for line in stream:
            event = json.loads(line)
            if event["type"] == "token_usage_record":
                row = event["payload"]
                records[row["response_id"]] = row["usage"]
    if not records or any(records.get(k) != v for k, v in prior["receipts"].items()):
        raise ValueError("History lacks prior receipts")
    atomic_json(job / "prefix.json", dict(thread=thread, prior=records, sha=digest(log),
                                           size=log.stat().st_size))
    (job / "account/resume-id").write_text(thread)


def stage_usage(folder, events, responses, completed):
    """Validate either cumulative or turn totals. Return newly incurred usage only."""
    prefix = folder / "prefix.json"
    if not prefix.exists():
        return responses, completed
    import hashlib
    base = read(prefix)
    started = [e["thread_id"] for e in events if e["type"] == "thread.started"]
    if started != [base["thread"]]:
        raise ValueError("CLI did not resume the specified thread")
    with history(folder).open("rb") as stream:
        if hashlib.sha256(stream.read(base["size"])).hexdigest() != base["sha"]:
            raise ValueError("Conversation prefix changed")
    if any(responses.get(k) != v for k, v in base["prior"].items()):
        raise ValueError("Inherited receipts changed")
    fresh = {k: v for k, v in responses.items() if k not in base["prior"]}
    fields = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")
    def totals(items):
        return {k: sum(u.get(k, 0) for u in items.values()) for k in fields}

    if len(completed) == 1 and all(completed[0].get(k, 0) == v for k, v in totals(responses).items()):
        completed = [totals(fresh)]
    return fresh, completed


def credits(usage):
    fresh = usage["input_tokens"] - usage["cached_input_tokens"]
    if min(fresh, usage["cached_input_tokens"], usage["output_tokens"]) < 0:
        raise ValueError("Negative token count")
    return (200 * fresh + 10 * usage["cached_input_tokens"] + 1000 * usage["output_tokens"]) / 1e6


def observe(room, seen, offsets):
    logs = (log for branch in ("draft", "repair")
            for log in (room / branch / "jobs").glob("*/account/sessions/**/rollout*.jsonl")
            if log.relative_to(room).parts[2] != "survey")
    return observe_logs(logs, seen, offsets)


def observe_logs(logs, seen, offsets):
    """Read complete responses only, including work without a final receipt."""
    for log in logs:
        with log.open("rb") as stream:
            stream.seek(offsets.get(log, 0))
            while True:
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break
                offsets[log] = stream.tell()
                if b"token_usage_record" not in line:
                    continue
                event = json.loads(line)
                if event["type"] == "token_usage_record":
                    row = event["payload"]
                    if row["model"] != "gpt-6.3-astra":
                        raise ValueError("Unexpected model")
                    value = credits(row["usage"])
                    if seen.setdefault(row["response_id"], value) != value:
                        raise ValueError("Conflicting response ID")
    return sum(seen.values())


def metered_invoke(role, hard_seconds):
    """Stop this study's own service at 265 credits per room, reserving in-flight usage."""
    from batch import check_budget
    room = Path(os.environ["SINGLE_ROOM"])
    check_budget(Path(os.environ["SINGLE_STUDY"]) / "ledgers/verified-current.json")
    job = Path("jobs") / role
    if role == "room":
        continue_thread(job, Path("jobs/planner"))
    elif role == "targeted":
        continue_thread(job, room / "draft/jobs/room")
    elif role not in ("planner", "review", "targeted-review"):
        raise ValueError("Unregistered role")
    seen, offsets = {}, {}
    def account():
        used = observe(room, seen, offsets)
        atomic_json(room / "credits.json", dict(credits=used, responses=len(seen), role=role))
        if used >= 265:
            raise RuntimeError("Room credit guard reached")

    account()
    unit = "home-single-" + uuid.uuid4().hex
    env = dict(os.environ, ROLE_LIMIT=str(hard_seconds), SINGLE_UNIT=unit)
    with subprocess.Popen(["bash", Path(__file__).with_name("invoke"), role],
                          env=env, stdin=subprocess.DEVNULL) as process:
        try:
            while process.poll() is None:
                time.sleep(2)
                account()
            account()
        finally:
            if process.poll() is None:
                subprocess.run(["sudo", "-n", "systemctl", "stop", unit + ".service"], check=True)
