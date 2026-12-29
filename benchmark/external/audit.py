"""Reconcile the adapted external system with its private per-response subscription receipts."""

from collections import defaultdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "runner"))
from budget import equivalent
from checkpoint import digest, atomic_json
from finish import read


def sessions(account):
    for log in sorted((account / "sessions").rglob("rollout*.jsonl")):
        thread = None
        with log.open() as stream:
            for line in stream:
                if '"token_usage_record"' not in line and '"session_meta"' not in line:
                    continue
                event = json.loads(line)
                if event["type"] == "session_meta":
                    cwd = Path(event["payload"]["cwd"])
                    thread = event["payload"]["id"]
                    if "realism_authoring" in cwd.parts:
                        role = "author"
                    elif "reconstructed_objs" in cwd.parts:
                        role = "worker"
                    elif cwd.name.startswith("edit-"):
                        role = "image"
                    else:
                        role = "auxiliary"
                elif event["type"] == "token_usage_record":
                    if not thread:
                        raise ValueError("Response without its own session metadata")
                    yield thread, role, event["payload"]


def reconcile(job):
    rows = {}
    roles = defaultdict(list)
    accounts = [job / "account"]
    if (job / "jobs/layout").is_dir():
        accounts.append(job / "jobs/layout/account")
    for account in accounts:
        for thread, role, data in sessions(account):
            if account != accounts[0]:
                role = "layout"
            if data["model"] != "gpt-6.3-astra":
                raise ValueError("Unexpected model receipt")
            rid = data["response_id"]
            item = dict(thread=thread, role=role, usage=data["usage"])
            if rid in rows:
                if rows[rid] != item:
                    raise ValueError("Conflicting usage per response")
            else:
                rows[rid] = item
                roles[role].append(item["usage"])
    totals = {}
    for name, uses in roles.items():
        cached = sum(u["cached_input_tokens"] for u in uses)
        totals[name] = dict(
            responses=len(uses),
            cached_input=cached,
            fresh_input=sum(u["input_tokens"] for u in uses) - cached,
            output=sum(u["output_tokens"] for u in uses),
            subscription_equivalent_usd=sum(map(equivalent, uses)),
        )
    return rows, totals


def references(job, rows):
    root = job / "work/runs/sample"
    events = root / "reference-events.jsonl"
    references = {}
    threads = {v["thread"] for v in rows.values() if v["role"] == "image"}
    for line in events.read_text().splitlines() if events.exists() else []:
        event = json.loads(line)
        if event["provider"] != "codex":
            raise ValueError("Non-subscription reference provider")
        name = event["output"]
        image = root / name
        if not image.resolve().is_relative_to(root.resolve()):
            raise ValueError("Reference outside run")
        if event["status"] == "failed":
            references[name] = "failed"
            continue
        if event["status"] not in ("cached", "generated"):
            raise ValueError("Unknown reference operation")
        record = read(image.with_suffix(".codex.json"))
        if image.parent.name == "generated":
            sheet = image.parent.parent / "input2imagegen" / (image.stem + ".jpg")
        else:
            sheet = image.parent / "input2imagegen.jpg"
        if (
            record["provider"] != "codex-cli/image_generation"
            or record["status"] != "ok"
            or record["model"] != "gpt-6.3-astra"
            or record["thread_id"] not in threads
            or record["scan_revision"] != digest(job / "application/allowed.json")
            or record["sheet_sha256"] != digest(sheet)
            or record["output_sha256"] != digest(image)
        ):
            raise ValueError("Reference data or generation receipt mismatch")
        references[name] = record["output_sha256"]
    saved = {
        str(p.relative_to(root).with_suffix("").with_suffix(".png"))
        for p in (root / "scene_init/obj_stage/object_init").rglob("*.codex.json")
    }
    generated = {p for p, result in references.items() if result != "failed"}
    if generated != saved or (threads and not references):
        raise ValueError("Reference events and saved image receipts disagree")
    return references


def verify_coverage(job, report):
    rows = read(job / "meter.json")
    native = [r for r in rows.values() if r["role"] != "layout"]
    threads = {r["thread"] for r in native}
    starts = (job / "account/starts").read_text().splitlines()
    if not threads or starts != ["exec"] * len(threads):
        raise ValueError("Incomplete native usage. Exclude from cost comparisons")
    if "author" in report.get("stages", {}) and not any(
        r["role"] == "author" for r in native
    ):
        raise ValueError("Missing room editor receipts")
    if (job / "jobs/layout/receipt.json").is_file():
        layout = read(job / "jobs/layout/receipt.json")["receipts"]
        if {k: v["usage"] for k, v in rows.items() if v["role"] == "layout"} != layout:
            raise ValueError("Missing layout receipts")
    report["references"] = references(job, rows)
    report["meter_complete"] = True


def usage(job):
    rows, totals = reconcile(job)
    atomic_json(job / "meter.json", rows)
    return dict(
        roles=totals,
        responses=len(rows),
        subscription_equivalent_usd=sum(
            v["subscription_equivalent_usd"] for v in totals.values()
        ),
        receipt_sha256=digest(job / "meter.json"),
    )
