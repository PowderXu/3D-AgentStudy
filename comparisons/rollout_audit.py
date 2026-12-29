"""Read-only coverage check for the subscription launcher. Never use this to revise a frozen bill."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from budget import equivalent

FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens")


def counts(usage):
    result = {key: usage[key] for key in FIELDS}
    if (any(type(n) is not int or n < 0 for n in result.values())
            or result["cached_input_tokens"] > result["input_tokens"]):
        raise ValueError("Invalid token counts")
    return result


def session(path, *, per_turn=False):
    """Compare the last CLI total with the independent response stream, even after a cutoff."""
    thread = total = None
    efforts = []
    lifecycle = []
    responses = {}
    turn_counts = []
    truncated = False
    fingerprint = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            fingerprint.update(line)
            truncated = not line.endswith(b"\n")
            try:
                event = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if not truncated:
                    raise
                break
            kind, row = event["type"], event["payload"]
            if kind == "session_meta":
                if thread is not None or not row["id"]:
                    raise ValueError("Missing or duplicate session identity")
                thread = row["id"]
            if kind in ("turn_context", "token_usage_record"):
                if not thread or row["model"] != "gpt-6.3-astra":
                    raise ValueError("Wrong model or unattributed record")
            if kind == "turn_context":
                efforts.append(row.get("effort") or "unset")
            if kind == "token_usage_record":
                rid = row["response_id"]
                usage = counts(row["usage"])
                if not rid or responses.setdefault(rid, usage) != usage:
                    raise ValueError("Conflicting or empty response ID")
            if kind == "event_msg":
                if row["type"] in ("task_started", "task_complete", "turn_aborted"):
                    lifecycle.append(row["type"])
                    if row["type"] == "task_complete":
                        turn_counts.append(len(responses))
                if row["type"] == "token_count" and row.get("info"):
                    total = counts(row["info"]["total_token_usage"])
    observed = {key: sum(u[key] for u in responses.values()) for key in FIELDS}
    issues = []
    if truncated:
        issues.append("unterminated_line")
    turns = lifecycle.count("task_started") if per_turn else 1
    if not turns or lifecycle != ["task_started", "task_complete"] * turns:
        issues.append("incomplete_turn")
    if len(efforts) != turns or len(set(efforts)) != 1:
        issues.append("unexpected_context_count")
    if not responses or (per_turn and (len(set([0, *turn_counts])) != turns + 1
                                      or turn_counts[-1:] != [len(responses)])):
        issues.append("missing_responses")
    if total != observed:
        issues.append("missing_total" if total is None else "total_mismatch")
    return thread, responses, dict(
        log_sha256=fingerprint.hexdigest(), issues=issues,
        turns=turns, effort=efforts[0] if len(set(efforts)) == 1 else "unverified",
        responses=len(responses), observed=observed, last_total=total,
    )


def audit(account, *, per_turn=False):
    """Count one launch per CLI process or, for AHa's app-server, per turn/start."""
    starts = (account / "starts").read_text().splitlines()
    if any(line != "exec" for line in starts):
        raise ValueError("Invalid launch record")
    threads = set()
    receipts = {}
    sessions = []
    for log in sorted((account / "sessions").rglob("rollout*.jsonl")):
        thread, responses, result = session(log, per_turn=per_turn)
        if thread in threads or receipts.keys() & responses.keys():
            raise ValueError("Repeated thread or response across rollouts")
        if thread:
            threads.add(thread)
        receipts.update(responses)
        sessions.append(result)
    gaps = [s for s in sessions if s["issues"]]
    expected = sum(s["turns"] for s in sessions)
    totals = {key: sum(u[key] for u in receipts.values()) for key in FIELDS}
    return receipts, dict(
        starts=len(starts), logs=len(sessions), unique_threads=len(threads),
        efforts=dict(Counter(s["effort"] for s in sessions)),
        reconciled=bool(starts) and len(starts) == expected and len(threads) == len(sessions) and not gaps,
        gaps=gaps, responses=len(receipts), fresh_input=totals["input_tokens"] - totals["cached_input_tokens"],
        cached_input=totals["cached_input_tokens"], output=totals["output_tokens"],
        observed_model_equivalent_usd=equivalent(totals),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("account", type=Path)
    args = parser.parse_args()
    _, report = audit(args.account)
    print(json.dumps(report, indent=2, allow_nan=False))
