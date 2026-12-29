"""Reconcile isolated subscription sessions against individual CLI response receipts."""

from pathlib import Path
import json
from checkpoint import digest


def receipt(folder):
    def read(path):
        return (folder / path).read_text()

    events = [json.loads(l) for l in read("events.jsonl").splitlines() if l.startswith("{")]
    completed = [e["usage"] for e in events if e["type"] == "turn.completed"]
    logs = list((folder / "account/sessions").rglob("rollout*.jsonl"))
    responses = {}
    models = set()
    for p in logs:
        for l in p.read_text().splitlines():
            row = json.loads(l)
            v = row["payload"]
            if row["type"] == "token_usage_record":
                models.add(v["model"])
                if responses.setdefault(v["response_id"], v["usage"]) != v["usage"]:
                    raise ValueError("Inconsistent usage record")
            if row["type"] == "turn_context":
                models.add(v["model"])
    tokens = {
        key: sum(v.get(key, 0) for v in responses.values())
        for key in ["input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens"]
    }
    start = float(read("start"))
    stop, code = read("end").split()
    names = ("work/task.txt", "work/last.txt", "events.jsonl")
    hashes = {n: digest(folder / n) for n in names if (folder / n).is_file()}
    expected = [f"{sha}  jobs/{folder.name}/{name}" for name, sha in hashes.items()]
    ok = (
        code == "0"
        and len(hashes) == len(names)
        and (folder / "lock").is_file()
        and read("lock").splitlines() == expected
        and "Logged in using ChatGPT" in read("status.log")
        and models == {"gpt-6.3-astra"}
        and len(completed) == 1
        and len(logs) == 1
        and bool(responses)
        and all(completed[0].get(k, 0) == v for k, v in tokens.items())
    )
    return dict(
        verified=ok,
        account="ChatGPT" if "Logged in using ChatGPT" in read("status.log") else "unverified",
        models=sorted(models),
        start=start,
        end=float(stop),
        seconds=float(stop) - start,
        tokens=tokens,
        count=len(responses),
        receipts=responses,
        cli_totals=completed,
        tools=[
            e["item"]["type"]
            for e in events
            if e["type"] == "item.completed" and e["item"]["type"] != "agent_message"
        ],
        sha=hashes,
    )
