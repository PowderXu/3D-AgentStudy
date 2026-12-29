"""Give the editor a running cost estimate without requesting a model response."""

import json
from pathlib import Path
import sys
import time


def equivalent(usage):
    cached = usage["cached_input_tokens"]
    fresh = usage["input_tokens"] - cached
    return (0.4 * cached + 8 * fresh + 40 * usage["output_tokens"]) / 1_000_000


def prior_seconds():
    """Count the verified discovery attempt once, excluding any queue delay."""
    prior = Path("resumed.json")
    return json.loads(prior.read_text())["active_seconds"] if prior.is_file() else 0


def update(role):
    start = float(Path("cold-start").read_text())
    prior = prior_seconds()
    survey = json.loads(Path("jobs/survey/receipt.json").read_text())
    base = equivalent(survey["tokens"])
    if role == "room" and Path("jobs/planner/receipt.json").is_file():
        base += equivalent(json.loads(Path("jobs/planner/receipt.json").read_text())["tokens"])
    if role == "room" and json.loads(Path("run/workflow.json").read_text()) == "handoff":
        builder = json.loads(Path("jobs/builder/receipt.json").read_text())
        base += equivalent(builder["tokens"])
    folder = Path("jobs", role)
    costs = {}
    positions = {}
    while not (folder / "end").exists():
        for path in (folder / "account/sessions").rglob("rollout*.jsonl"):
            with path.open("rb") as stream:
                stream.seek(positions.get(path, 0))
                while True:
                    line = stream.readline()
                    if not line.endswith(b"\n"):
                        break
                    positions[path] = stream.tell()
                    if b"token_usage_record" not in line:
                        continue
                    event = json.loads(line)
                    if event["type"] == "token_usage_record":
                        row = event["payload"]
                        costs[row["response_id"]] = equivalent(row["usage"])
        seconds = time.time() - start + prior
        total = base + sum(costs.values()) + 2.24208 * seconds / 3600
        remaining = 5 - total - 0.17
        message = (
            f"Settled estimate ${total:.3f} incl survey, editor and EC2. "
            f"Left for edits ${remaining:.3f} after QA reserve. "
            f"{len(costs)} responses counted; in-flight work extra.\n"
        )
        # Never follow paths inside the editor sandbox when writing from the host.
        tmp = folder / "estimated"
        tmp.write_text(message)
        tmp.replace(folder / "work/budget.txt")
        print(role, round(seconds), message.strip(), flush=True)
        time.sleep(5)


if __name__ == "__main__":
    update(sys.argv[1])
