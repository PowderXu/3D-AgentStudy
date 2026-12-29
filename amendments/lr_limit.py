"""Supervise only the new, isolated LR command. Never signal an existing worker."""
import json
import math
from pathlib import Path
import subprocess
import sys

from budget import equivalent


def update(account, positions, costs):
    for path in (account / "sessions").rglob("rollout*.jsonl"):
        with path.open("rb") as stream:
            stream.seek(positions.get(path, 0))
            for line in iter(stream.readline, b""):
                if not line.endswith(b"\n"):
                    break
                positions[path] = stream.tell()
                if b"token_usage_record" not in line:
                    continue
                event = json.loads(line)
                if event["type"] != "token_usage_record":
                    continue
                row = event["payload"]
                key = row["response_id"]
                cost = equivalent(row["usage"])
                if (not key or row["model"] != "gpt-6.3-astra" or not math.isfinite(cost)
                        or cost < 0 or costs.setdefault(key, cost) != cost):
                    raise ValueError("Invalid live subscription receipt")
    return sum(costs.values())


def supervise(command, account, limit):
    if not 0 < limit < 100:
        raise ValueError("No allowance for a subscription session")
    costs, positions = {}, {}
    worker = subprocess.Popen(command)
    try:
        while True:
            try:
                return worker.wait(timeout=2)
            except subprocess.TimeoutExpired:
                if update(account, positions, costs) >= limit:
                    print("Supplemental model reserve reached", flush=True)
                    return 75
    finally:
        # The transient unit owns the descendants and removes them before readback.
        if worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()


if __name__ == "__main__":
    sys.exit(supervise([sys.executable, *sys.argv[2:]], Path("/account"), float(sys.argv[1])))
