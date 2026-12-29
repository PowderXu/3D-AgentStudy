"""Dispatch only the six authorized LiteReality jobs in the otherwise frozen rev2 study."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time

import batch

REGISTRATION = "f6524ee080836c6ce9b10896b8b5a2bcc7307427fd997d54588ace710089644c"
ALLOWED = (
    "lr-mushroom-kokko",
    "lr-arkit-42444953",
    "lr-arkit-45663149",
    "lr-replica-room1",
    "lr-replica-room2",
    "lr-mushroom-honka",
)
# This regular file reserves the first excluded path for the already-running legacy
# process. Its job.exists() check stops before any model call or receipt creation.
BOUNDARY = Path("lr-replica-office3")


def schedule():
    if batch.digest("registration.json") != REGISTRATION:
        raise ValueError("Unexpected rev2 registration")
    record = batch.read("registration.json")
    if batch.digest("external-source.json") != record["upstream"] or batch.versions() != record["software"]:
        raise ValueError("Registered upstream or runner changed")

    plan = record["plan"]
    keep = []
    omitted = []
    for job in plan["jobs"]:
        if job["config"] is None and job["key"] not in ALLOWED:
            omitted.append(job["key"])
        else:
            keep.append(job)
    lr = [job["key"] for job in keep if job["config"] is None]
    if tuple(lr) != ALLOWED or len(omitted) != 18 or omitted[0] != BOUNDARY.name:
        raise ValueError("Unexpected LiteReality job selection")
    attempted = {p.parent.name for p in Path(".").glob("lr-*/dispatch.json")}
    if not attempted.issubset(ALLOWED):
        raise ValueError(f"Unlisted LiteReality attempts: {attempted.difference(ALLOWED)}")
    print("LiteReality allowed", lr, "attempted", sorted(attempted), "remaining", len(lr) - len(attempted))
    print("Omitted only", omitted)
    print("Other initial jobs", len(keep) - len(lr), "repairs", len(plan["repairs"]))
    return keep + list(plan["repairs"].values())


def verify_handoff():
    # batch.py releases the lock before Python prints the traceback. The shell
    # writes the end marker only after that process has exited and flushed its log.
    end = Path("../m5-1220-03.end")
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if end.is_file() and end.read_text().endswith("\n"):
            break
        time.sleep(0.2)
    else:
        raise RuntimeError("No complete exit record for m5-1220-03. Inspect before resuming.")
    expected = f"RuntimeError: Inspect {BOUNDARY} before resuming. No automatic resubmission."
    log = Path("../m5-1220-03.log").read_text().splitlines()
    if end.read_text().split()[-1:] != ["1"] or log[-1:] != [expected]:
        raise RuntimeError("Previous controller stopped before the planned boundary. Inspect it.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--budget", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--after-legacy", action="store_true")
    args = parser.parse_args()
    if args.check:
        schedule()
        batch.check_budget(args.budget)
        return

    with Path("queue.lock").open("a") as lock:
        if args.after_legacy:
            print("Waiting for m5-1220-03 at", BOUNDARY)
            fcntl.flock(lock, fcntl.LOCK_EX)
            verify_handoff()
            subprocess.run([Path(os.environ["CODEX_BIN"]) / "codex", "login", "status"], check=True)
        else:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        if not BOUNDARY.is_file() or batch.read(BOUNDARY)["allowed"] != list(ALLOWED):
            raise ValueError("Missing or changed legacy dispatch guard")
        jobs = schedule()
        queued = float(Path("queued").read_text())
        for task in jobs:
            batch.run_one(task, args.data, REGISTRATION, args.budget, queued)


if __name__ == "__main__":
    os.umask(0o077)
    main()
