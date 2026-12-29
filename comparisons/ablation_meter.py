"""Enforce a serial, response-level budget for each registered comparison."""

import os
from pathlib import Path
import subprocess
import time
import uuid

import batch
from checkpoint import atomic_json
from finish import read
from single_agent import ARMS, replace_once
from single_session import observe, observe_logs


# Stop dispatch early to leave room for a response whose usage is still pending.
LIMIT = 600
RESERVE = 94
LAST_DRAFT_RESERVE = 60
EXPANSION = ("arkit-47430023", "mushroom-coffee_room", "replica-room0")
EXPANSION_LIMIT = 1650  # Leave 650 of the 2300 credits for the enclosing task.
SECOND_ROOMS = ("arkit-48018375", "arkit-41069021", "mushroom-olohuone")
SECOND_LIMIT = 1950  # One round only. Leave 350 credits for checks and analysis.
EXPANSIONS = {"expand-01": EXPANSION, "expand-02": SECOND_ROOMS}
SELF_ROOMS = (*ARMS, *EXPANSION)
SELF_LIMIT = 900  # Reserve 400 of the 1300 credits for supervision and the paper.
REPLICATION = "replicate-01"
REPEAT_EDITS = ("replica-room0", "mushroom-honka", "replica-room1")
REPLICATION_LIMIT = 3550  # Separate allowance for supervision, validation and writing.


def instrument(code):
    """Change the process wrapper only in the arm's private controller copy."""
    runner = code / "runner"
    replace_once(runner / "isolate", "office-ablation-$job-$$", "${CONTROL_UNIT:?}")
    replace_once(runner / "run.py", '''        subprocess.run(
            ["bash", CODE / "invoke", role],
            stdin=subprocess.DEVNULL,
            env=dict(os.environ, ROLE_LIMIT=str(hard_seconds)),
            check=False,
        )''', '''        from ablation_meter import invoke_metered
        invoke_metered(CODE, role, hard_seconds)''')


def sample(root, seen, offsets):
    if root.name in EXPANSIONS or root.name in ("self-six-01", REPLICATION):
        # Each new survey is billed once, even when copied into the unplanned draft.
        logs = root.glob("*/*/jobs/*/account/sessions/**/rollout*.jsonl")
        return round(observe_logs(logs, seen, offsets), 5)
    for room in ARMS:
        observe(root / room, seen, offsets)
    return round(sum(seen.values()), 5)


def check_idle(root):
    """A child unit can outlive the controller that held the study locks."""
    units = [read(path)["unit"] + ".service" for path in root.glob("*/*/jobs/*/meter.json")]
    if not units:
        return
    live = subprocess.check_output(
        ["systemctl", "list-units", "--plain", "--no-legend", "--no-pager", *units], text=True
    )
    if live.strip():
        raise RuntimeError("Previous model service is not finished. Reconcile usage first.")


def expansion_room(folder, role):
    batch_name = folder.parents[1].name
    for name in EXPANSIONS[batch_name]:
        paths = {
            ("runs", name + "-vanilla"): ("room",),
            ("runs", name + "-routed"): ("survey", "planner", "room"),
            ("runs", name + "-routed-targeted"): ("review",),
            (name, "draft"): ("room",),
            (name, "guided"): ("targeted", "targeted-review"),
            (name, "repair"): ("targeted", "targeted-review"),
        }
        if batch_name == "expand-02":
            paths[name, "autonomous"] = ("review", "targeted", "targeted-review")
        if role in paths.get(folder.parts[-2:], ()):
            return name
    raise ValueError("Unregistered expansion invocation")


def allowance(root, folder, role):
    if root.name == REPLICATION:
        name, branch = folder.parts[-2:]
        edits = ("targeted", "targeted-review")
        allowed = {}
        for room in SECOND_ROOMS:
            allowed["runs", room + "-routed"] = (room, ("survey", "planner", "room"))
            allowed["runs", room + "-routed-targeted"] = (room, ("review",))
            allowed[room, "draft"] = (room, ("room",))
            allowed[room, "autonomous"] = (room, ("review", *edits))
            allowed[room, "guided-new"] = (room, edits)
        for room in (*SECOND_ROOMS, *REPEAT_EDITS):
            for arm in ("guided", "repair"):
                allowed[room, arm] = (room, edits)
        for room in (*SELF_ROOMS, *SECOND_ROOMS):
            allowed[room, "guided-old"] = (room, edits)
        room, roles = allowed.get((name, branch), (None, ()))
        if folder.parents[1] != root or role not in roles:
            raise ValueError("Unregistered replication invocation")
        if room != REPEAT_EDITS[0] and not (root / REPEAT_EDITS[0] / "accepted.json").is_file():
            raise ValueError("Pilot acceptance required")
        return room, REPLICATION_LIMIT, 70, 65 if role in ("targeted", "room") else 12
    if root.name == "self-six-01":
        room = folder.parent.name
        if (room not in SELF_ROOMS or folder != root / room / "repair"
                or role not in ("review", "targeted", "targeted-review")):
            raise ValueError("Unregistered self-refinement invocation")
        return room, SELF_LIMIT, RESERVE, 65 if role == "targeted" else 12
    if root.name in EXPANSIONS:
        if root != folder.parents[1]:
            raise ValueError("Wrong study root")
        room = expansion_room(folder, role)
        minimum = 12 if role in ("survey", "planner", "review", "targeted-review") else 65
        if root.name == "expand-02":
            return room, SECOND_LIMIT, 70, minimum
        return room, EXPANSION_LIMIT, RESERVE, minimum
    allowed = {"repair": ("targeted", "targeted-review"), "draft": ("room",)}
    if folder.parent.name not in ARMS or role not in allowed[folder.name]:
        raise ValueError("Unregistered invocation")
    # The last build has no subsequent roles. Keep over five times the largest
    # observed response (10.76 credits) uncommitted for in-flight usage.
    last_draft = role == "room" and all(
        (root / name / "repair/measurement.json").is_file()
        and (name == folder.parent.name or (root / name / "draft/measurement.json").is_file())
        for name in ARMS
    )
    reserve = LAST_DRAFT_RESERVE if last_draft else RESERVE
    minimum = 12 if role == "targeted-review" else 65
    return folder.parent.name, LIMIT, reserve, minimum


def invoke_metered(code, role, seconds):
    folder = Path.cwd()
    root = folder.parents[1]
    if root != Path(os.environ["CONTROL_ROOT"]):
        raise ValueError("Unregistered study root")
    room, limit, reserve, minimum = allowance(root, folder, role)
    batch.check_budget(root.parent / "ledgers/verified-current.json")
    check_idle(root)
    seen, offsets = {}, {}
    initial = sample(root, seen, offsets)
    if initial + minimum > limit - reserve:
        raise RuntimeError("Insufficient room for another model session")
    job = folder / "jobs" / role
    unit = "home-ablation-" + uuid.uuid4().hex
    env = dict(os.environ, ROLE_LIMIT=str(seconds), CONTROL_UNIT=unit)
    atomic_json(job / "meter.json", dict(start=initial, unit=unit, limit=limit, reserve=reserve))

    def check():
        used = sample(root, seen, offsets)
        atomic_json(root / "meter.json", dict(total=used, role=role, room=room, branch=folder.name,
                                             since_start=round(used - initial, 5),
                                             responses=len(seen), timestamp=time.time()))
        if used >= limit - reserve:
            raise RuntimeError("Combined budget guard reached")

    with subprocess.Popen(["bash", code / "invoke", role], env=env,
                          stdin=subprocess.DEVNULL) as proc:
        try:
            while proc.poll() is None:
                check()
                time.sleep(1)
            check()
        finally:
            if proc.poll() is None:
                subprocess.run(["sudo", "-n", "systemctl", "stop", unit + ".service"], check=True)
                proc.wait()
                check()
