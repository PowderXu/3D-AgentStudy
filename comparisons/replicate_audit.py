"""Verify the repeated cells, archive paired evidence and enforce the pilot gate."""

from contextlib import ExitStack
from pathlib import Path
import sys

import ablation_meter as meter
from checkpoint import digest, file_index, valid_index
import expand_audit as audit
from finish import read
from replicate import PILOT, PILOT_ARMS, ROOT, STUDY, archive, verify_pilot
import unplanned_repair as repair
import v9_assets


def shared(job):
    locked = read(job / "input.json")
    task = read(job / "assignment.json")
    inputs = {
        k: v
        for k, v in locked.items()
        if k not in ("findings.json", "task.txt") and not k.startswith(("page", "optional"))
    }
    images = sorted(v for k, v in locked.items() if k.startswith(("page", "optional")))
    if len(images) != 10 or not valid_index(job / "work", locked):
        raise ValueError("Expected ten unaltered modeling pairs")
    return inputs, images, task["editable"], task["review"]


def seal(name, fresh):
    if name != PILOT:
        verify_pilot()
    room = ROOT / name
    branches = (
        ("guided", "repair", "autonomous", "guided-new")
        if fresh
        else (PILOT_ARMS if name in meter.REPEAT_EDITS else ("guided-old",))
    )
    files = []
    stages = {}
    scores = {}
    gates = {}
    packets = {}
    if fresh:
        planned = ROOT / "runs" / (name + "-routed")
        review = planned.with_name(planned.name + "-targeted")
        unplanned = repair.source_for(name)
        if digest(unplanned / "jobs/survey/receipt.json") != digest(
            planned / "jobs/survey/receipt.json"
        ) or not valid_index(planned, read(planned / "run/delivery-files.json")):
            raise ValueError("Survey or planned inputs changed")
        for key, source, roles in [
            ("planned", planned, ["survey", "planner", "room"]),
            ("draft", unplanned, ["room"]),
            ("review", review, ["review"]),
        ]:
            stages[key], total = audit.verify_jobs(source, roles)
            if key != "review":
                scores[key] = audit.summarize(
                    source, read(ROOT / "runs/registration.json")["rooms"][name], name
                )
                audit.verify_endpoint(source, source, scores[key])
                audit.verify_replay(
                    source, source / "jobs/room/work/scene.glb", source / "jobs/rebuild/work/scene.glb"
                )
            files.extend(source.glob("*.json"))
            files.extend(source.glob("jobs/*/receipt.json"))
    for branch in branches:
        dest = room / branch
        if fresh and branch != "guided-new":
            source = unplanned if branch == "autonomous" else planned
            if source == planned and digest(dest / "jobs/review/review.json") != digest(
                review / "jobs/review/review.json"
            ):
                raise ValueError("Mismatched planned reviews")
        else:
            source, prior = archive(name, branch)
            frozen = read(dest / "frozen.json")
            if (
                not valid_index(prior / "jobs/targeted", frozen["prior"])
                or not valid_index(dest / "jobs/targeted", frozen["packet"])
                or frozen["review"] != digest(prior / "jobs/review/review.json")
                or frozen["review"] != digest(dest / "jobs/review/review.json")
                or digest(source / "jobs/aligned/work/scene.glb") != frozen["base"]
                or shared(prior / "jobs/targeted") != shared(dest / "jobs/targeted")
            ):
                raise ValueError("Frozen inputs changed")
            if branch in ("guided", "repair") and frozen["packet"] != frozen["prior"]:
                raise ValueError("Repeated packet is not identical")
            for role in ("targeted", "targeted-review"):
                old = prior / "jobs" / role / "receipt.json"
                new = dest / "jobs" / role / "receipt.json"
                if (
                    old.exists()
                    and new.exists()
                    and read(old)["receipts"].keys() & read(new)["receipts"].keys()
                ):
                    raise ValueError("Reused first-round answer")
        stats = audit.summarize(dest, {"split": digest(source / "split.json")}, name)
        audit.verify_endpoint(source, dest, stats)
        scores[branch] = stats
        gate, _ = audit.inspect_edit(dest, source, branch.startswith("guided"))
        gates[branch] = gate
        roles = ["review"] if branch == "autonomous" else []
        if gate:
            packets[branch] = shared(dest / "jobs/targeted")
            roles.append("targeted")
            if gate["after"] is not None and gate["candidate"] != gate["draft"]:
                roles.append("targeted-review")
        stages[branch], total = audit.verify_jobs(dest, roles)
        for pattern in (
            "*.json",
            "jobs/*/*.json",
            "jobs/targeted*/work/*.glb",
            "run/results/*/evidence.json",
        ):
            files.extend(dest.glob(pattern))
    if packets.get("guided") != packets.get("repair"):
        raise ValueError("Planned branches received different evidence")
    if fresh and packets.get("guided-new") != packets.get("autonomous"):
        raise ValueError("Unplanned branches received different evidence")
    if name == PILOT:
        if set(branches) != set(PILOT_ARMS) or len(packets) != 3:
            raise ValueError("Incomplete pilot")
        files.extend(ROOT / "objects" / file for file in ("sample.json", "conf5.json", "data5.json"))
    path = room / ("fresh.json" if fresh else "accepted.json")
    repair.pin(
        path, dict(room=name, stages=stages, scores=scores, gates=gates, files=file_index(ROOT, files))
    )
    print("accepted", name, digest(path), total)


if __name__ == "__main__":
    with ExitStack() as stack:
        v9_assets.exclusive(STUDY, stack)
        meter.check_idle(ROOT)
        seal(sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == "fresh")
