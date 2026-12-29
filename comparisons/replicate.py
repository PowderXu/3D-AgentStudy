"""Reopen a frozen editing handoff without copying any prior edits or agent history."""

import argparse
from contextlib import chdir, ExitStack
from pathlib import Path

import ablation_meter as meter
import expand_audit as audit
import final_metrics
import refine_room
import replay_audit
import unplanned_repair as repair
import v9_arm
import v9_assets
from checkpoint import atomic_json, digest, file_index, valid_index
from finish import check_job, read, transfer

ROOT = repair.ROOT
STUDY = ROOT.parent
PILOT = meter.REPEAT_EDITS[0]
PILOT_ARMS = ("guided", "repair", "guided-old")


def archive(name, branch):
    if branch == "guided-new":
        return ROOT / name / "draft", ROOT / name / "autonomous"
    if branch == "guided-old":
        batch = "ablate-01" if name in meter.ARMS else "expand-01"
        if name in meter.SECOND_ROOMS:
            return STUDY / "expand-02" / name / "draft", STUDY / "expand-02" / name / "autonomous"
        return STUDY / batch / name / "draft", STUDY / "self-six-01" / name / "repair"
    if name not in meter.REPEAT_EDITS or branch not in ("guided", "repair"):
        raise ValueError("Unknown frozen pair")
    if name == PILOT:
        folder = STUDY / "expand-01"
        return folder / "runs" / (name + "-routed"), folder / name / branch
    source = STUDY / "trio-05b/runs" / (name + "-routed")
    return source, STUDY / ("trio-v9" if branch == "guided" else "ablate-01") / name / "repair"


def restore_review(prior, source, asset):
    old = prior / "jobs/review"
    if read(source / "run/workflow.json") == "routed":
        review = v9_arm.common_review(source, asset)
        if digest(old / "review.json") != digest("jobs/review/review.json"):
            raise ValueError("Review differs from the original")
        return review
    check_job(old / "work")
    review = audit.check_review(prior, source, "review", digest(asset))
    if (review["prompt"] != digest(refine_room.CODE.parent / "prompts/review.txt")
            or review["policy"] != "mixed" or read(old / "receipt.json")["tools"]
            or not valid_index(old / "work", read(old / "input.json"))):
        raise ValueError("Wrong initial assessment")
    for key in ("receipt.json", "review.json", "input.json", "identity.json", "start", "end",
                "preparation", "work/last.txt", *("work/" + k for k in read(old / "input.json"))):
        transfer(old / key, Path("jobs/review") / key)
    return review


def add_guidance(work, locked, assignment, review):
    if "graph.json" in locked or "findings.json" in locked or "v9-materials.json" not in locked:
        raise ValueError("Unexpected unplanned packet")
    prompt = (work / "task.txt").read_text()
    for old, new in [("Identify defects independently from the available evidence.", "Read findings.json."),
                     ("Diagnose the most important defects yourself.", "Address the most important reported defects.")]:
        if prompt.count(old) != 1:
            raise ValueError("Unrecognized autonomous prompt")
        prompt = prompt.replace(old, new)
    (work / "task.txt").write_text(prompt)
    atomic_json(work / "findings.json", review["verdict"])
    attached = refine_room.choose_pages(review, "targeted")
    for f in review["frames"]:
        old = "page" if f in assignment["attached"] else "optional"
        new = "page" if f in attached else "optional"
        if old != new:
            (work / f"{old}{f:05}.jpg").rename(work / f"{new}{f:05}.jpg")
    assignment["attached"] = attached
    return file_index(work, work.rglob("*"))


def prepare(name, branch):
    source, prior = archive(name, branch)
    asset = refine_room.freeze(source)
    split = read(source / "split.json")
    if (digest(source / "split.json") != digest(prior / "split.json")
            or read(prior / "origin.json")["base"] != digest(asset)
            or len(set(split["review_frames"])) != 20 or set(split["model_frames"]) & set(split["review_frames"])):
        raise ValueError("Frozen draft or cameras changed")
    Path("raw").symlink_to((source / "raw").resolve(strict=True))
    for f in ("split.json", "jobs/room/work/groups.json"):
        transfer(source / f, Path(f))
    review = restore_review(prior, source, asset)
    old = prior / "jobs/targeted"
    job = Path("jobs/targeted")
    work = job / "work"
    locked = read(old / "input.json")
    assignment = read(old / "assignment.json")
    if (not valid_index(old / "work", locked) or locked["start.glb"] != digest(asset)
            or assignment["review"] != digest("jobs/review/review.json")
            or not valid_index(source / "jobs/room/work", assignment["editable"])):
        raise ValueError("Modified handoff")
    for key in locked:
        transfer(old / "work" / key, work / key)
    if branch in ("guided-new", "guided-old"):
        if read(source / "run/workflow.json") != "unplanned" or (source / "jobs/planner").exists():
            raise ValueError("Wrong draft for the new cell")
        locked = add_guidance(work, locked, assignment, review)
    for key in assignment["editable"]:
        transfer(source / "jobs/room/work" / key, work / key)
    for f in review["frames"]:
        prefix = "page" if f in assignment["attached"] else "optional"
        if digest(work / f"{prefix}{f:05}.jpg") != digest(f"jobs/review/work/page{f:05}.jpg"):
            raise ValueError("View content changed")
    if (("findings.json" in locked) != (branch != "repair")
            or (branch != "repair" and read(work / "findings.json") != review["verdict"])):
        raise ValueError("Wrong critique")
    atomic_json(job / "assignment.json", assignment)
    atomic_json(job / "input.json", locked)
    refine_room.verify_initial_packet(job)
    atomic_json("frozen.json", dict(room=name, branch=branch, base=digest(asset), split=digest("split.json"),
                prior=file_index(old, [old / "input.json", old / "assignment.json"]),
                packet=file_index(job, [job / "input.json", job / "assignment.json"]),
                review=digest("jobs/review/review.json")))
    print("verified", name, branch, digest("frozen.json"))


def run_edit(name, branch):
    source, prior = archive(name, branch)
    pin = read("frozen.json")
    job = Path("jobs/targeted")
    asset = refine_room.freeze(source)
    if (pin["base"] != digest(asset) or pin["split"] != digest("split.json")
            or pin["review"] != digest("jobs/review/review.json")
            or not valid_index(prior / "jobs/targeted", pin["prior"]) or not valid_index(job, pin["packet"])):
        raise ValueError("Sealed repair evidence changed")
    for role in ("targeted", "targeted-review"):
        if Path("jobs", role, "meter.json").exists() and not Path("jobs", role, "receipt.json").exists():
            raise RuntimeError("Unfinished paid session, reconcile first")
    result = refine_room.run_arm(source, asset, read("jobs/review/review.json"), "targeted")
    refine_room.account(source, repair.ROLES)
    if not Path("replay-audit.json").exists():
        replay_audit.audit(job / "work/candidate.glb", "jobs/targeted-replay/work/candidate.glb")
    if not Path("measurement.json").exists():
        atomic_json("measurement.json", final_metrics.evaluate(source, Path.cwd(), "targeted", STUDY / "inputs", name))
    repair.verify_measurement(read("measurement.json"), result["sha256"])
    gate, _ = audit.inspect_edit(Path.cwd(), source, branch != "repair")
    stats = audit.summarize(Path.cwd(), pin, name)
    audit.verify_endpoint(source, Path.cwd(), stats)
    roles = ["targeted"]
    if Path("jobs/targeted-review").exists():
        roles.append("targeted-review")
    stages, total = audit.verify_jobs(Path.cwd(), roles)
    repair.pin(Path("verified.json"), dict(gate=gate, stats=stats, stages=stages, handoff=digest("frozen.json")))
    print("verified", name, branch, gate["keep"], stats, total)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=(*meter.SELF_ROOMS, *meter.SECOND_ROOMS))
    parser.add_argument("action", choices=("prepare", "execute"))
    parser.add_argument("branches", nargs="+", choices=(*PILOT_ARMS, "guided-new"))
    args = parser.parse_args()
    room = ROOT / args.name
    if Path.cwd() != ROOT or refine_room.CODE != ROOT / "revise/runner":
        raise ValueError("Incorrect controller")
    with ExitStack() as stack:
        v9_assets.exclusive(STUDY, stack)
        meter.check_idle(ROOT)
        if args.name != PILOT:
            verify_pilot()
        for branch in args.branches:
            folder = room / branch
            if args.action == "prepare":
                folder.mkdir(parents=True)
            with chdir(folder):
                if args.action == "prepare":
                    prepare(args.name, branch)
                else:
                    run_edit(args.name, branch)


def verify_pilot():
    pin = read(ROOT / PILOT / "accepted.json")
    if pin["room"] != PILOT or not valid_index(ROOT, pin["files"]):
        raise ValueError("Pilot evidence changed")


if __name__ == "__main__":
    main()
