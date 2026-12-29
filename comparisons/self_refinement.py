"""Autonomous repair from each frozen fitted room. Reuse only pre-edit assets."""

import argparse
from contextlib import chdir, ExitStack
import os
from pathlib import Path
import shutil

import ablation_meter
import final_metrics
import refine_room
import replay_audit
import v9_arm
import v9_assets
from checkpoint import atomic_json, digest, file_index, valid_index
from finish import read, transfer
from single_agent import ARMS


def neutral_packet(source, original, review):
    """Use the original immutable repair inputs, with four evenly spaced view pairs."""
    prior = original / "jobs/targeted"
    inputs = read(prior / "input.json")
    assignment = read(prior / "assignment.json")
    if (assignment["review"] != digest("jobs/review/review.json")
            or inputs["start.glb"] != review["model"]
            or not valid_index(prior / "work", inputs)):
        raise ValueError("Different draft, assessment or input evidence")
    frames = review["frames"]
    if len(set(frames)) != 10 or len(frames) != 10:
        raise ValueError("Expected ten input pairs")
    attached = frames[::3]
    job = Path("jobs/targeted")
    if (job / "input.json").exists():
        if read(job / "assignment.json")["attached"] != attached:
            raise ValueError("Changed neutral view selection")
        return
    work = job / "work"
    work.mkdir(parents=True)
    for name in inputs:
        if name in ("findings.json", "task.txt") or name.startswith(("page", "optional")):
            continue
        transfer(prior / "work" / name, work / name)
    for frame in frames:
        image = Path(f"jobs/review/work/page{frame:05}.jpg")
        dest = ("page" if frame in attached else "optional") + f"{frame:05}.jpg"
        transfer(image, work / dest)
    prompt = (prior / "work/task.txt").read_text()
    prompt = prompt.replace("Read findings.json.", "Identify defects independently from the available evidence.")
    if "findings" in prompt.lower() or "independently from the available evidence" not in prompt:
        raise ValueError("Unrecognized review instruction")
    (work / "task.txt").write_text(prompt)
    locked = file_index(work, work.iterdir())
    if "findings.json" in locked or len(locked) != len(inputs) - 1:
        raise ValueError("Unexpected repair handoff")
    # Restore editable files from the initial builder, never the edited workspace.
    for name, expected in assignment["editable"].items():
        src = source / "jobs/room/work" / name
        if name in locked or digest(src) != expected:
            raise ValueError(f"Changed draft source {name}")
        transfer(src, work / name)
    atomic_json(job / "assignment.json", dict(assignment, attached=attached))
    atomic_json(job / "input.json", locked)


def prepare(study, room, source):
    tag, expected = ARMS[room.name]
    old = study / "trio-v9" / room.name
    controller = study / "trio-v9" / tag / "code"
    if digest(old / "arm.json") != expected:
        raise ValueError("Unregistered reference")
    arm = read(old / "arm.json")
    if not valid_index(controller, arm["software"]) or digest(source / "split.json") != arm["split"]:
        raise ValueError("Historical implementation or split changed")
    code = room / "revise"
    shutil.copytree(controller, code, ignore=shutil.ignore_patterns("__pycache__"))
    ablation_meter.instrument(code)
    repair = room / "repair"
    repair.mkdir()
    with chdir(repair):
        refine_room.CODE = code / "runner"
        asset = refine_room.freeze(source)
        if digest(asset) != arm["source"]:
            raise ValueError("Unexpected frozen GLB")
        Path("raw").symlink_to((source / "raw").resolve(strict=True))
        for name in ("split.json", "jobs/room/work/groups.json"):
            transfer(source / name, Path(name))
        review = v9_arm.common_review(source, asset)
        neutral_packet(source, old / "repair", review)
        refine_room.verify_initial_packet(Path("jobs/targeted"))
        atomic_json("protocol.json", dict(arm=expected, split=arm["split"], draft=arm["source"],
                    code=file_index(code, code.rglob("*")), inputs=digest("jobs/targeted/input.json"),
                    assignment=digest("jobs/targeted/assignment.json"), review=digest("jobs/review/review.json")))
        print(room.name, "neutral views", review["frames"][::3], digest("protocol.json"))


def repair_room(study, room, source):
    code = room / "revise"
    config = read("protocol.json")
    if (refine_room.CODE != code / "runner" or not valid_index(code, config["code"])
            or digest("jobs/targeted/input.json") != config["inputs"]
            or digest("jobs/targeted/assignment.json") != config["assignment"]
            or digest("jobs/review/review.json") != config["review"]
            or digest("split.json") != config["split"]):
        raise ValueError("Unsealed repair inputs")
    asset = source / "jobs/aligned/work/scene.glb"
    if digest(asset) != config["draft"]:
        raise ValueError("Frozen asset changed")
    review = read("jobs/review/review.json")
    result = refine_room.run_arm(source, asset, review, "targeted")
    print("selection", result["accepted"], result["errors"])
    candidate = Path("jobs/targeted/work/candidate.glb")
    if Path("jobs/targeted/rebuild.json").exists():
        replay_audit.audit(candidate, Path("jobs/targeted-replay/work/candidate.glb"))
    selected = final_metrics.evaluate(source, Path.cwd(), "targeted", study / "inputs", room.name)
    if selected["sha256"] != result["sha256"] or len(selected["frames"]) != 20:
        raise ValueError("Selection and evaluation disagree")
    atomic_json("measurement.json", selected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("room", choices=ARMS)
    parser.add_argument("action", choices=("prepare", "execute"))
    args = parser.parse_args()
    root = Path(os.environ["CONTROL_ROOT"])
    room = root / args.room
    study = root.parent
    source = v9_assets.draft_source(study, room.name)
    with ExitStack() as stack:
        v9_assets.exclusive(study, stack)
        if args.action == "prepare":
            prepare(study, room, source)
        else:
            with chdir(room / "repair"):
                repair_room(study, room, source)


if __name__ == "__main__":
    main()
