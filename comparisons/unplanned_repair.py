"""Run one gated, autonomous repair on each archived No Explicit Planner draft."""

import argparse
from contextlib import chdir, ExitStack
import os
from pathlib import Path
import time

import ablation_meter as meter
import critique
import final_metrics
import refine_room
import replay_audit
import single_review
import v9_arm
import v9_assets
from checkpoint import atomic_json, digest, file_index, valid_index
from finish import check_job, check_motion, read, readback, scoring_version, transfer
from single_session import credits


ROLES = ("review", "targeted", "targeted-review")
ROOT = Path(os.environ["CONTROL_ROOT"])
STUDY = ROOT.parent


def pin(path, record):
    if path.exists():
        if read(path) != record:
            raise ValueError(f"Different sealed evidence at {path}")
    else:
        atomic_json(path, record)


def source_for(name):
    if ROOT.name in ("expand-02", meter.REPLICATION):
        source = ROOT / name / "draft"
        expected = read(source.parent / "draft-dispatch.json")["draft"]
    else:
        archive = "ablate-01" if name in meter.ARMS else "expand-01"
        source = STUDY / archive / name / "draft"
        expected = read(ROOT / "drafts.json")[name]
    work = source / "jobs/room/work"
    split = read(source / "split.json")
    measurement = read(source / "measurement.json")
    actual = [digest(source / "jobs/aligned/work/scene.glb"), digest(source / "split.json"),
              digest(source / "measurement.json")]
    if (actual != expected or read(source / "run/workflow.json") != "unplanned"
            or (work / "graph.json").exists() or (source / "jobs/planner").exists()
            or measurement["sha256"] != actual[0] or measurement["scorer"] != scoring_version()
            or not valid_index(source, read(source / "run/delivery-files.json"))):
        raise ValueError(f"Draft archive changed for {name}")
    _, scan, _ = final_metrics.registered_scan(STUDY / "inputs", name, source / "split.json")
    if ((source / "raw").resolve(strict=True) != scan.resolve(strict=True)
            or len(set(split["review_frames"])) != 20
            or set(split["review_frames"]) & set(split["model_frames"])
            or set(split["model_frames"]) != set(map(int, read(work / "cameras.json")))):
        raise ValueError(f"Inconsistent registered cameras for {name}")
    frames = critique.select(work, "mixed")
    refine_room.choose_pages(dict(frames=frames), "autonomous")
    if not set(frames) <= set(split["model_frames"]):
        raise ValueError("Invalid assessment views")
    return source


def lighting(source, asset):
    # No planned transparent surfaces. The empty route list stays in the offline fitter.
    folder = Path("jobs/material/work/modeling/jobs/room/work")
    if not Path("materials.json").exists():
        folder.mkdir(parents=True, exist_ok=True)
        pin(folder / "graph.json", {})
        single_review.materials(source, asset)
    material = read("materials.json")
    if (not valid_index(Path("jobs/material/work"), material["inputs"])
            or material["inputs"]["modeling/draft.glb"] != digest(asset)
            or material["panes"] or read(folder / "graph.json")
            or not set(material["lights"]["frames"]) <= set(read("split.json")["model_frames"])):
        raise ValueError("Unexpected offline lighting inputs")


def supplement(work):
    transfer(Path("materials.json"), work / "v9-materials.json")
    return """
Diagnose the most important defects yourself. You may revise geometry, placement,
identity, omissions and materials. Preserve exported names and protected groups.
Use only the evidence here. Document before/after evidence, affected mesh names,
remaining ambiguity and any asset switches in repair-actions.json. Save the revised
Blender project. Read v9-materials.json for the fitted lighting estimates.
""" + v9_arm.DIRECTIONS[v9_arm.DIRECTIONS.index("If lights.use_solved"):]


def prepare_editor(source, asset, review):
    refine_room.prepare(source, asset, review, "targeted", supplement)
    job = Path("jobs/targeted")
    work = job / "work"
    assignment = read(job / "assignment.json")
    frames = review["frames"]
    if (assignment["attached"] != frames[::3] or review["model"] != digest(asset)
            or any((work / f).exists() for f in ("findings.json", "graph.json", "review.json"))
            or "findings" in (work / "task.txt").read_text().lower()):
        raise ValueError("Editor has unexpected guidance")
    for f in frames:
        prefix = "page" if f in frames[::3] else "optional"
        if digest(work / f"{prefix}{f:05}.jpg") != digest(f"jobs/review/work/page{f:05}.jpg"):
            raise ValueError("Different modeling pair")
    refine_room.verify_initial_packet(job)
    pin(Path("packet.json"), dict(review=digest("jobs/review/review.json"),
                                  inputs=digest(job / "input.json"),
                                  assignment=digest(job / "assignment.json")))


def check_replay(candidate):
    replay_audit.audit(candidate, "jobs/targeted-replay/work/candidate.glb")
    report = read("replay-audit.json")
    if (not report.get("same_groups") or "unverified" in report or
            (not report["exact"] and (report["vertex_max_m"] != 0 or not report["same_movement"]))):
        raise ValueError("Rebuilt scene failed structural replay")
    return report


def verify_measurement(result, sha):
    held = set(read("split.json")["review_frames"])
    if (result["sha256"] != sha or result["split"] != digest("split.json")
            or set(map(int, result["frames"])) != held or len(held) != 20
            or result["mesh_nodes"] != result["independently_moved"]
            or result["families"] != result["families_moved"]):
        raise ValueError("Incomplete endpoint or incorrect test cameras")


def validate_gate(gate, result, draft, candidate):
    if (gate["candidate"] != candidate or gate["draft"] != draft
            or gate["keep"] != result["accepted"] or gate["errors"] != result["errors"]
            or gate["before"] != result["score_before"] or gate["after"] != result.get("score_after")):
        raise ValueError("Inconsistent frozen decision")
    if gate["after"] is None:
        # A recorded depth or support rejection deliberately skips the second judge.
        errors = result.get("geometry", {}).get("errors")
        if gate["keep"] or not errors or errors != gate["errors"]:
            raise ValueError("Missing evaluation without a geometric rejection")
        return ROLES[:2]
    if gate["keep"] != (gate["after"] > gate["before"]):
        raise ValueError("Score and retention decision disagree")
    return ROLES[:2] if candidate == draft else ROLES


def score_candidate(name, selected):
    gate = read("targeted-decision.json")
    result = read("targeted.json")
    candidate = Path("jobs/targeted/work/candidate.glb")
    sha = digest(candidate)
    roles = validate_gate(gate, result, read("origin.json")["base"], sha)
    saved = Path("candidate-measurement.json")
    if saved.exists():
        measured = read(saved)
    elif sha == gate["draft"] or gate["keep"]:
        measured = selected
    else:
        # A score rollback still gets its own held-out readback, never a delivery record.
        job = Path("jobs/candidate-quality")
        transfer(candidate, job / "work/scene.glb")
        pin(job / "receipt.json", dict(artifacts={"scene.glb": sha}))
        check_motion(readback(job.name))
        measured = final_metrics.measure_scene(Path.cwd(), job.name, sha, STUDY / "inputs", name)
    verify_measurement(measured, sha)
    pin(saved, measured)
    return check_replay(candidate), roles


def reconcile(roles):
    """Compare every started session with the raw response log and the cumulative meter."""
    stages = {}
    for role in roles:
        job = Path("jobs", role)
        check_job(job / "work")
        data = read(job / "receipt.json")
        stages[role] = dict(credits=round(credits(data["tokens"]), 5), count=data["count"],
                            seconds=data["seconds"], tokens=data["tokens"], receipt=digest(job / "receipt.json"))
    seen = {}
    for path in ROOT.glob("*/*/jobs/*/meter.json"):
        data = read(path.parent / "receipt.json")
        if seen.keys() & data["receipts"].keys():
            raise ValueError("Duplicate response IDs")
        seen.update({key: credits(value) for key, value in data["receipts"].items()})
    logs = {}
    total = meter.sample(ROOT, logs, {})
    limit = meter.SECOND_LIMIT if ROOT.name == "expand-02" else meter.SELF_LIMIT
    if ROOT.name == meter.REPLICATION:
        limit = meter.REPLICATION_LIMIT
    if not seen or logs != seen or total != read(ROOT / "meter.json")["total"] or total > limit:
        raise ValueError("Meter, raw logs and receipts disagree")
    return stages, total


def run_room(name, source):
    start = Path("started.json")
    if not start.exists():
        atomic_json(start, time.time())
    asset = refine_room.freeze(source)
    raw = Path("raw")
    if not raw.is_symlink():
        raw.symlink_to((source / "raw").resolve(strict=True))
    if raw.resolve() != (source / "raw").resolve():
        raise ValueError("Wrong raw scan")
    for path in ("split.json", "jobs/room/work/groups.json"):
        transfer(source / path, Path(path))
    lighting(source, asset)
    try:
        review = critique.assess(source, asset, "review", "mixed")
        if review["verdict"]["issues"]:
            prepare_editor(source, asset, review)
            decision = refine_room.run_arm(source, asset, review, "targeted")
            if (Path("jobs/targeted-review").exists()
                    and read("jobs/targeted-review/review.json")["frames"] != review["frames"]):
                raise ValueError("Judge cameras changed")
        else:
            refine_room.record_no_repair(review)
            decision = read("no-repair.json")
    finally:
        refine_room.account(source, ROLES)
    pin(Path("selected.json"), dict(sha256=decision["sha256"], timestamp=decision["end"]
                                     if "end" in decision else read("jobs/review/receipt.json")["end"]))
    measured = Path("measurement.json")
    if not measured.exists():
        atomic_json(measured, final_metrics.evaluate(source, Path.cwd(), "targeted", STUDY / "inputs", name))
    selected = read(measured)
    verify_measurement(selected, decision["sha256"])
    replay = None
    roles = ROLES[:1]
    if "accepted" in decision:
        replay, roles = score_candidate(name, selected)
    stages, total = reconcile(roles)
    if refine_room.freeze(source) != asset or not (Path("jobs/review/review.json")).is_file():
        raise ValueError("Draft or judge evidence changed")
    files = list(Path(".").glob("*.json")) + list(Path("jobs").glob("*/*.json"))
    files.extend(Path("run/results").glob("*/*"))
    files.extend(Path("jobs").glob("targeted*/work/*.glb"))
    pin(Path("../complete.json"), dict(name=name, stages=stages, cumulative=total, replay=replay,
                                      selection=selected["selection"], files=file_index(Path("."), files)))
    print("complete", name, selected["selection"], total)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["inspect", *meter.SELF_ROOMS])
    args = parser.parse_args()
    if (ROOT.name != "self-six-01" or ROOT != Path.cwd()
            or not valid_index(ROOT, read("software.json"))
            or not valid_index(ROOT, read(Path(__file__).with_name("code.json")))):
        raise ValueError("Invalid study root or code")
    with ExitStack() as stack:
        v9_assets.exclusive(STUDY, stack)
        meter.check_idle(ROOT)
        if args.action == "inspect":
            for name in meter.SELF_ROOMS:
                print(name, source_for(name), "verified")
            return
        name = args.action
        for prior in meter.SELF_ROOMS[:meter.SELF_ROOMS.index(name)]:
            folder = ROOT / prior
            record = read(folder / "complete.json")
            nodes = read(folder / "nodes.json")
            if (digest(folder / "nodes.json") != read(folder / "nodes.sha256.json")
                    or nodes["complete"] != digest(folder / "complete.json") or not nodes["rows"]
                    or record["name"] != prior or not valid_index(folder / "repair", record["files"])):
                raise ValueError("Incomplete or changed preceding room")
        source = source_for(name)
        room = ROOT / name
        if (room / "complete.json").exists():
            raise FileExistsError("Room already completed")
        repair = room / "repair"
        repair.mkdir(exist_ok=True, parents=True)
        with chdir(repair):
            run_room(name, source)


if __name__ == "__main__":
    main()
