"""Seal a complete first round, including rejected drafts, before continuing the batch."""

import argparse
from contextlib import chdir, ExitStack
from pathlib import Path
import statistics

import ablation_meter as meter
from checkpoint import digest, file_index, valid_index
import final_metrics
from finish import check_job, check_motion, read, readback, transfer
from instance_boxes import endpoint
import repair_nodes
import unplanned_repair as autonomous
import v9_assets


GROUP_REJECTION = "Repair changed protected group membership"


def verify_group_rollback(source, gate, result, draft, candidate):
    """Reproduce the pre-judge rejection from the builder and both repair exports."""
    expected = dict(draft=draft, candidate=candidate, before=result["score_before"],
                    after=None, keep=False, errors=[GROUP_REJECTION])
    if (gate != expected or candidate == draft or result["accepted"] or result["sha256"] != draft
            or result["errors"] != expected["errors"] or "score_after" in result or "geometry" in result
            or Path("jobs/targeted-review").exists() or read("measurement.json")["sha256"] != draft):
        raise ValueError("Inconsistent protected-group rollback")
    original = read(source / "jobs/room/work/groups.json")
    rebuilt = read("jobs/targeted-replay/work/groups.json")
    if (original != read("jobs/room/work/groups.json") or rebuilt == original
            or rebuilt != read("jobs/targeted/work/groups.json")):
        raise ValueError("Cannot reproduce protected-group rejection")


def measure_rejected_proposal(name, sha):
    """Read back the rejected proposal for node diagnostics, never for selection."""
    candidate = Path("jobs/targeted/work/candidate.glb")
    autonomous.check_replay(candidate)
    job = Path("jobs/candidate-quality")
    if not (job / "receipt.json").exists():
        transfer(candidate, job / "work/scene.glb")
        autonomous.pin(job / "receipt.json", dict(artifacts={"scene.glb": sha}))
    if digest(job / "work/scene.glb") != sha:
        raise ValueError("Different rejected proposal")
    check_motion(readback(job.name))
    saved = Path("candidate-measurement.json")
    if saved.exists():
        report = read(saved)
    else:
        report = final_metrics.measure_scene(Path.cwd(), job.name, sha, autonomous.STUDY / "inputs", name)
    autonomous.verify_measurement(report, sha)
    if (report["scene"] != name or report["endpoint"] != job.name
            or report["evidence"] != digest(Path("run/results") / job.name / "evidence.json")
            or set(report["lpips"]["frames"]) != set(report["frames"])):
        raise ValueError("Different proposal evidence or test cameras")
    autonomous.pin(saved, report)


def summarize(folder, spec, name):
    report = read(folder / "measurement.json")
    split = read(folder / "split.json")
    held = set(split["review_frames"])
    values = report["lpips"]["frames"]
    if (report["split"] != spec["split"] or report["scene"] != name
            or digest(folder / "split.json") != spec["split"] or len(held) != 20
            or held & set(split["model_frames"]) or set(map(int, values)) != held
            or set(map(int, report["frames"])) != held
            or abs(report["lpips"]["mean"] - statistics.mean(values.values())) > 1e-6
            or report["mesh_nodes"] != report["independently_moved"]
            or report["families"] != report["families_moved"]):
        raise ValueError(f"Incomplete test evidence in {folder}")
    return dict(sha=report["sha256"], receipt=digest(folder / "measurement.json"),
                LPIPS=report["lpips"]["mean"], CD=report["surface"]["chamfer_mm"],
                D=100 * report["held"]["within_50mm"]["mean"],
                nodes=report["mesh_nodes"], groups=report["families"])


def verify_endpoint(source, folder, stats):
    repair = source != folder
    location, role, expected = endpoint(source, folder, "targeted") if repair else endpoint(source)
    results = location / "run/results" / role
    evidence = results / "evidence.json"
    if (stats["sha"] != expected or digest(location / "jobs" / role / "work/scene.glb") != expected
            or read(folder / "measurement.json")["evidence"] != digest(evidence)
            or not valid_index(results, read(evidence)["files"])):
        raise ValueError("Endpoint changed after scoring")


def verify_replay(folder, source, rebuilt):
    """Check the recorded export pair, including movement on non-identical rebuilds."""
    audit = read(folder / "replay-audit.json")
    if (audit["source"] != digest(source) or audit["rebuilt"] != digest(rebuilt)
            or audit["exact"] != (audit["source"] == audit["rebuilt"])
            or not audit.get("same_groups") or "unverified" in audit
            or (not audit["exact"] and not audit.get("same_movement"))):
        raise ValueError(f"Unverified source replay in {folder}")


def check_review(folder, source, job, expected):
    record = read(folder / "jobs" / job / "review.json")
    frames = record["frames"]
    if (record["model"] != expected or len(set(frames)) != 10 or len(frames) != 10
            or not set(frames) <= set(read(source / "split.json")["model_frames"])):
        raise ValueError("Judge saw different frames or model")
    return record


def inspect_edit(folder, source, guided):
    """Validate the blinded handoff and score any rolled-back, reproducible proposal."""
    measured = source / "measurement.json"
    if not measured.exists() and source.parent.parent.name == "trio-05b":
        measured = source.with_name(source.name + "-measurement.json")
    draft = read(measured)
    if draft["sha256"] != read(source / "delivery.json")["sha256"]:
        raise ValueError("Measurement does not describe the source draft")
    review = check_review(folder, source, "review", draft["sha256"])
    if not review["verdict"]["issues"]:
        if (folder / "jobs/targeted").exists() or not (folder / "no-repair.json").is_file():
            raise ValueError("Unrecorded skip")
        return None, None
    job = folder / "jobs/targeted"
    locked = read(job / "input.json")
    assignment = read(job / "assignment.json")
    if (("findings.json" in locked) != guided or locked["start.glb"] != draft["sha256"]
            or assignment["review"] != digest(folder / "jobs/review/review.json")
            or (not guided and assignment["attached"] != review["frames"][::3])):
        raise ValueError("Incorrect feedback condition")
    with chdir(folder):
        gate = read("targeted-decision.json")
        result = read("targeted.json")
        sha = digest("jobs/targeted/work/candidate.glb")
        if gate["before"] != review["verdict"]["score"]:
            raise ValueError("Changed initial score")
        verify_replay(folder, job / "work/candidate.glb", folder / "jobs/targeted-replay/work/candidate.glb")
        if gate["errors"] == [GROUP_REJECTION]:
            verify_group_rollback(source, gate, result, draft["sha256"], sha)
            measure_rejected_proposal(folder.parent.name, sha)
        else:
            roles = autonomous.validate_gate(gate, result, draft["sha256"], sha)
            if "targeted-review" in roles:
                after = check_review(folder, source, "targeted-review", sha)
                if after["frames"] != review["frames"] or after["verdict"]["score"] != gate["after"]:
                    raise ValueError("Changed final assessment")
            if not gate["keep"] and sha != draft["sha256"]:
                autonomous.score_candidate(folder.parent.name, read("measurement.json"))
    shared = {k: v for k, v in locked.items()
              if k not in ("task.txt", "findings.json") and not k.startswith(("page", "optional"))}
    pairs = sorted(v for k, v in locked.items() if k.startswith(("page", "optional")))
    if len(pairs) != 10:
        raise ValueError("Incomplete view pairs")
    return gate, (shared, pairs, assignment["editable"])


def verify_jobs(folder, roles):
    with chdir(folder):
        for role in roles:
            job = Path("jobs", role)
            if not (job / "meter.json").is_file():
                raise ValueError(f"Unmetered {role}")
            check_job(job / "work")
        return autonomous.reconcile(roles)


def check_vanilla(room, vanilla):
    first = room / "first"
    replay = read(vanilla / "replay.json")
    if (replay["source"] != digest(vanilla / "jobs/room/work/scene.glb")
            or replay["rebuilt"] != digest(vanilla / "jobs/rebuild/work/scene.glb")):
        raise ValueError("Unexpected Vanilla exports")
    if first.exists():
        if (replay["source"] == replay["rebuilt"] or (vanilla / "delivery.json").exists()
                or read(first / "recovery.json")["measurement"] != digest(first / "measurement.json")
                or read(first / "measurement.json")["sha256"] != replay["source"]
                or digest(first / "jobs/aligned/work/scene.glb") != replay["source"]):
            raise ValueError("Invalid first-export measurement")
        return first
    if replay["source"] != replay["rebuilt"]:
        raise ValueError("Missing first-export recovery")
    return vanilla


def audit(root, name, pin):
    registry = root / "runs/registration.json"
    if (root.name != "expand-02" or digest(registry) != pin or
            not valid_index(root, read(registry)["controls"])):
        raise ValueError("Wrong study registration")
    room = root / name
    spec = read(registry)["rooms"][name]
    planned = root / "runs" / (name + "-routed")
    review = planned.with_name(planned.name + "-targeted")
    vanilla = root / "runs" / (name + "-vanilla")
    unplanned = autonomous.source_for(name)
    selected = check_vanilla(room, vanilla)
    if (digest(unplanned / "jobs/survey/receipt.json") != digest(planned / "jobs/survey/receipt.json")
            or not valid_index(planned, read(planned / "run/delivery-files.json"))):
        raise ValueError("Survey or planned inputs changed")

    folders = dict(vanilla=selected, planned=planned, draft=unplanned, guided=room / "guided",
                   self=room / "repair", autonomous=room / "autonomous")
    scores = {k: summarize(d, spec, name) for k, d in folders.items()}
    stages = {}
    for key, folder, roles in [("vanilla", vanilla, ["room"]), ("planned", planned, ["survey", "planner", "room"]),
                               ("review", review, ["review"]), ("draft", unplanned, ["room"])]:
        stages[key], total = verify_jobs(folder, roles)
    for key in ("planned", "draft", "vanilla"):
        if key != "vanilla":
            d = folders[key]
            verify_replay(d, d / "jobs/room/work/scene.glb", d / "jobs/rebuild/work/scene.glb")
        if key != "vanilla" or selected == vanilla:
            verify_endpoint(folders[key], folders[key], scores[key])
        else:
            evidence = selected / "run/results/aligned/evidence.json"
            if (digest(evidence) != read(selected / "measurement.json")["evidence"]
                    or not valid_index(evidence.parent, read(evidence)["files"])):
                raise ValueError("First-export evidence changed")
    decisions = {}
    for key in ("guided", "self", "autonomous"):
        folder = folders[key]
        source = unplanned if key == "autonomous" else planned
        verify_endpoint(source, folder, scores[key])
        if key != "autonomous" and digest(folder / "jobs/review/review.json") != digest(review / "jobs/review/review.json"):
            raise ValueError("Different initial judge")
        gate, packet = inspect_edit(folder, source, key == "guided")
        decisions[key] = gate
        if key == "guided":
            common = packet
        elif key == "self" and packet != common:
            raise ValueError("Planned editors received different evidence")
        roles = ["review"] if key == "autonomous" else []
        if gate:
            roles.append("targeted")
            if gate["after"] is not None and gate["candidate"] != gate["draft"]:
                roles.append("targeted-review")
        stages[key], total = verify_jobs(folder, roles)
    repair_nodes.audit(name)
    files = [registry, room / "nodes.json", room / "nodes.sha256.json", room / "complete.json",
             room / "arm.json", room / "screen.json", room / "materials.json"]
    for d in {*folders.values(), review, vanilla}:
        files.extend(d.glob("*.json"))
        files.extend(d.glob("jobs/*/*.json"))
        files.extend(d.glob("jobs/*/work/*.glb"))
        files.extend(d.glob("jobs/*/work/groups.json"))
        files.extend(d.glob("run/results/*/*"))
        files.extend(d.glob("run/delivery-files.json"))
        for job in d.glob("jobs/*/receipt.json"):
            work = job.parent / "work"
            files.extend(work / p for p in read(job).get("artifacts", {}))
    files.extend(room.glob("*-dispatch.json"))
    files.extend(room.glob("binding.json"))
    files.extend(room.glob("no-atlas.json"))
    record = dict(room=name, registration=pin, split=spec["split"], endpoints=scores,
                  decisions=decisions, stages=stages, cumulative=total, vanilla_first=selected!=vanilla,
                  files=file_index(root, files))
    if not valid_index(root, record["files"]):
        raise ValueError("Incomplete sealed evidence")
    autonomous.pin(room / "accepted.json", record)
    print(name, "accepted", total, digest(room / "accepted.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("room", choices=meter.SECOND_ROOMS)
    parser.add_argument("pin")
    args = parser.parse_args()
    with ExitStack() as stack:
        v9_assets.exclusive(Path.cwd().parent, stack)
        meter.check_idle(Path.cwd())
        audit(Path.cwd(), args.room, args.pin)
