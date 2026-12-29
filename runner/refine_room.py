"""Pair two repair strategies against a common assessment without mutating the original run."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time

from budget import equivalent
from checkpoint import atomic_json, build_sources, digest, file_index, isolate_partial, valid_index
from critique import assess
from finish import check_motion, read, glb_parts, offline, transfer, readback
from repair_check import compare
from run import CODE, invoke


def freeze(source):
    """Pin the immutable handoff, including code needed for an independent rebuild."""
    owner = source / "jobs/room"
    incoming = read(owner / "input.json")
    outputs = read(owner / "receipt.json")["artifacts"]
    if not valid_index(owner / "work", {**incoming, **outputs}):
        raise ValueError("Checkpoint sources or editor inputs changed")
    split = read(source / "split.json")
    if set(map(int, read(owner / "work/cameras.json"))) != set(split["model_frames"]):
        raise ValueError("Invalid camera handoff")
    aligned = source / "jobs/aligned/work"
    asset = aligned / "scene.glb"
    sha = digest(asset)
    if (
        sha != read(source / "delivery.json")["sha256"]
        or sha != read(aligned / "refine.json")["checks"]["output_sha256"]
    ):
        raise ValueError("Unverified source asset")
    inputs = dict(
        base=sha,
        editor=digest(owner / "receipt.json"),
        split=digest(source / "split.json"),
        motions=digest(aligned / "refine.json"),
    )
    files = [
        p
        for folder in (CODE, CODE.parent / "prompts")
        for p in folder.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    ]
    inputs["software"] = file_index(CODE.parent, files)
    pin = Path("origin.json")
    if pin.exists():
        if read(pin) != inputs:
            raise ValueError("Configuration changed. Use pinned software and inputs.")
    else:
        atomic_json(pin, inputs)
    return asset


def choose_pages(review, mode):
    if mode == "autonomous":
        frames = review["frames"]
        if len(frames) != 10 or len(set(frames)) != 10:
            raise ValueError("Expected ten distinct modeling pairs")
        return frames[::3]
    if mode == "full":
        return review["frames"]
    if mode != "targeted":
        raise ValueError(mode)
    selected = []
    for item in review["verdict"]["issues"]:
        for frame in item["frames"]:
            if frame not in selected:
                selected.append(frame)
                break
    return selected[:4] or review["frames"][:1]


def prepare(source, asset, review, mode, supplement=None):
    """Access to camera measurements, attachments, prior code and Blender is identical."""
    old = source / "jobs/room"
    job = Path("jobs", mode)
    if (job / "input.json").is_file():
        if read(job / "assignment.json")["review"] != digest("jobs/review/review.json"):
            raise ValueError("Assessment changed")
        return
    if (job / "start").exists():
        raise ValueError("Missing handoff for an existing attempt")
    isolate_partial(job)
    work = job / "work"
    work.mkdir(parents=True)
    for name in read(old / "input.json"):
        if name != "task.txt" and not name.startswith("page"):
            transfer(old / "work" / name, work / name)
    transfer(asset, work / "start.glb")
    motions = read(source / "jobs/aligned/work/refine.json")["motions_blender"]
    atomic_json(work / "motions.json", motions)
    workflow = read(source / "run/workflow.json")
    autonomous = workflow == "unplanned" and mode == "targeted"
    if not autonomous:
        atomic_json(work / "findings.json", review["verdict"])
    transfer(CODE / "fit/scene_io.py", work / "scene_io.py")
    transfer(CODE / "repair_check.py", work / "reapply.py")
    # A routed draft can include its own editable preview.py (41069021).
    preview = "repair_preview.py" if autonomous or (old / "work/preview.py").is_file() else "preview.py"
    transfer(CODE / "room_render.py", work / preview)
    (work / "rebuild.sh").write_text("set -eu\npython3 build.py\npython3 reapply.py\n")
    pages = choose_pages(review, "autonomous" if autonomous else mode)
    for f in review["frames"]:
        src = Path("jobs/review/work") / f"page{f:05}.jpg"
        transfer(src, work / src.name if f in pages else work / f"optional{f:05}.jpg")
    prompt = (CODE.parent / "prompts/repair.txt").read_text()
    prompt = prompt.replace("preview.py", preview)
    if autonomous:
        prompt = prompt.replace("Read findings.json.", "Identify defects independently from the available evidence.")
        if "findings" in prompt.lower() or "independently from the available evidence" not in prompt:
            raise ValueError("Unexpected autonomous repair prompt")
    if workflow == "routed":
        prompt += """
Diagnose each high-impact issue as placement, shape, material, identity or omission.
Use graph.json and the original photos. You may switch routed mesh candidates,
rewrite the geometry from scratch, replace materials and add missing objects.
Keep the existing exported identities and protected groups. Compare alternatives
in the same cameras. No external services. Write repair-actions.json listing each
issue, before and after evidence, changed mesh names and any unresolved ambiguity.
Write a fresh routing-final.json for every special inventory ID, even if unchanged.
Key by ID and record route, asset (filename or null), sha256 (asset hash or null),
meshes (array of exact exported node names) and reason. Update switched assets.
Name-only changes do not fix geometry. Also save the revised Blender project.
"""
    if not (work / "objects.txt").is_file():
        # The private-survey control deliberately withholds the inventory and its query tool.
        start = prompt.index("objects.txt gives")
        end = prompt.index("Full evidence remains available.", start)
        prompt = prompt[:start] + "Measure objects from the registered raw inputs. " + prompt[end:]
    if supplement is not None:
        prompt += supplement(work)
    (work / "task.txt").write_text(prompt)
    locked = file_index(work, work.iterdir())
    inputs = read(old / "input.json")
    outputs = read(old / "receipt.json")["artifacts"]
    editable = {}
    for src in build_sources(old / "work"):
        name = str(src.relative_to(old / "work"))
        if name in inputs:
            continue
        if (work / name).exists() or outputs.get(name) != digest(src):
            raise ValueError(f"Conflicting or unverified repair dependency {name}")
        transfer(src, work / name)
        if autonomous and name.startswith("routed-") and name.endswith(".glb"):
            locked[name] = outputs[name]
        else:
            editable[name] = outputs[name]
    atomic_json(
        job / "assignment.json",
        dict(
            attached=pages,
            review=digest("jobs/review/review.json"),
            editable=editable,
        ),
    )
    atomic_json(job / "input.json", locked)


def verify_initial_packet(job):
    """Before a first invocation even the editable source must match the common baseline."""
    if (job / "start").exists():
        return
    work = job / "work"
    assignment = read(job / "assignment.json")
    expected = {**read(job / "input.json"), **assignment["editable"]}
    pages = {f"page{i:05}.jpg" for i in assignment["attached"]}
    if {p.name for p in work.glob("page*.jpg")} != pages:
        raise ValueError("Unexpected review attachments")
    paths = list(work.rglob("*"))
    if any(p.is_symlink() for p in paths) or file_index(work, paths) != expected:
        raise ValueError("Initial repair workspace was modified")


def verify(source, asset, mode):
    """Rebuild the edited source offline and gate geometry before the visual review."""
    job = Path("jobs", mode)
    work = job / "work"
    candidate = work / "candidate.glb"
    receipt = read(job / "receipt.json")
    if "candidate.glb" not in receipt["artifacts"] or not valid_index(work, receipt["artifacts"]):
        raise ValueError("Missing or changed edited asset")
    glb_parts(candidate)
    name = mode + "-replay"
    rebuild = Path("jobs", name, "work")
    if not (job / "rebuild.json").is_file():
        isolate_partial(rebuild.parent)
        rebuild.mkdir(parents=True)
        locked = read(job / "input.json")
        for src in build_sources(work):
            transfer(src, rebuild / src.relative_to(work))
        offline(name, "build.py")
        if not valid_index(
            rebuild, {name: locked[name] for name in ("reapply.py", "scene_io.py", "motions.json")}
        ):
            raise ValueError("Independent rebuild changed calibration inputs")
        if not (rebuild / "groups.json").is_file():
            raise ValueError("Repair did not recreate the declared groups")
        offline(name, "reapply.py")
        atomic_json(
            job / "rebuild.json",
            dict(rebuilt=digest(rebuild / "candidate.glb"), source=digest(candidate)),
        )
    workflow = read(source / "run/workflow.json")
    # Both planning ablations audit non-identical exports after selection.
    if workflow not in ("routed", "unplanned") and digest(rebuild / "candidate.glb") != digest(candidate):
        raise ValueError("Edited GLB does not replay exactly")
    if read(rebuild / "groups.json") != read(source / "jobs/room/work/groups.json"):
        raise ValueError("Repair changed protected group membership")
    return compare(
        asset, candidate, source / "jobs/room/work", read(source / "split.json")["model_frames"]
    )


def usage(roles):
    rows = {}
    seen = set()
    for name in roles:
        path = Path("jobs", name, "receipt.json")
        if not path.is_file() and (path.parent / "end").is_file():
            raise ValueError(f"Missing receipt for completed role {name}")
        if not path.is_file():
            continue
        data = read(path)
        if seen.intersection(data["receipts"]):
            raise ValueError("Repeated response ID")
        seen.update(data["receipts"])
        t = data["tokens"]
        rows[name] = dict(
            verified=data["verified"],
            responses=data["count"],
            fresh_input=t["input_tokens"] - t["cached_input_tokens"],
            cached_input=t["cached_input_tokens"],
            output=t["output_tokens"],
            seconds=data["seconds"],
            equivalent_usd=equivalent(t),
        )
    return rows


def evidence_files(mode=None):
    paths = [Path("origin.json"), Path("split.json")]
    roles = ["review"]
    if mode:
        roles.extend([mode, mode + "-review"])
        paths.extend(Path("run/results", mode + "-quality").glob("*"))
        paths.extend(Path("jobs", mode + "-replay", "work").glob("candidate.glb"))
        paths.append(Path(mode + ".json"))
    for role in roles:
        job = Path("jobs", role)
        if not job.exists():
            continue
        paths.extend(job.glob("*.json"))
        paths.extend([job / "start", job / "end", job / "work/last.txt"])
        paths.extend(job / "work" / name for name in read(job / "receipt.json")["artifacts"])
        paths.extend(job / "work" / name for name in read(job / "input.json"))
    return file_index(Path("."), paths)


def run_arm(source, asset, review, mode, supplement=None):
    job = Path("jobs", mode)
    summary = Path(mode + ".json")
    evidence = Path(mode + "-evidence.json")
    if summary.exists():
        if not evidence.is_file() or not valid_index(Path("."), read(evidence)):
            raise ValueError("Incomplete repair evidence. Restore the original files before reuse")
        record = read(summary)
        if record["accepted"] and digest(job / "work/candidate.glb") != record["sha256"]:
            raise ValueError("Accepted candidate changed")
        return record
    clock = Path(mode + ".start")
    if not clock.exists():
        clock.write_text(str(time.time()))
    started = float(clock.read_text())
    prepare(source, asset, review, mode, supplement)
    verify_initial_packet(job)
    invoke(mode, seconds=600)
    errors = []
    result = {}
    try:
        metrics = verify(source, asset, mode)
        errors.extend(metrics["errors"])
        result["geometry"] = metrics
    except (ValueError, FileNotFoundError, subprocess.SubprocessError) as exc:
        errors.append(str(exc))
    candidate = job / "work/candidate.glb"
    if not errors and digest(candidate) == digest(asset):
        errors.append("Identical GLB. Reuse the original assessment")
        result["score_after"] = review["verdict"]["score"]
    if not errors:
        after = assess(source, candidate, mode + "-review", "mixed")
        result["score_after"] = after["verdict"]["score"]
        if result["score_after"] <= review["verdict"]["score"]:
            errors.append("No increase in the independent modeling-view review score")
    if read(source / "run/workflow.json") in ("unplanned", "routed"):
        decision = dict(draft=digest(asset), candidate=digest(candidate) if candidate.is_file() else None,
                        before=review["verdict"]["score"], after=result.get("score_after"),
                        keep=not errors, errors=errors)
        pin = Path(mode + "-decision.json")
        if pin.exists() and read(pin) != decision:
            raise ValueError("Frozen pre-evaluation decision changed")
        atomic_json(pin, decision)
    # Withheld evidence only enters after the accept or rollback decision.
    if not errors:
        quality = Path("jobs", mode + "-quality")
        transfer(candidate, quality / "work/scene.glb")
        atomic_json(quality / "receipt.json", dict(artifacts={"scene.glb": digest(candidate)}))
        try:
            check = readback(mode + "-quality")
            check_motion(check)
            result["reopened"] = check["sha"]
            result["held"] = read(Path("run/results", mode + "-quality", "metrics.json"))["held"]
        except (ValueError, FileNotFoundError, subprocess.SubprocessError) as exc:
            errors.append(str(exc))
    result.update(
        accepted=not errors,
        errors=errors,
        sha256=digest(asset if errors else candidate),
        score_before=review["verdict"]["score"],
        roles=usage([mode, mode + "-review"]),
        start=started,
        end=time.time(),
    )
    atomic_json(summary, result)
    atomic_json(evidence, evidence_files(mode))
    return result


def account(source, roles):
    baseline = read(source / "delivery.json")["costs"]
    rows = usage(roles)
    measurement = dict(roles=rows, api_paid_usd=0, aws_billed_usd=None)

    def subtotal(names, seconds):
        model = sum(rows[r]["equivalent_usd"] for r in names if r in rows)
        gpu = seconds * 2.24208 / 3600
        return dict(
            elapsed_s=seconds,
            subscription_equivalent_usd=model,
            instance_estimate_usd=gpu,
            total_equivalent_usd=model + gpu,
        )

    review = Path("jobs/review")
    if (review / "end").exists():
        seconds = float((review / "end").read_text().split()[0]) - float(
            (review / "preparation").read_text()
        )
        measurement["common_review"] = subtotal(["review"], seconds)
        for mode in ("full", "targeted"):
            if not Path(mode + ".json").exists():
                continue
            arm = read(mode + ".json")
            delta = subtotal([mode, mode + "-review"], arm["end"] - arm["start"])
            measurement[mode] = dict(
                increment=delta,
                cumulative_s=baseline["elapsed_s"] + seconds + delta["elapsed_s"],
                cumulative_equivalent_usd=baseline["model_and_instance_estimate_usd"]
                + measurement["common_review"]["total_equivalent_usd"]
                + delta["total_equivalent_usd"],
            )
    atomic_json(Path("accounting.json"), measurement)


def record_no_repair(review):
    """Distinguish a finished review with no actionable issues from an interrupted edit."""
    if review["verdict"]["issues"] or any(
        Path("jobs", mode).exists() for mode in ("full", "targeted")
    ):
        raise ValueError("Cannot skip an actionable or started repair")
    receipt = dict(
        sha256=review["model"],
        passed=review["passed"],
        evidence=evidence_files(),
    )
    dest = Path("no-repair.json")
    if dest.exists() and read(dest) != receipt:
        raise ValueError("No-repair receipt changed")
    atomic_json(dest, receipt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--through", choices=["review", "full", "targeted", "both"], default="review"
    )
    parser.add_argument("--first", choices=["full", "targeted"], default="full")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(args.output)
    with Path(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asset = freeze(source)
        if not Path("raw").exists():
            Path("raw").symlink_to((source / "raw").resolve(strict=True))
        if Path("raw").resolve() != (source / "raw").resolve():
            raise ValueError("Wrong raw input")
        transfer(source / "split.json", Path("split.json"))
        transfer(source / "jobs/room/work/groups.json", Path("jobs/room/work/groups.json"))
        try:
            review = assess(source, asset, "review", "mixed")
        finally:
            account(source, ["review", "full", "full-review", "targeted", "targeted-review"])
        print("review", review["verdict"]["score"], len(review["verdict"]["issues"]), flush=True)
        if not review["verdict"]["issues"]:
            record_no_repair(review)
            return
        if args.through == "review":
            return
        modes = (
            [args.first, "targeted" if args.first == "full" else "full"]
            if args.through == "both"
            else [args.through]
        )
        for mode in modes:
            try:
                result = run_arm(source, asset, review, mode)
            finally:
                account(source, ["review", "full", "full-review", "targeted", "targeted-review"])
            print(mode, result["accepted"], result["errors"], flush=True)


if __name__ == "__main__":
    main()
