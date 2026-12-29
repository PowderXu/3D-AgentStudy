"""Validate a measured Pi3X package, then run the GAMES full-room entry point once."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

from checkpoint import atomic_json, digest, file_index
import games_preflight as native
import games_score
import pi3x_run
import room_worker

HERE = Path(__file__).resolve().parent


def inputs(study, capture, receipt):
    if capture not in pi3x_run.INFERENCE_CAPTURES:
        raise ValueError("Unregistered capture")
    base = study / "comparisons"
    scene = base / "projected-rgb-1e0f9dd7/games" / capture
    upstream = base / "pi3x-bb1deea4/inference" / capture
    cloud = upstream / "output/cloud"
    cameras = pi3x_run.camera_receipt(scene)
    pi3x_run.verify_inference(scene, cameras, cloud, receipt)
    return [scene, cameras, cloud, receipt]


def reader(study, script, arguments):
    """Load the upstream reader from its own environment, outside the agent workspace."""
    python = study / "comparisons/games-build-384c299b/adapted/.envs/games/bin/python"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=f"{HERE}:{study}/method/runner:{study}/method/benchmark")
    subprocess.run([python, "-B", HERE / script, *map(str, arguments)], env=env,
                   stdin=subprocess.DEVNULL, check=True)


def failed_checkpoint(previous, receipt, pin, *, background=False):
    """Pin the failed job and only the modeling files the native restart consumes."""
    scene = previous / "work/results" / previous.name
    paths = [scene / "manifest.json", scene / "scene_parsing"]
    if background:
        work = scene / ".background-work"
        if (work.is_symlink() or (work / "completed_edit.json").exists()
                or (scene / "scene_refinement").exists()):
            raise ValueError("Background restart would skip a later GAMES checkpoint")
        paths.extend([scene / "scene_initialization", work / "job.json"])
    if scene.resolve() != scene or any(p.is_symlink() for p in paths):
        raise ValueError("Unexpected link in GAMES checkpoint")
    for root in paths.copy():
        if root.is_dir():
            paths.extend(root.rglob("*"))
    if any(p.is_symlink() for p in paths):
        raise ValueError("Unexpected link in GAMES modeling files")
    files = file_index(scene, paths)
    receipts = ["dispatch.json", "elapsed.json", "exit.json"]
    # SpatialLM can fail before the very first subscription call.
    if (previous / "account/starts").exists() or (previous / "usage.json").exists():
        receipts.append("usage.json")
    index = {name: digest(previous / name) for name in receipts}
    index.update({str((scene / k).relative_to(previous)): v for k, v in files.items()})
    if hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest() != pin:
        raise ValueError("GAMES checkpoint changed")
    dispatch = json.loads((previous / "dispatch.json").read_text())
    result = json.loads((previous / "exit.json").read_text())
    state = json.loads((scene / "scene_parsing/manifest.json").read_text())
    if (dispatch["upstream"] != receipt or dispatch["capture"] != previous.name
            or result["dispatch"] != index["dispatch.json"] or result["exit"] == 0
            or state["scene_id"] != previous.name):
        raise ValueError("No matching failed GAMES dispatch")
    return scene, files, state


def relation_checkpoint(previous, receipt, pin):
    scene, files, state = failed_checkpoint(previous, receipt, pin)
    if (state["status"] != "failed" or state.get("repeat_relation_review") is not True
            or (scene / "scene_initialization").exists()):
        raise ValueError("No matching failed relation review")
    return scene, files, remaining_time(previous)


def remaining_time(previous):
    seconds = json.loads((previous / "elapsed.json").read_text())["seconds"]
    remaining = 7500 - math.ceil(seconds)
    if not 0 < remaining < 7500:
        raise ValueError("No remaining GAMES time")
    return remaining


def door_checkpoint(previous, receipt, pin):
    scene, files, state = failed_checkpoint(previous, receipt, pin)
    dispatch = json.loads((previous / "dispatch.json").read_text())
    if (previous.name != "capture-01" or dispatch.get("graph") != native.RECOVERY_GRAPH
            or dispatch.get("remaining") != 7500 or "repair_parsing" not in dispatch
            or state["status"] != "failed"
            or state.get("error") != "ValueError: Opening exceeds its host wall: door_0"
            or state["sources"]["code/scene_parsing/build_scene_graph.py"] != native.RECOVERY_GRAPH
            or (scene / "scene_initialization").exists() or (scene / "scene_parsing/room.json").exists()
            or any(f"scene_parsing/relations/rejected-{seed}.txt" not in files for seed in range(43, 47))):
        raise ValueError("Expected the ARKit door failure after all four layout retries")
    return scene, files, remaining_time(previous)


def background_checkpoint(previous, receipt, pin):
    scene, files, parsed = failed_checkpoint(previous, receipt, pin, background=True)
    if "manifest.json" not in files:
        raise ValueError("Missing GAMES project manifest")
    project = json.loads((scene / "manifest.json").read_text())
    step = project["stages"]["scene_initialization"]
    if (project["scene_id"] != previous.name or step["status"] != "complete"
            or step["manifest"] != "scene_initialization/manifest.json"):
        raise ValueError("Unexpected GAMES project manifest")
    seed = json.loads((scene / "scene_initialization/manifest.json").read_text())
    work = json.loads((scene / ".background-work/job.json").read_text())
    products = seed["products_sha256"]
    if (not {"room.glb", "room.blend", "room/Room.py"}.issubset(products)
            or any(files.get("scene_initialization/" + k) != v for k, v in products.items())):
        raise ValueError("Missing or changed initialization products")
    if (parsed["status"] != "complete" or seed["scene_id"] != previous.name
            or seed["status"] != "complete"
            or seed["source_sha256"] != files["scene_parsing/manifest.json"]
            or work["source_sha256"] != files["scene_initialization/manifest.json"]):
        raise ValueError("Background work does not match the initialized room")
    return scene, files, 7500


def copy_checkpoint(scene, files, destination):
    # Exclude unfinished agent scratch, transient links and all evaluations.
    destination.mkdir(parents=True)
    for name in files:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(scene / name, target, follow_symlinks=False)
    if file_index(destination, destination.rglob("*")) != files:
        raise ValueError("Incomplete GAMES working copy")


def parsing_checkpoint(previous, receipt, pin):
    scene, files, state = failed_checkpoint(previous, receipt, pin)
    reason = state.get("error", "")
    layout = reason.startswith("ValueError: Some wall lines lie outside closed floor regions")
    support = (state.get("repeat_relation_review") is True
               and reason.startswith("ValueError: Confirmed scene graph parent is unresolved:"))
    if (state["status"] != "failed" or not (layout or support)
            or state["sources"]["code/scene_parsing/build_scene_graph.py"] != native.ORIGINAL_GRAPH
            or (scene / "scene_initialization").exists() or "graph.json" in state["products"]):
        raise ValueError("Not a verified layout or parent-chain failure")
    return scene, files, 7500


def prepare_parser(study, job, capture, *, project_door=False):
    """Declare the code change in the copy, retaining all original data and product hashes."""
    source = study / "comparisons/games-build-384c299b/adapted" / native.GRAPH_PATH
    adapter = job / "adapter"
    graph = adapter / native.GRAPH_PATH
    graph.parent.mkdir(parents=True)
    shutil.copyfile(native.checked(source, native.ORIGINAL_GRAPH), graph)
    subprocess.run(["git", "apply", HERE / "games_recovery.diff"], cwd=adapter, check=True)
    native.checked(graph, native.RECOVERY_GRAPH)
    path = job / "results" / capture / "scene_parsing/manifest.json"
    if project_door:
        # The pinned door failure already carries the original adapter receipt.
        reader(study, "games_door.py", [path.parent])
        return
    state = json.loads(path.read_text())
    state["recovery"] = dict(original_manifest=digest(path), original_graph=native.ORIGINAL_GRAPH,
                             changed_graph=native.RECOVERY_GRAPH, failure=state["error"])
    state["sources"]["code/scene_parsing/build_scene_graph.py"] = native.RECOVERY_GRAPH
    atomic_json(path, state)


def run(study, capture, receipt, execute, repeat_relations=None, *, resume_background=None,
        repair_parsing=None, project_door=None):
    previous = study / "comparisons/trio-games" / capture
    job = study / "comparisons/trio-games-relations" / capture if repeat_relations else previous
    arguments = inputs(study, capture, receipt)
    reader(study, "games_readback.py", arguments)
    remaining = None
    if repeat_relations:
        scene, files, remaining = relation_checkpoint(previous, receipt, repeat_relations)
    elif resume_background:
        job = study / "comparisons/trio-games-background" / capture
        scene, files, remaining = background_checkpoint(previous, receipt, resume_background)
    elif project_door:
        previous = study / "comparisons/trio-games-repair" / capture
        job = study / "comparisons/trio-games-door" / capture
        scene, files, remaining = door_checkpoint(previous, receipt, project_door)
    elif repair_parsing:
        if capture == "capture-05":
            previous = study / "comparisons/trio-games-relations" / capture
        job = study / "comparisons/trio-games-repair" / capture
        scene, files, remaining = parsing_checkpoint(previous, receipt, repair_parsing)
    if remaining:
        print(capture, "verified files", len(files), "remaining seconds", remaining, flush=True)
    if not execute:
        return
    if job.exists():
        raise FileExistsError("Preserve the original GAMES dispatch")
    if not (study / "comparisons/games-build-384c299b/adapted/.envs/games/.games-native-ready").is_file():
        raise RuntimeError("Complete the upstream GPU check first")
    identity = dict(capture=capture, cameras=arguments[1], upstream=receipt,
                    launcher=digest(__file__), sandbox=digest(native.__file__), model="gpt-6.3-astra")
    if repeat_relations:
        identity.update(repeat_relations=repeat_relations, remaining=remaining)
    elif resume_background:
        identity.update(resume_background=resume_background, remaining=remaining)
    elif repair_parsing or project_door:
        identity.update(remaining=remaining,
                        graph=native.RECOVERY_GRAPH, patch=digest(HERE / "games_recovery.diff"))
        if project_door:
            identity.update(project_door=project_door, projection_code=digest(HERE / "games_door.py"))
        else:
            identity.update(repair_parsing=repair_parsing)
    with room_worker.measured(study, job, identity) as locks:
        if remaining:
            copy_checkpoint(scene, files, job / "results" / capture)
        if repair_parsing or project_door:
            prepare_parser(study, job, capture, project_door=bool(project_door))
        code = native.launch(study, job, login=False, locks=locks, capture=capture, remaining=remaining)
    room_worker.finish(job, code)
    workspace = job / "work/results" / capture
    if not (workspace / "scene_initialization/manifest.json").is_file():
        raise RuntimeError("No initialized room checkpoint. Inspect stage and subscription logs.")
    assessment = job / "assessment"
    with room_worker.assessment_slot(study):
        reader(study, "games_delivery.py", [*arguments, workspace, code, study / "inputs", assessment])
        games_score.score(assessment, digest(assessment / "outcome.json"), study / "inputs")
    print(capture, "measured", digest(assessment / "measurement.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", choices=pi3x_run.INFERENCE_CAPTURES)
    parser.add_argument("receipt", help="SHA-256 recorded in the Pi3X production log")
    parser.add_argument("--run", action="store_true")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--repeat-relations", help="Verified failed job and parsing tree SHA-256")
    resume.add_argument("--resume-background", help="Verified initialization and interrupted background job SHA-256")
    resume.add_argument("--repair-parsing", help="Verified failure requiring the supplementary parser adapter")
    resume.add_argument("--project-door", help="Verified ARKit parsing failure after all four layout retries")
    args = parser.parse_args()
    os.umask(0o077)
    run(native.STUDY, args.capture, args.receipt, args.run, args.repeat_relations,
        resume_background=args.resume_background, repair_parsing=args.repair_parsing, project_door=args.project_door)
