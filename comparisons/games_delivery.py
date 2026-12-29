"""Verify a stopped GAMES --stage full run before exposing held views to the CPU evaluator."""

import argparse
from contextlib import chdir
import json
from pathlib import Path

from checkpoint import atomic_json, digest
from cohort import camera_screen, registered_rooms
from finish import read, readback, transfer
from games_preflight import ORIGINAL_GRAPH

CHECKPOINT_CODE = "ab181f25555a6a6c9f8fdb5093a1ba8af03f6a2d53967ee750a3ec0d9ffc2fa8"
REPORT = "previews/appearance/report.json"


def initialization(workspace):
    parsing = workspace / "scene_parsing"
    parsed = read(parsing / "manifest.json")
    seed = workspace / "scene_initialization"
    state = read(seed / "manifest.json")
    if (parsed["scene_id"] != workspace.name or parsed["status"] != "complete"
            or parsed["settings"]["model"] != "gpt-6.3-astra"
            or parsed["settings"]["reasoning_effort"] != "high"
            or parsed["settings"]["provided_layout"] is not None
            or parsed["products"]["graph.json"] != digest(parsing / "graph.json")
            or state["scene_id"] != workspace.name or state["status"] not in ("complete", "partial")
            or state["source_sha256"] != digest(parsing / "manifest.json")):
        raise ValueError("Wrong parsing or initialization provenance")
    for name in ("observations/manifest.json", "evidence/instances/manifest.json"):
        if parsed["sources"][name] != digest(parsing / name):
            raise ValueError(f"Changed parsing input {name}")
    return state


def appearance(stage, state, contacts):
    if state["appearance"]["report"] != REPORT or digest(stage / REPORT) != state["products_sha256"][REPORT]:
        raise ValueError("Changed appearance report")
    report = read(stage / REPORT)
    check = report["readback"]
    if (report["status"] != "complete" or report["preview"] is not False
            or report["source_sha256"] != contacts["files"]["room.blend"]
            or report["verified_files"]["room.glb"] != state["products_sha256"]["room.glb"]
            or not check["meshes"] or not report["frames"]
            or check["reopened_pixels_verified"] != report["frames"]
            or check["editable_room_pixels_verified"] != report["frames"]):
        raise ValueError("Unverified appearance delivery")
    return dict(visual_acceptance=state["appearance"]["visual_acceptance"],
                report_verdict=report["visual_acceptance"], usage_incomplete=report["usage_incomplete"],
                readback=check)


def endpoint(workspace, exit_code):
    """Use the live adopted stage. Never substitute a preview or rescue a corrupt publication."""
    from scene_refinement.room import save_refinement_checkpoint as native

    if digest(native.__file__) != CHECKPOINT_CODE:
        raise ValueError("Unexpected GAMES checkpoint implementation")
    if workspace.is_symlink():
        raise ValueError("Expected original workspace")
    workspace = workspace.resolve(strict=True)
    state = initialization(workspace)
    result = dict(native_exit=exit_code, initialization=state["status"],
                  failed_asset_ids=state.get("failed_asset_ids", []), checkpoints={})
    source = workspace / "scene_initialization"
    checkpoints = native.RefinementCheckpoints(workspace)
    manifest = checkpoints.stage / "manifest.json"
    step = "seed"
    if manifest.is_file():
        source = checkpoints.stage
        state = read(manifest)
        steps = state["completed"]
        if not steps or steps != list(native.STEPS[:len(steps)]):
            raise ValueError("Nonconsecutive GAMES refinement stages")
        parent = None
        for step in steps:
            record = checkpoints.verify(checkpoints.root / step, step, preview=False)
            if record["parent"] != (parent and parent["id"]):
                raise ValueError(f"Wrong predecessor for {step}")
            if step == "appearance":
                result["appearance"] = appearance(source, state, parent)
            result["checkpoints"][step] = record["id"]
            parent = record
        if (record["receipt"] != digest(manifest) or state["scene_id"] != workspace.name
                or state["source_sha256"] != record["inputs"]["scene_initialization/manifest.json"]):
            raise ValueError("Live room and adopted checkpoint differ")
    elif (manifest.is_symlink() or checkpoints.root.exists()
          or any((checkpoints.stage / name).exists() for name in native.ROOM_FILES)):
        raise ValueError("Missing refinement manifest for existing room products")
    if exit_code == 0 and step != "appearance":
        raise ValueError("GAMES reported success without an adopted appearance")
    for name in native.ROOM_FILES:
        path = source / name
        if path.resolve() != path or digest(path) != state["products_sha256"][name]:
            raise ValueError(f"Changed room artifact {name}")
    published = exit_code == 0 and step == "appearance"
    result.update(candidate="published" if published else step, published=published,
                  native_status=state["status"], sha256=state["products_sha256"]["room.glb"],
                  source=str((source / "room.glb").relative_to(workspace)))
    return result


def production(workspace, receipt, exit_code):
    """Bind the selected stage to its actual dispatch, including any recovery."""
    job = workspace.parents[2]
    dispatch = read(job / "dispatch.json")
    result = read(job / "exit.json")
    if (dispatch["capture"] != workspace.name or dispatch["upstream"] != receipt
            or result["exit"] != exit_code or result["dispatch"] != digest(job / "dispatch.json")):
        raise ValueError("Wrong GAMES production record")
    report = dict(dispatch=result["dispatch"], exit_record=digest(job / "exit.json"))
    keys = ("repair_parsing", "resume_background", "repeat_relations", "project_door")
    for key in keys:
        if key in dispatch:
            report["recovery"] = dict(operation=key, checkpoint=dispatch[key])
    if "repair_parsing" in dispatch or "project_door" in dispatch:
        state = read(workspace / "scene_parsing/manifest.json")
        if (state["recovery"]["changed_graph"] != dispatch["graph"]
                or state["sources"]["code/scene_parsing/build_scene_graph.py"] != dispatch["graph"]
                or digest(job / "adapter/src/scene_parsing/build_scene_graph.py") != dispatch["graph"]):
            raise ValueError("Inconsistent GAMES recovery adapter")
        report["recovery"].update(graph=dispatch["graph"], patch=dispatch["patch"])
        if "project_door" in dispatch:
            parsing = workspace / "scene_parsing"
            projection = state["door_projection"]
            if (projection["parser"] != ORIGINAL_GRAPH or projection["code"] != dispatch["projection_code"]
                    or projection["source"] != digest(parsing / "relations/rejected-43.txt")
                    or any(state["products"][p] != digest(parsing / p)
                           for p in ("relations/layout.txt", "room.json"))):
                raise ValueError("Changed GAMES door projection")
            report["recovery"].update(projection=projection)
    return report


def assess(data, workspace, job, report, method="games"):
    """Record native publication first. Leave independent failure visible if Blender fails."""
    room = registered_rooms()["rooms"][report["inputs"]["room"]]
    raw = (data / "converted" / room["location"]).resolve()
    if digest(raw / "input-split.json") != room["manifest"]:
        raise ValueError("Wrong raw scan")
    split = read(raw / "input-split.json")
    camera_screen(raw, split)
    job.mkdir()
    atomic_json(job / "native.json", report)
    atomic_json(job / "split.json", dict(split, layout=False))
    if digest(job / "split.json") != room["split"]:
        raise ValueError("Wrong evaluation split")
    (job / "raw").symlink_to(raw, target_is_directory=True)
    glb = job / "jobs/author/work/scene.glb"
    transfer(workspace / report["source"], glb)
    if digest(glb) != report["sha256"]:
        raise ValueError("GLB changed during transfer")
    atomic_json(glb.parent.parent / "receipt.json", dict(artifacts={"scene.glb": report["sha256"]}))
    groups = job / "jobs/room/work/groups.json"
    groups.parent.mkdir(parents=True)
    atomic_json(groups, [])
    with chdir(job):
        info = readback("author")
        held = read("run/results/author/metrics.json")["held"]
        atomic_json("readback.json", dict(native=digest("native.json"), sha256=info["sha"],
                    evidence=digest("run/results/author/evidence.json"), held=held,
                    meshes=len(info["objects"]), groups_assessed=False))
        # The frozen external endpoint selector requires a scored readback, even
        # for an unpublished checkpoint. Meter coverage needs a separate audit.
        atomic_json("outcome.json", dict(
            method=method,
            scored=True,
            sha256=info["sha"],
            published=report["published"],
            candidate=report["candidate"],
            meter_complete=False,
            readback=digest("readback.json"),
        ))


if __name__ == "__main__":
    import games_readback

    parser = argparse.ArgumentParser()
    parser.add_argument("scene", type=Path)
    parser.add_argument("camera_receipt_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("inference_sha256")
    parser.add_argument("workspace", type=Path)
    parser.add_argument("native_exit", type=int)
    parser.add_argument("data", type=Path)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    if args.workspace.name != args.scene.name:
        parser.error("Wrong capture")
    observations = args.workspace / "scene_parsing/observations"
    inputs = games_readback.verify(args.scene, args.camera_receipt_sha256, args.output,
                                  args.inference_sha256, observations=observations)
    candidate = endpoint(args.workspace, args.native_exit)
    candidate["production"] = production(args.workspace, args.inference_sha256, args.native_exit)
    assess(args.data, args.workspace, args.job, dict(inputs=inputs, **candidate))
    print(json.dumps(dict(readback=read(args.job / "readback.json"),
                          outcome_sha256=digest(args.job / "outcome.json")), allow_nan=False))
