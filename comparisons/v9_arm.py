"""Continue an immutable draft from its first common, modeling-only review."""

import argparse
from contextlib import chdir, ExitStack
from pathlib import Path
import os
import subprocess
import time

import numpy as np

import batch
from checkpoint import atomic_json, digest, file_index, valid_index
from critique import select, verdict
from finish import check_job, read, transfer
from fit.scene_io import Scene
from asset_fit import ObjectFit, combined, trace_mesh
from depth_fit import Scan
import refine_room
import replay_audit
from three_rooms import ROOMS
import v9_assets


DIRECTIONS = """
V9 evidence. Read v9-fit.json, v9-materials.json and graph.json first. The fits
compare the aligned start and every available mesh using only measured views.
Candidates ending -aN are from isolated synthesized Atlas views. Never treat their
hidden surfaces, color or multiplicity as observations. Inspect actual geometry.
The 4x4 matrix multiplies column vectors in Blender meters, after standard GLB import.
It targets the aligned pose. Undo each applicable motions.json transform in build.py
before calibration. Check intersections, support, scale and visibility on real photos.
Choose per object. Never require a generated mesh when an editable replacement is
better supported. Record the alternatives and why each was used or rejected. For any
adopted mesh, include source_to_world (4x4 in final Blender coordinates), intact
asset nodes in meshes, and its exact input filename and hash in routing-final.json.
Keep contact parts independently editable. Avoid retopology of imported meshes.
Use dual field estimates as material evidence only on supported panes. Distinguish
trained color from physical transmission. If lights.use_solved is true, recreate the
photometrically fitted studio rig in the editable Blender file, with a separate
collection. It has a (0.44,0.46,0.51) world and three downward disk lights, size 1.9 m,
62 W scaled by powers, at the first, floor((N-1)/2) and last cameras in cameras.json
order. Apply the Dome multiplier to the world. Save the editable project in the
calibrated pose. The fixed evaluation rig remains independent. Document the actual
use or rejection of glass and lighting evidence in repair-actions.json.
"""


def common_review(source, asset):
    """Retain the attested common review without copying account state or the other edit."""
    prior = source.with_name(source.name + "-targeted") / "jobs/review"
    check_job(prior / "work")
    review = read(prior / "review.json")
    frames = select(source / "jobs/room/work", "mixed")
    identity = dict(model=digest(asset), frames=frames, role="review", policy="mixed",
                    prompt=digest(refine_room.CODE.parent / "prompts/review.txt"))
    if (not set(frames) <= set(read(source / "split.json")["model_frames"])
            or read(prior / "identity.json") != identity
            or any(review[k] != v for k, v in identity.items())
            or review["verdict"] != verdict((prior / "work/last.txt").read_text(), frames)
            or read(prior / "receipt.json")["tools"]):
        raise ValueError("Unverified common assessment")
    files = ["receipt.json", "review.json", "input.json", "identity.json", "start", "end",
             "preparation", "work/last.txt"]
    files.extend("work/" + name for name in read(prior / "input.json"))
    for name in files:
        dest = Path("jobs/review") / name
        if dest.exists():
            if dest.is_symlink() or digest(dest) != digest(prior / name):
                raise ValueError("Changed common assessment")
        else:
            transfer(prior / name, dest)
    return review


def verify_materials(source, asset, folder):
    material = read(folder / "materials.json")
    work = source / "jobs/room/work"
    expected = {"modeling/draft.glb": digest(asset)}
    for name in ("graph.json", "cameras.json", "routing-used.json"):
        expected["modeling/jobs/room/work/" + name] = digest(work / name)
    if any(material["inputs"][key] != sha for key, sha in expected.items()):
        raise ValueError("Mismatched modeling evidence")
    train = set(read(source / "split.json")["model_frames"])
    if not set(material["lights"]["frames"]) <= train:
        raise ValueError("Unexpected lighting camera")
    for panel in material["panes"].values():
        if len(set(panel["frames"])) < 2 or not set(panel["frames"]) <= train:
            raise ValueError("Unexpected glass observations")
    return material


def atlas_meshes(source, folder):
    if not (folder / "binding.json").is_file():
        excluded = read(folder / "no-atlas.json")
        if (excluded["room"] != folder.name or excluded["split"] != digest(source / "split.json")
                or set(excluded["reasons"]) != v9_assets.eligible_objects(source)):
            raise ValueError("Document every decision to skip synthesis")
        return {}, {}
    bound = folder / "binding.json"
    proposals = v9_assets.prepare(folder, digest(bound), source)
    dispatch = read(folder / "dispatch.json")
    # The first waiting service pinned the archive before the companion evidence was sealed.
    if dispatch["packet"] not in (digest(bound), read(bound)["archive"]):
        raise ValueError("Generation used different images")
    outputs = read(folder / "outputs.json")
    if (outputs["generation"] != digest(folder / "generation.json")
            or outputs["dispatch"] != digest(folder / "dispatch.json")
            or dispatch["graph"] != digest(source / "jobs/room/work/graph.json")):
        raise ValueError("Generation receipt mismatch")
    valid, failed = v9_assets.mesh_results(folder, proposals)
    if outputs["meshes"] != valid or outputs.get("failures", {}) != failed:
        raise ValueError("Changed Atlas candidate set or failure evidence")
    return valid, failed


def supplement(source, asset, folder, work):
    verify_materials(source, asset, folder)
    transfer(folder / "materials.json", work / "v9-materials.json")
    graph = read(work / "graph.json")
    routes = read(source / "jobs/room/work/routing-used.json")
    observations = read(work / "observations.json")
    assets, failures = atlas_meshes(source, folder)
    for path, sha in assets.items():
        stem = Path(path).stem
        key = stem.split("-")[0]
        name = f"routed-{stem}.glb"
        transfer(folder / path, work / name)
        graph[key].setdefault("candidates", {})[stem] = dict(asset=name, sha256=sha, origin="atlas")
    scan = Scan(Scene(asset), work)
    rows = {}
    for key, node in graph.items():
        options = node.get("candidates", {})
        if not options:
            continue
        names = routes.get(key, {}).get("meshes", [])
        if not names or not set(names) <= scan.scene.meshes.keys():
            rows[key] = dict(unavailable="Unidentified or missing draft geometry")
            continue
        try:
            fit = ObjectFit(scan, source, key, observations[key], names)
        except ValueError as error:
            rows[key] = dict(unavailable=str(error))
            continue
        draft = dict(fit.reference, intersecting_objects=fit.conflicts(fit.draft, np.eye(4)))
        scores = {}
        for option in options.values():
            if "asset" not in option:
                continue
            path = work / option["asset"]
            if digest(path) != option["sha256"]:
                raise ValueError("Changed candidate")
            try:
                scores[path.name] = fit.fit(path)
            except ValueError as error:
                scores[path.name] = dict(unavailable=str(error))
        rows[key] = dict(frames=fit.frames, meshes=names, draft=draft, candidates=scores)
        print("compared", key, list(scores), flush=True)
    atomic_json(work / "graph.json", graph)
    atomic_json(work / "v9-fit.json", dict(objects=rows, rejected_files=failures))
    return DIRECTIONS


def trace_adoption(asset, declaration_source, motions):
    evidence = replay_audit.adoption(declaration_source)
    evidence["selected"] = digest(asset)
    rows = evidence.get("objects", {})
    if not any(isinstance(row, dict) for row in rows.values()):
        return evidence
    source = declaration_source.parent
    edited = Scene(asset)
    # The quality stage always names its copy scene.glb, even after an accepted edit.
    declarations = read(replay_audit.routing_record(declaration_source))
    for key, row in rows.items():
        if not isinstance(row, dict) or not row["declared"].endswith(".glb"):
            continue
        try:
            original = combined(Scene(source / row["declared"]).meshes.values())
            placed = combined(edited.meshes[name] for name in row["meshes"])
            matrix = np.asarray(declarations[key]["source_to_world"])
            transforms = [np.asarray(motions.get(name, np.eye(4))) for name in row["meshes"]]
            if not all(np.array_equal(t, transforms[0]) for t in transforms):
                raise ValueError("Separate per-node calibration required")
            row["geometry"] = trace_mesh(original, placed, transforms[0] @ matrix)
        except (KeyError, ValueError, TypeError) as error:
            row["geometry"] = dict(verified=False, reason=str(error))
    return evidence


def registration(source, folder):
    split = digest(source / "split.json")
    if not valid_index(source, read(source / "run/delivery-files.json")):
        raise ValueError("Changed draft")
    asset = source / "jobs/aligned/work/scene.glb"
    verify_materials(source, asset, folder)
    branch = [name for name in ("binding.json", "no-atlas.json") if (folder / name).is_file()]
    if len(branch) != 1:
        raise ValueError("Record a single synthesis decision")
    prior = source.with_name(source.name + "-targeted") / "jobs/review"
    return dict(room=folder.name, source=digest(asset), split=split, review=digest(prior / "review.json"),
                receipt=digest(prior / "receipt.json"), parent=digest(source.parent / "registration.json"),
                materials=digest(folder / "materials.json"), atlas=digest(folder / branch[0]),
                controller=digest(__file__), verifier=digest(v9_assets.__file__), software=batch.versions())


def edit(source, folder):
    asset = refine_room.freeze(source)
    raw = Path("raw")
    if not raw.exists():
        raw.symlink_to((source / "raw").resolve(strict=True))
    if raw.resolve() != (source / "raw").resolve():
        raise ValueError("Different scan")
    for name in ("split.json", "jobs/room/work/groups.json"):
        if Path(name).exists():
            if Path(name).is_symlink() or digest(name) != digest(source / name):
                raise ValueError("Changed split or groups")
        else:
            transfer(source / name, Path(name))
    review = common_review(source, asset)
    try:
        if not review["verdict"]["issues"]:
            refine_room.record_no_repair(review)
            return False
        result = refine_room.run_arm(source, asset, review, "targeted",
                                     lambda work: supplement(source, asset, folder, work))
        print("Repair", result["accepted"], result["errors"], flush=True)
        return result["accepted"]
    finally:
        refine_room.account(source, ["review", "targeted", "targeted-review"])


def execute(study, source, folder, expected):
    import final_metrics
    from instance_boxes import endpoint

    registered = folder / "arm.json"
    if digest(registered) != expected or read(registered) != registration(source, folder):
        raise ValueError("Unrecognized V9 configuration")
    repair = folder / "repair"
    repair.mkdir(exist_ok=True)
    with ExitStack() as stack, chdir(repair):
        budget = v9_assets.exclusive(study, stack)
        if Path("terminal.json").exists():
            raise FileExistsError("Already measured")
        index = len(list(Path(".").glob("attempt-*.json")))
        log = Path(f"attempt-{index}.json")
        state = dict(registration=expected, budget=budget, start=time.time())
        atomic_json(log, state)
        with log.with_suffix(".csv").open("x") as stream:
            tracker = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                                        "--format=csv,noheader,nounits", "-l", "3"], stdout=stream)
            try:
                accepted = edit(source, folder)
                state["decision"] = time.time()
                candidate = Path("jobs/targeted/work/candidate.glb")
                if Path("jobs/targeted/rebuild.json").is_file():
                    replay_audit.audit(candidate, Path("jobs/targeted-replay/work/candidate.glb"))
                location, role, sha = endpoint(source, repair, "targeted")
                chosen = location / "jobs" / role / "work/scene.glb"
                declared = candidate if accepted else source / "jobs/room/work/scene.glb"
                motions = {} if accepted else read(source / "jobs/aligned/work/refine.json")["motions_blender"]
                trace = trace_adoption(chosen, declared, motions)
                if trace["selected"] != sha:
                    raise ValueError("Asset evidence is for a different endpoint")
                atomic_json("adoption.json", trace)
                state["diagnostics"] = time.time()
                result = final_metrics.evaluate(source, repair, "targeted", study / "inputs", folder.name)
                if result["sha256"] != sha:
                    raise ValueError("Score and asset evidence disagree")
                atomic_json("measurement.json", result)
            finally:
                tracker.terminate()
                tracker.wait()
                state["end"] = time.time()
                atomic_json(log, state)
        files = [Path(name) for name in ("adoption.json", "measurement.json", "accounting.json")]
        files.extend(Path(".").glob("attempt-*"))
        atomic_json("terminal.json", dict(registration=expected, selected=result["sha256"],
                                          accepted=accepted, files=file_index(Path("."), files)))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("room", choices=ROOMS)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seal", action="store_true")
    mode.add_argument("--run")
    args = parser.parse_args()
    study = args.study.resolve(strict=True)
    folder = study / "trio-v9" / args.room
    source = v9_assets.draft_source(study, args.room)
    if args.seal:
        path = folder / "arm.json"
        if path.exists():
            raise FileExistsError("Keep the existing registration")
        atomic_json(path, registration(source, folder))
        print(digest(path))
    else:
        execute(study, source, folder, args.run)
