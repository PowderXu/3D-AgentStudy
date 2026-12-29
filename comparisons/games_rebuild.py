"""Independently rebuild the last signed ARKit background without replaying the model."""

import hashlib
import json
from pathlib import Path
import shutil
import sys

CAPTURE = "capture-01"
PI3X = "c96e45846c7d2c34a415c9794e8c3c7ef1fd7f5977f0ac9eaad980f7a78e5bc4"
CHECKPOINT = "14e14502b20ad794fc8abe4ac8e4c1f2c660d781808feb0740142f85589ae52b"
EDIT = "a03d977480ccf5cec4540bbdfe94fedfcadf7b0bcd2c6492be15a6842ff9146c"
VERIFIER = "64bdadd54d0a163196dac57b2fa080f334a79c6dad01e102ba2eb5faf5a5075f"


def read(path):
    return json.loads(path.read_text())


def signed_edit(scene):
    """Keep only source and validation evidence. Never copy the editor's preview GLB."""
    from checkpoint import file_index

    work = scene / ".background-work"
    names = ("baseline.json", "baseline-geometry.json", "background_rounds.json",
             "room/Room.py", "background_validation.json", "checkpoint.py")
    paths = [work / name for name in names]
    if any(p.resolve() != p for p in paths):
        raise ValueError("Unexpected link in background evidence")
    files = file_index(scene, paths)
    if hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() != EDIT:
        raise ValueError("Changed ARKit edit evidence")
    report = read(work / "background_validation.json")
    if (not report["pass"] or report["source_sha256"] != files[".background-work/room/Room.py"]
            or report["source_sha256"] != files[".background-work/checkpoint.py"]):
        raise ValueError("Missing signed background source")
    return files


def rebuild():
    """Run only the upstream independent verification step in the credential-free worker."""
    import check

    check.hold_locks()
    if Path("/account/auth.json").exists() or list(Path("/input").iterdir()) != [Path("/input") / CAPTURE]:
        raise RuntimeError("Expected only ARKit modeling inputs and no login")
    check.readonly_files(Path("/input") / CAPTURE)
    from scene_refinement import refine_background as native

    check.checked(Path(native.__file__), VERIFIER)
    scene = Path("/work/results") / CAPTURE
    initial = scene / "scene_initialization/room"
    work = scene / ".background-work"
    inputs = native.load_refinement_inputs(initial)
    protected = native.protected_files(initial)
    baseline = read(work / "baseline.json")
    if baseline["protected_files"] != protected:
        raise ValueError("Protected asset set changed")
    # Restore all assets from initialization. Only Room.py comes from the signed edit.
    source = work / "room/Room.py"
    shutil.copytree(initial, source.parent)
    native.prepare_background_evidence(source.parent, inputs["observations"])
    shutil.copyfile(work / "checkpoint.py", source)
    editor = native.BackgroundEditor(work, read(work / "job.json"))
    report, _ = editor._verify_edit(initial, inputs, protected, baseline,
                                    read(inputs["layout"]), read(work / "baseline-geometry.json"))
    if report["source_sha256"] != native.file_sha256(work / "checkpoint.py"):
        raise ValueError("Rebuilt a different recipe")
    result = scene / "offline.glb"
    (work / "room_preview/Room.glb").rename(result)
    native.write_json(scene / "offline.json", dict(source=result.name, sha256=native.file_sha256(result),
                      recipe=report["source_sha256"], rays=report["wall_ray_count"], verifier=VERIFIER))


def run():
    """Keep the original failure, model bill and initialization measurement intact."""
    from checkpoint import digest
    import games_preflight as native
    import games_run
    import games_score
    import room_worker

    study = native.STUDY
    prior = study / "comparisons/trio-games-door" / CAPTURE
    job = study / "comparisons/trio-games-rebuild" / CAPTURE
    arguments = games_run.inputs(study, CAPTURE, PI3X)
    scene, files, _ = games_run.background_checkpoint(prior, PI3X, CHECKPOINT)
    files.update(signed_edit(scene))
    # The matching checkpoint.py is sufficient. Recreate the whole room from the seed.
    del files[".background-work/room/Room.py"]
    dispatch = read(prior / "dispatch.json")
    error = read(scene / "manifest.json")["stages"]["scene_refinement"]["error"]
    if dispatch["remaining"] != 7390 or error != "Subscription receipt totals differ":
        raise ValueError("Unexpected ARKit stop")
    remaining = int(dispatch["remaining"] - read(prior / "elapsed.json")["seconds"])
    # The first independent rebuild stopped before assembly because capture/ was absent.
    if job.exists():
        native.checked(job / "exit.json", "300717d613acfa27b85426c6bbc4a64931c9689cd1fa4880d0427371c247f419")
        elapsed = native.checked(job / "elapsed.json", "1b79553185e60d0605800173f5fd5276539abf459bea9c45cad558b758020d1d")
        remaining = int(remaining - read(elapsed)["seconds"])
        job = study / "comparisons/trio-games-rebuild-02" / CAPTURE
    identity = dict(capture=CAPTURE, upstream=PI3X, original=CHECKPOINT, edit=EDIT, remaining=remaining,
                    offline=True, launcher=digest(__file__), sandbox=digest(native.__file__))
    with room_worker.measured(study, job, identity) as locks:
        games_run.copy_checkpoint(scene, files, job / "results" / CAPTURE)
        code = native.launch(study, job, login=False, locks=locks, capture=CAPTURE,
                             remaining=remaining, offline_rebuild=True)
    evidence = job / "work/results" / CAPTURE / "offline.json"
    room_worker.finish(job, code, offline=digest(evidence) if code == 0 else None)
    if code or (job / "account/starts").exists():
        raise RuntimeError("Offline background rebuild failed")
    assessment = job / "assessment"
    with room_worker.assessment_slot(study):
        games_run.reader(study, "games_rebuild.py", [*arguments, prior, job, study / "inputs"])
        games_score.score(assessment, digest(assessment / "outcome.json"), study / "inputs")
    print(CAPTURE, "offline measurement", digest(assessment / "measurement.json"))


def verified_result(job, original):
    from checkpoint import digest

    evidence = job / "work/results" / CAPTURE / "offline.json"
    record = read(job / "exit.json")
    saved = read(evidence)
    if (record["exit"] or record["dispatch"] != digest(job / "dispatch.json")
            or record["offline"] != digest(evidence) or saved["verifier"] != VERIFIER
            or (job / "account/starts").exists() or saved["source"] != "offline.glb"
            or saved["recipe"] != digest(original / ".background-work/checkpoint.py")):
        raise ValueError("Unverified offline rebuild")
    return dict(saved, offline_dispatch=record["dispatch"], offline_receipt=record["offline"])


def assess(scene, cameras, cloud, upstream, prior, job, data):
    """Report a supplemental rebuild, never a native publication or adopted checkpoint."""
    import games_delivery
    import games_readback

    workspace = job / "work/results" / CAPTURE
    original = prior / "work/results" / CAPTURE
    inputs = games_readback.verify(scene, cameras, cloud, upstream,
                                   observations=workspace / "scene_parsing/observations")
    exit_code = read(prior / "exit.json")["exit"]
    production = games_delivery.production(original, upstream, exit_code)
    report = dict(inputs=inputs, production=production, native_exit=exit_code, published=False,
                  candidate="offline-background", **verified_result(job, original))
    games_delivery.assess(data, workspace, job / "assessment", report)


if __name__ == "__main__":
    scene, cameras, cloud, receipt, prior, job, data = sys.argv[1:]
    assess(Path(scene), cameras, Path(cloud), receipt, Path(prior), Path(job), Path(data))
