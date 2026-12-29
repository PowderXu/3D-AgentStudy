"""Isolated, three-room Single Agent + Full Tools comparison against frozen V9."""

import argparse
from contextlib import chdir, ExitStack
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from checkpoint import atomic_json, digest, file_index, valid_index
from finish import check_job, read, transfer
import batch
import run
import v9_assets

ARMS = {
    "arkit-42444953": ("control-v1", "22026a5a83c8a57afdd570cb2763415c22bbc74194fc94d18921894e9e9d89c7"),
    "mushroom-honka": ("control-v4", "78aa8c0d204a6c50bc529902a03f356ab22f19faad763820862e88bb653435b4"),
    "replica-room1": ("control-v4", "1251a0e3762551fbe3e1eb98b37d84bb90a3321c530031310da65d66bd5b9317"),
}
ATLAS_OUTPUTS = {
    "arkit-42444953": "016ee23634a3cff95a1f520cc98f4394ddce0dac35865cdc8bf15c4a4c19a833",
    "mushroom-honka": "6e4f0e03f9a6475b800db0c93a63b7fa047ab288e545316d0c3c405dbdc5a848",
    "replica-room1": "9d8a40947c0430c259afae32b0464923f307be9f14b76faa4294182c0713ba22",
}


def replace_once(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"Unexpected historical code in {path}")
    path.write_text(text.replace(old, new))


def instrument(code):
    """Apply only to a private copy of the pinned controller. Keep stock validation."""
    runner = code / "runner"
    transfer(Path(__file__).with_name("single_session.py"), runner / "single_session.py")
    session = runner / "tools/session"
    replace_once(session, 'exec codex exec --json', '''continuation=()
if [[ "$ROOM_ROLE" == room || "$ROOM_ROLE" == targeted ]]; then
    continuation=(resume)
    thread=$(cat /account/resume-id)
    [[ "$thread" =~ ^[0-9a-f-]{36}$ ]]
    images+=("--" "$thread")
else
    images+=("--")
fi
exec codex exec --json''')
    replace_once(session, '"${images[@]}" -- "$(cat task.txt)"',
                 '"${continuation[@]}" "${images[@]}" "$(cat task.txt)"')
    replace_once(runner / "isolate", 'office-ablation-$job-$$', '${SINGLE_UNIT:?}')
    arm = code / "comparisons/v9_arm.py"
    if arm.is_file():
        replace_once(arm, '    assets, failures = atlas_meshes(source, folder)',
                     '    from single_review import cached_views\n'
                     '    assets, failures = cached_views(source, folder)')
        if code.parent.name != "arkit-42444953":
            replace_once(arm.with_name("v9_assets.py"), 'source.name != folder.name + "-routed"',
                         'source.name != "draft" or source.parent.name != folder.name')
    launcher = runner / "run.py"
    text = launcher.read_text()
    i = text.index("        subprocess.run(", text.index('def invoke('))
    j = text.index('    if not (folder / "end")', i)
    if 'CODE / "invoke"' not in text[i:j]:
        raise ValueError("Missing role launcher")
    launcher.write_text(text[:i] + "        from single_session import metered_invoke\n"
                        "        metered_invoke(role, hard_seconds)\n" + text[j:])
    replace_once(runner / "ledger.py", "    tokens = {",
                 "    from single_session import stage_usage\n"
                 "    responses, completed = stage_usage(folder, events, responses, completed)\n"
                 "    tokens = {")
    # Prior planner usage is already included in base. Ignore it when reading the resumed log.
    replace_once(runner / "budget.py", "    costs = {}",
                 '    inherited = json.loads(Path("jobs/planner/receipt.json").read_text())["receipts"]\n'
                 '    costs = {}')
    replace_once(runner / "budget.py", '                        costs[row["response_id"]] = equivalent(row["usage"])',
                 '                        if row["response_id"] not in inherited:\n'
                 '                            costs[row["response_id"]] = equivalent(row["usage"])')
    replace_once(runner / "routing.py", '    invoke("planner", seconds=300, hard_seconds=300)',
                 '    from single_agent import verify_perception\n'
                 '    verify_perception(work, job)\n'
                 '    invoke("planner", seconds=300, hard_seconds=300)')
    replace_once(runner / "routing.py", '    with (folder / "trellis.log").open("x") as log:',
                 '    from single_agent import cached_batch\n'
                 '    if cached_batch(folder, record):\n'
                 '        return\n'
                 '    with (folder / "trellis.log").open("x") as log:')


def perception_files(old):
    # Explicit allowlist. The legacy Honka resumption also carried a complete planner.
    survey = old / "jobs/survey"
    check_job(survey / "work")
    discovery = read(old / "run/discovery.json")
    if discovery["status"] != "complete" or digest(old / "run/scan/inventory.json") != (
            old / "run/survey.lock").read_text():
        raise ValueError("Incomplete discovery")
    files = [old / "run" / s for s in ("survey.lock", "survey-rejected.json", "discovery.json")]
    files += [survey / s for s in ("input.json", "receipt.json", "start", "end",
                                  "events.jsonl", "status.log", "lock")]
    files += list((survey / "account/sessions").rglob("rollout*.jsonl"))
    files += [p for p in (survey / "work").rglob("*") if p.is_file()]
    for path in (old / "run/scan").iterdir():
        if path.suffix != ".png" and path.name != "inventory.json":
            raise ValueError("Unexpected perception artifact")
        files.append(path)
    return files


def verify_perception(work, job):
    original = Path(os.environ["SINGLE_ORIGINAL"])
    if read(job / "input.json") != read(original / "jobs/planner/input.json"):
        raise ValueError("Planning packet differs from V9")
    inputs = read(original / "jobs/room/input.json")
    for name in ("cameras.json", "observations.json", "points.npz", "objects.txt"):
        if digest(work / name) != inputs[name]:
            raise ValueError(f"Different observation {name}")


def cached_batch(folder, request):
    """Only an identical ordered batch may share the deterministic original computation."""
    if folder.resolve() != (Path(os.environ["SINGLE_ROOM"]) / "draft/run/assets"):
        return False
    old = Path(os.environ["SINGLE_ORIGINAL"]) / "run/assets"
    previous = read(old / "generation.json")
    if previous["exit"] != 0 or any(previous[k] != request[k] for k in ("command", "model", "implementation")):
        return False
    crops = file_index(folder, sorted((folder / "crops").glob("*.png")))
    if not crops or crops != file_index(old, sorted((old / "crops").glob("*.png"))):
        return False
    expected = read(Path(os.environ["SINGLE_ORIGINAL"]) / "jobs/room/input.json")
    meshes = [Path("meshes") / (Path(c).stem + ".glb") for c in crops]
    if any(not (old / m).is_file() or digest(old / m) != expected.get("routed-" + m.name)
           for m in meshes):
        return False
    for m in meshes:
        transfer(old / m, folder / m)
    duration = previous["end"] - previous["start"]
    if not 0 < duration <= 900:
        raise ValueError("Invalid cache duration")
    atomic_json(folder / "generation.json", dict(request, end=time.time(), exit=0, timeout=False,
                cached=digest(old / "generation.json"), inputs=crops, charged_seconds=duration))
    # Both the live budget display and the final comparable clock include this charge.
    clock = Path("cold-start")
    clock.write_text(str(float(clock.read_text()) - duration))
    return True


def prepare(study, room):
    tag, expected = ARMS[room.name]
    old = v9_assets.draft_source(study, room.name)
    arm = study / "trio-v9" / room.name / "arm.json"
    controller = study / "trio-v9" / tag / "code"
    if digest(arm) != expected or digest(arm.with_name("outputs.json")) != ATLAS_OUTPUTS[room.name]:
        raise ValueError("Different V9 registration")
    report = read(arm)
    if (not valid_index(controller, report["software"])
            or digest(controller / "comparisons/v9_arm.py") != report["controller"]
            or digest(controller / "comparisons/v9_assets.py") != report["verifier"]
            or digest(old / "split.json") != report["split"]
            or digest(old / "jobs/aligned/work/scene.glb") != report["source"]
            or not valid_index(old, read(old / "run/delivery-files.json"))):
        raise ValueError("Inconsistent parent configuration")
    base = old.parent.parent / "code"
    parent = read(old.parent / "registration.json")
    if not valid_index(base, parent["software"]):
        raise ValueError("Historical draft software changed")
    room.mkdir()
    for phase, root in (("build", base), ("revise", controller)):
        code = room / phase
        shutil.copytree(root, code, ignore=shutil.ignore_patterns("__pycache__"))
        instrument(code)
    draft = room / "draft"
    draft.mkdir()
    files = perception_files(old)
    for path in files:
        transfer(path, draft / path.relative_to(old))
    with chdir(draft):
        check_job(Path("jobs/survey/work"))
        if Path("jobs/planner").exists():
            raise ValueError("Inherited planning decision")
    manifest = file_index(room, [draft / f.relative_to(old) for f in files])
    for phase in ("build", "revise"):
        manifest.update(file_index(room, sorted((room / phase).rglob("*"))))
    support = Path(__file__).resolve().parent
    dependencies = file_index(support, [support / name for name in (
        "single_review.py", "v9_materials.py", "light_passes.py", "pane_fit.py")])
    atomic_json(room / "protocol.json", dict(arm=expected, original=str(old), split=report["split"],
                support=dependencies,
                files=manifest, parent=report["parent"], controller=tag, atlas_outputs=ATLAS_OUTPUTS[room.name],
                launcher=digest(__file__), session=digest(Path(__file__).with_name("single_session.py"))))
    print("Prepared", room.name, len(files), digest(room / "protocol.json"), flush=True)


def build(room, old):
    folder = room / "draft"
    with chdir(folder):
        Path("run").mkdir(exist_ok=True)
        run.freeze_inputs((old / "raw").resolve(strict=True), old / "split.json", False, "tools", "routed")
        if digest("split.json") != digest(old / "split.json"):
            raise ValueError("Split changed")
        discovery = read("run/discovery.json")
        elapsed = discovery["end"] - discovery["start"]
        if not Path("cold-start").exists():
            clock = time.time()
            atomic_json("shared.json", dict(start=clock, charged_seconds=elapsed))
            Path("cold-start").write_text(str(clock - elapsed))
        run.stage("editing", run.edit)
        run.stage("delivery", lambda: run.run_python("finish"))
        import replay_audit
        replay_audit.audit("jobs/room/work/scene.glb", "jobs/rebuild/work/scene.glb")
        if not Path("measurement.json").exists():
            import final_metrics
            atomic_json("measurement.json", final_metrics.evaluate(folder, data=room.parents[1] / "inputs",
                                                                    name=room.name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("room", choices=ARMS)
    parser.add_argument("stage", choices=("prepare", "build", "revise"))
    args = parser.parse_args()
    study = args.study.resolve()
    room = study / "single-full-01" / args.room
    os.umask(0o077)
    if args.stage == "prepare":
        prepare(study, room)
        return
    plan = read(room / "protocol.json")
    if (not valid_index(room, plan["files"]) or plan["launcher"] != digest(__file__)
            or not valid_index(Path(__file__).resolve().parent, plan["support"])
            or Path(run.__file__).parent.parent != room / args.stage):
        raise ValueError("Unverified code or checkpoint")
    old = Path(plan["original"])
    if (digest(old.parent / "registration.json") != plan["parent"]
            or digest(old / "split.json") != plan["split"]):
        raise ValueError("Different historical draft")
    os.environ.update(SINGLE_ORIGINAL=str(old), SINGLE_ROOM=str(room), SINGLE_STUDY=str(study))
    with ExitStack() as stack:
        budget = v9_assets.exclusive(study, stack)
        print("Starting", room.name, args.stage, time.time(), budget, flush=True)
        if args.stage == "build":
            build(room, old)
        else:
            from single_review import revise
            revise(study, room)
        print("Finished", room.name, args.stage, time.time(), flush=True)


if __name__ == "__main__":
    main()
