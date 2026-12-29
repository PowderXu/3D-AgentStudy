"""Single-writer scan to room entry point. Each output directory is one durable run."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from checkpoint import atomic_json, build_sources, digest, file_index, isolate_partial, valid_index
from ledger import receipt

CODE = Path(__file__).resolve().parent


def freeze_inputs(raw, manifest, layout, editor_packet="standard", workflow="unified", fit=True):
    split = json.loads(manifest.read_text())
    train, held = split["model_frames"], split["review_frames"]
    if not train or not held or len(set(train + held)) != len(train + held):
        raise ValueError("Model and review frames must be nonempty, unique and disjoint")
    for i in train + held:
        names = {f"frame_{i:05}.jpg", f"frame_{i:05}.json", f"depth_{i:05}.png", f"conf_{i:05}.png"}
        files = split["frame_files"][str(i)]
        if set(files) != names:
            raise ValueError(f"Incomplete input bundle {i}")
        for name in names:
            if digest(raw / name) != files[name]:
                raise ValueError(f"Unexpected content in {name}")
    if layout and digest(raw / "room.usdz") != split["original_roomplan_sha256"]:
        raise ValueError("Unexpected RoomPlan")
    split["layout"] = layout
    code = {}
    for root in (CODE, CODE.parent / "prompts"):
        for path in root.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                code[str(path.relative_to(CODE.parent))] = digest(path)
    frozen = Path("split.json")
    for name, value in (("editor-packet", editor_packet), ("workflow", workflow), ("fit", fit)):
        policy = Path("run", name + ".json")
        if not frozen.exists():
            atomic_json(policy, value)
        elif not policy.exists() or json.loads(policy.read_text()) != value:
            raise ValueError(f"Changed {name}, use a fresh output directory")
        code[str(policy)] = digest(policy)
    if frozen.exists():
        if json.loads(frozen.read_text()) != split or Path("raw").resolve() != raw:
            raise ValueError("Input changed, use a fresh run directory")
        if json.loads(Path("source.json").read_text()) != code:
            raise ValueError("Source changed, resume with your pinned copy")
        return
    if not Path("raw").is_symlink():
        Path("raw").symlink_to(raw, target_is_directory=True)
    elif Path("raw").resolve() != raw:
        raise ValueError("A different raw directory is already linked")
    atomic_json(Path("source.json"), code)
    atomic_json(frozen, split)
    print("frames", len(train), "held", len(held), "layout", layout, flush=True)


def run_python(name, *args):
    subprocess.run([sys.executable, "-u", CODE / (name + ".py"), *args], check=True)


def invoke(role, seconds=1200, hard_seconds=1200):
    folder = Path("jobs") / role
    work = folder / "work"
    locked = json.loads((folder / "input.json").read_text())
    if not all(
        (work / name).is_file() and not (work / name).is_symlink() and digest(work / name) == sha
        for name, sha in locked.items()
    ):
        raise ValueError(f"{role} input changed")
    if not (folder / "start").exists():
        if not 0 < seconds <= hard_seconds <= 1200:
            raise ValueError("Invalid role deadline")
        (work / "deadline.txt").write_text(str(int(time.time()) + seconds))
        subprocess.run(
            ["bash", CODE / "invoke", role],
            stdin=subprocess.DEVNULL,
            env=dict(os.environ, ROLE_LIMIT=str(hard_seconds)),
            check=False,
        )
    if not (folder / "end").exists():
        raise RuntimeError(f"{role} already started, inspect live process before resuming")
    result = receipt(folder)
    result["inputs_unchanged"] = all(
        not (work / name).is_symlink() and digest(work / name) == sha
        for name, sha in locked.items()
    )
    result["artifacts"] = {
        p.name: digest(p)
        for p in work.iterdir()
        if not p.is_symlink()
        and p.is_file()
        and p.suffix in (".py", ".glb", ".blend", ".json")
        and p.name not in locked
    }
    if role in {"builder", "room", "full", "targeted"}:
        generated = (p for p in build_sources(work) if str(p.relative_to(work)) not in locked)
        result["artifacts"].update(file_index(work, generated))
    path = folder / "receipt.json"
    if path.exists() and json.loads(path.read_text()) != result:
        raise ValueError(f"{role} receipt changed")
    atomic_json(path, result)
    print(role, result["verified"], result["count"], result["tokens"], flush=True)
    if not result["verified"] or not result["inputs_unchanged"]:
        raise RuntimeError(f"{role} failed subscription, usage or input checks")
    if role == "survey" and result["tools"]:
        raise RuntimeError("Survey used tools")


def discover():
    survey = Path("jobs/survey")
    if not (survey / "input.json").exists():
        if (survey / "start").exists():
            raise RuntimeError("Survey began but its input record is missing")
        isolate_partial(survey)
        run_python("prepare")
        atomic_json(survey / "input.json", {p.name: digest(p) for p in (survey / "work").iterdir()})
    # Automatic masks use only raw training frames. Overlap them with the independent survey.
    with subprocess.Popen([sys.executable, "-u", CODE / "proposals.py"]) as masks:
        invoke("survey")
        if masks.wait():
            raise RuntimeError("Mask generation failed")
    if not Path("run/survey.lock").exists():
        run_python("segment")


def verify_editor_input(directory, handoff):
    work = directory / "work"
    expected = json.loads((directory / "input.json").read_text())
    if handoff:
        record = json.loads((directory / "handoff.json").read_text())
        if record["builder"] != digest("jobs/builder/receipt.json"):
            raise ValueError("Different initial builder receipt")
        if expected.keys() & record["editable"].keys():
            raise ValueError("Handoff overlaps immutable files")
        expected.update(record["editable"])
    paths = list(work.rglob("*"))
    if any(p.is_symlink() for p in paths) or file_index(work, paths) != expected:
        raise ValueError("Unexpected or missing files before editing")


def edit_role(role):
    directory = Path("jobs", role)
    if not (directory / "input.json").exists():
        if (directory / "start").exists():
            raise RuntimeError("Editor began but its input record is missing")
        isolate_partial(directory)
        run_python("packet", role)
    hard = 1200
    handing_over = role == "room" and json.loads(Path("run/workflow.json").read_text()) == "handoff"
    if handing_over:
        first = json.loads(Path("jobs/builder/receipt.json").read_text())
        hard = int(1200 - first["seconds"])
    if not (directory / "start").exists():
        verify_editor_input(directory, handing_over)
    with Path("budget.log").open("a") as log:
        watcher = subprocess.Popen([sys.executable, CODE / "budget.py", role], stdout=log)
        try:
            invoke(role, seconds=480 if role == "builder" else hard, hard_seconds=hard)
        finally:
            watcher.terminate()
            watcher.wait()


def edit():
    if json.loads(Path("run/workflow.json").read_text()) == "handoff":
        edit_role("builder")
    edit_role("room")


def stage(name, function):
    state = Path("run") / (name + ".json")
    if state.exists() and json.loads(state.read_text())["status"] == "complete":
        if name != "delivery":
            return
        record = Path("run/delivery-files.json")
        if record.is_file() and valid_index(Path("."), json.loads(record.read_text())):
            return
    report = {"status": "running", "start": time.time()}
    atomic_json(state, report)
    print(name, report["start"], flush=True)
    try:
        function()
        report["status"] = "complete"
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        report["end"] = time.time()
        atomic_json(state, report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--roomplan", action="store_true")
    parser.add_argument(
        "--no-fit",
        action="store_true",
        help="Keep the editor's original transforms for the fitting ablation",
    )
    parser.add_argument(
        "--editor-packet", choices=("standard", "tools", "selected"), default="standard"
    )
    parser.add_argument(
        "--workflow", choices=("unified", "private-survey", "handoff", "routed"), default="unified"
    )
    parser.add_argument(
        "--through", choices=("inputs", "survey", "editor", "delivery"), default="delivery"
    )
    args = parser.parse_args()
    raw, manifest = args.raw.resolve(strict=True), args.split.resolve(strict=True)
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(args.output)
    with Path(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Path("run").mkdir(exist_ok=True)
        if not Path("cold-start").exists():
            Path("cold-start").write_text(str(time.time()))
        freeze_inputs(
            raw, manifest, args.roomplan, args.editor_packet, args.workflow, not args.no_fit
        )
        if args.through == "inputs":
            return
        stage("discovery", discover)
        if args.through == "survey":
            return
        stage("editing", edit)
        if args.through == "editor":
            return
        stage("delivery", lambda: run_python("finish"))


if __name__ == "__main__":
    main()
