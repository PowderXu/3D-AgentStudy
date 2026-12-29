"""Build just the fitted draft from the sealed survey, with editor-selected tools."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir, ExitStack
import json
import os
from pathlib import Path
import shutil
import stat
from threading import Event
import time

import ablation_meter
from checkpoint import atomic_json, digest, file_index, valid_index
import final_metrics
from finish import check_job, read, transfer
import replay_audit
import routing
import run
from single_agent import ARMS, perception_files, replace_once
import v9_assets


CHOICES = """
Choose modeling methods and supports directly from the observations as you build.
Optional local tools: one batch, at most 3 rigid objects for TRELLIS.2 (up to two
observed views each), simulated paper sheets and transparent surface estimates.
To request any of these, write a JSON object to assets.tmp and rename it to
request-assets.json, using integer inventory IDs under trellis, paper or transparent.
Omit unused keys. Use each ID once. For example the empty request would be
{"trellis": [], "paper": [], "transparent": []}. A request is optional.
If useful, submit early and keep building while the tools work. For status see
/candidates/status.json. Once ready, inspect /candidates/options.json and copy any
needed routed-*.glb and sheet-*.npy files to /work without renaming. Build from
those local copies so the source can replay offline. Fall back to Blender if needed.
"""


def tool_request(data, inventory):
    if not isinstance(data, dict) or not data.keys() <= {"trellis", "paper", "transparent"}:
        raise ValueError("Only local asset requests are allowed")
    request = {"trellis": [], "paper": [], "transparent": [], "supports": []}
    seen = set()
    for kind, ids in data.items():
        if not isinstance(ids, list) or (kind == "trellis" and len(ids) > 3):
            raise ValueError("Invalid IDs or mesh batch exceeds three objects")
        for key in ids:
            if type(key) is not int or str(key) not in inventory or key in seen:
                raise ValueError("Unknown or repeated inventory ID")
            seen.add(key)
        request[kind] = ids
    return request


def serve_assets(stopped):
    """Only accept IDs. Run the pinned geometry tools on a separate immutable input copy."""
    dest = Path("options")
    pending = Path("jobs/room/work/request-assets.json")
    while not stopped.wait(1):
        try:
            fd = os.open(pending, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            continue
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("Expected a regular request file")
            data = stream.read(8193)
        break
    else:
        return

    work = Path("run/tool-input")
    inventory = read(work / "observations.json")
    try:
        if len(data) > 8192:
            raise ValueError("Oversized request")
        request = tool_request(json.loads(data), inventory)
    except ValueError as error:
        atomic_json(dest / "status.json", dict(state="rejected", reason=str(error)))
        return
    atomic_json("run/asset-request.json", request)
    atomic_json(dest / "status.json", dict(state="working", start=time.time()))
    # The tool batch has no edges or inferred routes. No planner is launched.
    routing.requested_assets(work, request, inventory)
    results = read(work / "graph.json")
    options = {str(k): results[str(k)] for ids in request.values() for k in ids}
    for pattern in ("routed-*.glb", "sheet-*.npy"):
        for path in work.glob(pattern):
            transfer(path, dest / path.name)
    atomic_json(dest / "options.json", options)
    atomic_json(dest / "status.json", dict(state="ready", end=time.time()))


def prepare(room, source):
    original = source.parents[1] / "code"
    parent = read(source.parent / "registration.json")
    if not valid_index(original, parent["software"]):
        raise ValueError("Changed original software")
    code = room / "build"
    runner = code / "runner"
    shutil.copytree(original, code, ignore=shutil.ignore_patterns("__pycache__"))
    ablation_meter.instrument(code)
    replace_once(runner / "routing.py", "def route(work):\n    plan, inventory, nodes = plan_room(work)",
                 "def requested_assets(work, plan, inventory):\n    nodes = graph(plan, inventory)")
    # Audit against the host's post-request manifest, never an editor-authored graph.
    replace_once(runner / "replay_audit.py", '    graph = read(work / "graph.json")',
                 '    options = Path("options/options.json")\n'
                 '    graph = read(options) if options.is_file() else {}')
    replace_once(runner / "isolate", ' -p "BindReadOnlyPaths=$tools:/tools',
                 ' -p "BindReadOnlyPaths=$base/options:/candidates"\n -p "BindReadOnlyPaths=$tools:/tools')
    # Use the same post-export checks as the routed arm, without a planner receipt.
    finish = runner / "finish.py"
    replace_once(finish, '    if not routed and not stats["same_groups"]:',
                 '    standard = read("run/workflow.json") not in ("routed", "unplanned")\n'
                 '    if standard and not stats["same_groups"]:')
    replace_once(finish, 'if not routed and not stats["exact"]:', 'if standard and not stats["exact"]:')
    replace_once(finish, 'if not routed:\n        check_motion(info)', 'if standard:\n        check_motion(info)')
    draft = room / "draft"
    draft.mkdir()
    for src in perception_files(source):
        transfer(src, draft / src.relative_to(source))
    with chdir(draft):
        check_job(Path("jobs/survey/work"))
        run.CODE = runner
        run.freeze_inputs((source / "raw").resolve(strict=True), source / "split.json",
                          False, "tools", "unplanned")
        if digest("split.json") != digest(source / "split.json"):
            raise ValueError("Changed camera split")
        start = time.time()
        run.run_python("packet", "room")
        packet_seconds = time.time() - start
        job = Path("jobs/room")
        work = job / "work"
        original_inputs = read(source / "jobs/room/input.json")
        inputs = read(job / "input.json")
        if {"graph.json", "findings.json"} & inputs.keys() or Path("jobs/planner").exists():
            raise ValueError("Inherited a decision")
        for name, sha in inputs.items():
            if name != "task.txt" and original_inputs.get(name) != sha:
                raise ValueError(f"Measurement mismatch {name}")
            if name in ("observations.json", "points.npz", "cameras.json") or name.startswith(("conf_", "depth_", "frame_")):
                transfer(work / name, Path("run/tool-input") / name)
        text = work / "task.txt"
        historical = (runner / "routing.py").read_text().split('ASSEMBLY = """', 1)[1].split('"""')[0]
        tail = historical[historical.index("For each provided"):]
        text.write_text(text.read_text() + CHOICES + tail)
        inputs["task.txt"] = digest(text)
        atomic_json(job / "input.json", inputs)
        run.verify_editor_input(job, False)
        Path("options").mkdir()
        atomic_json("options/status.json", dict(state="available"))
        atomic_json("protocol.json", dict(inputs=digest(job / "input.json"), split=digest("split.json"),
                    code=file_index(code, code.rglob("*")), shared=file_index(Path("."), Path("run").rglob("*")),
                    controller=digest(__file__), packet_seconds=packet_seconds,
                    original=digest(source.parent / "registration.json")))
        print(room.name, "matched inputs", len(inputs), digest("protocol.json"))


def execute(room, source):
    draft = room / "draft"
    protocol = read(draft / "protocol.json")
    if (run.CODE != room / "build/runner" or digest(__file__) != protocol["controller"]
            or digest(draft / "jobs/room/input.json") != protocol["inputs"]
            or digest(source.parent / "registration.json") != protocol["original"]
            or not valid_index(room / "build", protocol["code"])
            or not valid_index(draft, protocol["shared"])):
        raise ValueError("Changed controller or input packet")
    with chdir(draft):
        run.freeze_inputs((source / "raw").resolve(strict=True), source / "split.json",
                          False, "tools", "unplanned")
        discovery = read("run/discovery.json")
        elapsed = discovery["end"] - discovery["start"] + protocol["packet_seconds"]
        if not Path("cold-start").exists():
            Path("cold-start").write_text(str(time.time() - elapsed))
        with ThreadPoolExecutor(max_workers=1) as worker:
            stopped = Event()
            tools = worker.submit(serve_assets, stopped)
            try:
                run.stage("editing", run.edit)
            finally:
                stopped.set()
                tools.result()
        run.stage("delivery", lambda: run.run_python("finish"))
        replay_audit.audit("jobs/room/work/scene.glb", "jobs/rebuild/work/scene.glb")
        result = final_metrics.evaluate(draft, data=room.parents[1] / "inputs", name=room.name)
        atomic_json("measurement.json", result)
    if (draft / "jobs/planner").exists() or len(read(draft / "measurement.json")["frames"]) != 20:
        raise ValueError("Unexpected planner or evaluation split")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("room", choices=ARMS)
    parser.add_argument("action", choices=("prepare", "execute"))
    args = parser.parse_args()
    root = Path(os.environ["CONTROL_ROOT"])
    room = root / args.room
    source = v9_assets.draft_source(root.parent, room.name)
    if args.action == "prepare":
        prepare(room, source)
    else:
        with ExitStack() as stack:
            v9_assets.exclusive(root.parent, stack)
            execute(room, source)


if __name__ == "__main__":
    main()
