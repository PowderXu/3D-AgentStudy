"""Execute the pinned AHa-3D agent with a single isolated metric reference bundle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

STUDY = Path("/opt/dlami/nvme/3dhome-research-1220/study-store/rev2")
INSTALL = STUDY / "comparisons/aha-trio-01"
RECEIPTS = {
    "arkit-42444953": "d5c9d36079c3ed56f4b12862e68381cf3f2aca2617bf36b59d61761366e6043e",
    "mushroom-honka": "2f8680c10971b08835ae42920327412cb52def9c3ea3d92c16b32a21787b9a5a",
    "replica-room1": "a50d6170ea897da64c6fc6f71875f905901b67346dfc45f7a04bdca785aeeedb",
}


def configure(work, preset):
    config = json.loads(preset.read_text())
    config["name"] = "registered_room"
    config["runtime"] = "/work/runtime.json"
    config["out"] = "/work/run"
    config["input"].update(frames="/input/observations.json", cameras="/input/cameras.json",
                           pi3x="/input", reference="/input/reference_samples.npz")
    # Use the upstream single-agent coverage option, retaining shell and appearance stages.
    config["geometry"].update(coverage_mode="agent", parallel_workers=1, workbench_device="cpu")
    for role in (config["geometry"], config["geometry"]["shell_stage"], config["appearance"]):
        if role["model"] != "gpt-6.3-astra" or not role["enabled"]:
            raise ValueError("Unexpected AHa role")
    runtime = dict(schema_version=1, python="/env/bin/python", blender="/tools/blender",
                   gpu=0, threads=2, sam3=dict(python="/sam/bin/python", checkpoint="/sam3.pt"))
    (work / "runtime.json").write_text(json.dumps(runtime))
    (work / "run.json").write_text(json.dumps(config))


def inside(run, review):
    command = [sys.executable, "-B", "-m", "aha3d", "--root", "/aha", "run", "--config",
               "/work/run.json", "--stage", "appearance" if review else "all"]
    if run:
        from games_preflight import hold_locks, readonly_files
        hold_locks()
        if not Path("/dev/nvidia0").exists() or not readonly_files(Path("/input")):
            raise ValueError("Expected the exclusive GPU and a read-only clip")
        if review:
            if Path("/account/auth.json").exists() or not Path("/work/run/appearance/author.json").is_file():
                raise ValueError("Expected offline review of a completed authoring session")
            raise SystemExit(subprocess.call(command))
        status = subprocess.run(["codex", "login", "status"], capture_output=True, text=True, check=True)
        if "Logged in using ChatGPT" not in (status.stdout + status.stderr).splitlines():
            raise ValueError("No active subscription")
        raise SystemExit(subprocess.call(command))

    from aha3d.engine.decision import Thread
    from aha3d.video_input.fixed_inputs import load_inputs
    from aha3d.reference_inputs import load_reference_bundle
    if any(Path(p).exists() for p in ("/dev/nvidia0", "/account/auth.json", STUDY / "inputs")):
        raise RuntimeError("Expected an offline camera and transport check")
    with open("/work/compiled.txt", "w") as f:
        subprocess.run(command + ["--dry-run"], check=True, stdout=f)
    data = load_inputs(Path("/input/observations.json"), Path("/input/cameras.json"))
    ref = load_reference_bundle(Path("/input"))
    if ref.frame_indices.tolist() != [f["source_frame"] for f in data.frames]:
        raise ValueError("Unexpected observations")
    print("Validated AHa config and frames", len(ref.frame_indices), flush=True)
    stage = Path("/work/run/geometry")
    stage.mkdir(parents=True, exist_ok=True)
    for local in (False, True):
        thread = Thread(stage / ("editor" if local else "review"),
                        model="gpt-6.3-astra", transport="app-server")
        if local:
            thread.enable_local_tools("/aha", "Use local tools only")
        try:
            thread.session()
            print("Started empty thread", thread.sandbox, flush=True)
            # Use the exact app-server permission profile with dummy account data.
            flags = thread.config()
            settings = [arg for i, arg in enumerate(flags) if i and flags[i - 1] == "-c"]
            check = """import os, sys
from pathlib import Path
assert not os.access('/account/marker', os.R_OK)
assert not os.access('/aha/src', os.W_OK)
target = Path('/work/run/geometry/test.py')
assert os.access(target.parent, os.W_OK) == (sys.argv[1] == 'workspace-write')
if sys.argv[1] == 'workspace-write':
    target.write_text('pass')
    assert target.read_text() == 'pass'
"""
            subprocess.run(["/home/ubuntu/3dhome-native-tools/bin/codex", "sandbox",
                            *(flag for setting in settings for flag in ("-c", setting)),
                            "--", sys.executable, "-B", "-c", check, thread.sandbox],
                           check=True, cwd=thread.workdir)
        finally:
            thread.close()
    if Path("/account/starts").exists():
        raise ValueError("Unexpected model turn")
    subprocess.run(["/sam/bin/python", "-B", "-c", "import sam3;print('SAM3 imported')"], check=True)
    # Blender imports successfully even when its image backend is unavailable.
    from aha3d import workbench_runtime
    from PIL import Image

    script = """import bpy, os
assert not os.access('/account/marker', os.R_OK)
scene = bpy.context.scene
scene.render.engine = 'BLENDER_WORKBENCH'
scene.render.resolution_x = scene.render.resolution_y = 128
scene.render.resolution_percentage = 100
scene.render.filepath = '/work/preview.png'
bpy.ops.render.render(write_still=True)
"""
    command = ["/tools/blender", "-b", "--factory-startup", "--python-exit-code", "1", "--python-expr", script]
    settings = json.loads(Path("/work/run.json").read_text())["geometry"]
    workbench_runtime.run(settings, command, Path("/work/preview.log"), env=os.environ)
    with Image.open("/work/preview.png") as preview:
        low, high = preview.convert("L").getextrema()
        if preview.size != (128, 128) or low == high:
            raise ValueError("Missing Workbench cube")
    print("Verified Workbench render", flush=True)


def launch(room, job, locks=None, review=None):
    import games_preflight as native

    work, account = job / "work", job / "account"
    for folder in (work, work / "home", account):
        folder.mkdir()
    (account / "marker").write_text("test")
    launcher = native.checked(STUDY / "method/benchmark/external/codex", native.LAUNCHER)
    preset = native.checked(STUDY / "comparisons/external-presets-v1/aha3d-high.json",
                            "19e080918b593bf992881e6a448a6a7d94fb8bab882888ca9c0114d4e71b9ad9")
    configure(work, preset)
    replay = job / "blender"
    # direct_joint_blender selects GPU Cycles solely from this variable. Only
    # Blender lacks device nodes. Keep the broker and SAM 3 on the reserved card.
    replay.write_text("#!/bin/bash\nexport CUDA_VISIBLE_DEVICES=''\n" + native.REPLAY.split("\n", 1)[1])
    replay.chmod(0o700)
    wrapper = job / "codex"
    wrapper.write_bytes(launcher.read_bytes())
    wrapper.chmod(0o700)
    source = STUDY / "comparisons/aha-adapt-04/aha"
    native.checked(source / "src/aha3d/engine/decision.py",
                   "4bb02e8d87fa4c1e843c0309198cdb7e3c500433597ef233da7673952e553305")
    native.checked(source / "src/aha3d/video_input/direct_joint_blender.py",
                   "991e03998574f146b9c9272438889e29e08dea30fa0cef6371d81a174583da4c")
    display = STUDY / "comparisons/aha-x11-1220"
    x = display / "root/usr"
    sam = STUDY.parent / "sam3"
    tools = native.TOOLS
    binds = [
        f"{source}:/aha", f"{job}/codex:/tools/codex", f"{job}/blender:/tools/blender",
        f"{INSTALL}/env:/env", f"{INSTALL}/{room}/bundle:/input",
        f"{sam}/env:/sam", f"{sam}/weights/sam3.pt:/sam3.pt",
        f"{tools}/blender-5.1.2:/blender", f"{tools}/ubuntu-libs/usr/lib/x86_64-linux-gnu:/libs",
        f"{x}/lib/x86_64-linux-gnu:/xlibs", f"{x}/bin/Xvfb:/tools/Xvfb", f"{x}/bin/xkbcomp:/usr/bin/xkbcomp",
        f"{display}/mesa/root/usr:/mesa",
        str(tools / "bin"), f"{native.CODEX}:{native.HOME}/.codex/packages/standalone/current",
        f"{Path(__file__).resolve()}:/tools/aha_run.py", f"{Path(native.__file__).resolve()}:/tools/games_preflight.py",
    ]
    properties = [
        "WorkingDirectory=/work", "UMask=0077", "PrivateTmp=yes", "PrivateIPC=yes",
        "NoNewPrivileges=yes", "CapabilityBoundingSet=", "ProtectHome=tmpfs", "ProtectSystem=strict",
        "ProtectProc=invisible", "TemporaryFileSystem=/opt/dlami/nvme:ro /var/lib:ro /var/log:ro /run:ro /tools:ro",
        "InaccessiblePaths=-/usr/local/lib/3dhome-run-ops -/usr/local/lib/3dhome-product-search",
        f"BindPaths={work}:/work {account}:/account", "ReadWritePaths=/work /account",
    ]
    if review:
        if not locks:
            raise ValueError("Review needs both study locks")
        remaining = restore_review(job, room, review)
        properties.extend(["PrivateNetwork=yes", "MemoryMax=48G", f"RuntimeMaxSec={remaining}"])
    elif locks:
        auth = native.HOME / ".codex/auth.json"
        if auth.is_symlink() or not auth.is_file():
            raise ValueError("Expected existing CLI login")
        binds.extend([f"{auth}:/account/auth.json", "/run/systemd/resolve/stub-resolv.conf"])
        properties.extend(["MemoryMax=48G", "RuntimeMaxSec=7500",
                           "IPAddressDeny=169.254.169.254/32 fd00:ec2::254/128"])
    else:
        properties.extend(["PrivateNetwork=yes", "PrivateDevices=yes", "RuntimeMaxSec=600",
                           "CPUQuota=45%", "Nice=18", "MemoryMax=5G"])
    args = [
        "sudo", "-n", "/usr/bin/systemd-run", "--quiet", "--wait", "--pipe", "--collect",
        "--service-type=exec", "--uid=ubuntu", "--gid=ubuntu", "--unit=home-aha-" + room,
        *("--property=" + value for value in properties), "--property=BindReadOnlyPaths=" + " ".join(binds),
        "/usr/bin/env", "-i", "HOME=/work/home", "USER=ubuntu", "LANG=C.UTF-8", "CODEX_HOME=/account",
        "PATH=/tools:/env/bin:/usr/bin:/bin", "PYTHONPATH=/aha/src:/tools", "AHA3D_ROOT=/aha",
        "LD_LIBRARY_PATH=/libs:/xlibs:/mesa/lib/x86_64-linux-gnu",
        "__EGL_VENDOR_LIBRARY_FILENAMES=/mesa/share/glvnd/egl_vendor.d/50_mesa.json",
        "PYTHONDONTWRITEBYTECODE=1", "XDG_CACHE_HOME=/work/cache",
        "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1",
        "/env/bin/python", "-B", "/tools/aha_run.py", room, *(["--run"] if locks else []),
    ]
    if review:
        args.extend(["--review", review])
    if not locks:
        return subprocess.call(args)
    with (job / "worker.log").open("x") as log:
        return subprocess.call(args, stdin=locks[0], stdout=locks[1], stderr=log)


def geometry_stage(work, records):
    """Follow fixed_pipeline's completed_G or valid partial handoff rule."""
    from checkpoint import digest

    for stage, stem in (("geometry", "geometry_result"), ("partial", "geometry_partial")):
        relative = f"run/geometry/{stem}.json"
        if relative not in records:
            continue
        path = work / relative
        if path.resolve() != path or digest(path) != records[relative]:
            raise ValueError("Changed AHa-3D handoff")
        record = json.loads(path.read_text())
        if stage == "geometry" and record.get("status") == "completed_G":
            return stage, relative
        if stage == "partial" and record.get("handoff", {}).get("integrity") == "valid":
            return stage, relative
        break
    raise ValueError("No verified AHa-3D handoff")


def restore_review(job, room, pin):
    """Reuse the original geometry and authored appearance without mounting the account."""
    from checkpoint import digest, file_index

    prior = STUDY / "comparisons/trio-aha" / room
    run = prior / "work/run"
    paths = list(run.rglob("*"))
    if run.resolve() != run or any(p.is_symlink() for p in paths):
        raise ValueError("Unexpected link in AHa checkpoint")
    files = file_index(run, paths)
    names = ("exit.json", "dispatch.json", "usage.json", "elapsed.json", "work/runtime.json", "work/run.json")
    index = {name: digest(prior / name) for name in names}
    index.update({"work/run/" + name: sha for name, sha in files.items()})
    if hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest() != pin:
        raise ValueError("AHa review snapshot changed")
    dispatch = json.loads((prior / "dispatch.json").read_text())
    result = json.loads((prior / "exit.json").read_text())
    handoff = json.loads((run / "geometry/geometry_result.json").read_text())
    if (dispatch["room"] != room or dispatch["inputs"] != RECEIPTS[room]
            or result["dispatch"] != index["dispatch.json"] or result["exit"] == 0
            or handoff["status"] != "completed_G" or not handoff.get("review_complete")
            or "appearance/materials_result.json" in files or "appearance/author.json" not in files):
        raise ValueError("No incomplete AHa appearance review")
    author = json.loads((run / "appearance/author.json").read_text())
    for stage in (handoff, author):
        path = Path(stage["scene"]).relative_to("/work/run")
        if ".." in path.parts or files[str(path)] != result["records"][str(Path("run") / path)]:
            raise ValueError("Changed AHa source scene")
    for name in ("run.json", "runtime.json"):
        if digest(job / "work" / name) != index["work/" + name]:
            raise ValueError("Different AHa configuration")
    copied = shutil.copytree(run, job / "work/run")
    if file_index(copied, copied.rglob("*")) != files:
        raise ValueError("Incomplete AHa review copy")
    start = json.loads((job / "dispatch.json").read_text())["start"]
    elapsed = json.loads((prior / "elapsed.json").read_text())["seconds"]
    remaining = int(7500 - elapsed - (time.time() - start))
    if not 0 < remaining < 7500:
        raise ValueError("No AHa review time left")
    return remaining


def outside(room, run, review=None):
    from checkpoint import digest, valid_index

    root = INSTALL / room
    receipt = root / "receipt.json"
    if digest(receipt) != RECEIPTS[room]:
        raise ValueError("AHa input receipt mismatch")
    files = json.loads(receipt.read_text())["files"]
    bundle = root / "bundle"
    if not valid_index(bundle, files) or {str(p.relative_to(bundle)) for p in bundle.rglob("*") if p.is_file()} != files.keys():
        raise ValueError("Unexpected modeling files")
    if not run:
        with tempfile.TemporaryDirectory(dir=INSTALL) as directory:
            raise SystemExit(launch(room, Path(directory)))
    import room_worker
    import games_preflight

    job = STUDY / "comparisons" / ("trio-aha-review" if review else "trio-aha") / room
    identity = dict(room=room, inputs=RECEIPTS[room], launcher=digest(__file__),
                    sandbox=digest(games_preflight.__file__), model="gpt-6.3-astra")
    if review:
        identity["review"] = review
    with room_worker.measured(STUDY, job, identity) as locks:
        code = launch(room, job, locks, review)
    work = job / "work"
    records = {}
    for relative in ("run.json", "runtime.json", "run/all_result.json", "run/appearance_result.json",
                     "run/geometry/geometry_result.json",
                     "run/geometry/geometry_partial.json", "run/appearance/materials_result.json"):
        path = work / relative
        if path.is_file() and path.resolve() == path:
            records[relative] = digest(path)
    # Upstream scene_file records only the size. Pin the contents at shutdown.
    for scene in (work / "run").rglob("*.blend"):
        if scene.is_file() and scene.resolve() == scene:
            records[str(scene.relative_to(work))] = digest(scene)
    room_worker.finish(job, code, per_turn=True, records=records)
    print(room, code, digest(job / "exit.json"), flush=True)
    if review and ((job / "account/starts").exists() or "run/appearance_result.json" not in records):
        raise RuntimeError("No verified offline AHa appearance result")
    status, _ = geometry_stage(work, records)
    print("Geometry handoff", status, flush=True)
    if code or "run/appearance/materials_result.json" not in records:
        raise RuntimeError("Review the AHa-3D stage records before reading a partial result")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("room", choices=RECEIPTS)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--review", help="SHA-256 of a stopped AHa run with frozen authored materials")
    opt = parser.parse_args()
    if opt.review is not None and (not opt.run or not opt.review):
        parser.error("--review requires --run and a nonempty snapshot pin")
    os.umask(0o077)
    if Path(__file__) == Path("/tools/aha_run.py"):
        inside(opt.run, opt.review)
    else:
        outside(opt.room, opt.run, opt.review)
