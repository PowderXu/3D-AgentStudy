"""Check GAMES without submitting a prompt. The native CUDA check requires both study locks."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time

WEIGHTS = "9af72e30189aeff1e8c4cbdc7e7ff827cc643c50c9dd8f10dfab4f05981b1cfe"
PRESET = "56e6f25920ec55a4a04460665a15e5f162114121d427b93ec4c394b12d96ccf3"
INITIAL_RENDER_DEVICE = "CPU"
ORIGINAL_GRAPH = "8ddfc6568e5df636cbc159f1de245348ac1128d5433a1a0a9618df75a1d22de8"
RECOVERY_GRAPH = "78d370c9b490e8378f20bffb26923132124a520e64960c1e901936697f7aacd7"
GRAPH_PATH = "src/scene_parsing/build_scene_graph.py"
LAUNCHER = "973255607a1d4f231afda42922ac3ba5be10070c7b4096f98fc84c35b9431ebe"
NATIVE_CHECK = "455ffc5b5c1795ba643ef7f1f38c5c9fe97956654bd0177af7af29fd39da5636"
WORKER_CONFIG = "16d6ebf82203ceb2bae658a85160330afdd8e06b9f8b880b396fd6343bcd7ee3"
# GAMES 384c299b after games_subscription.diff and games_receipts.py.
ROUTES = {
    "agent": "ae13759e9aa507018b68186c794b825b49222a6f42c0de3cee628ac21ef178d6",
    "agent.run_codex_session": "aa843691c5e812ac7f0e658647800fd8f3867aedea9b31563844616e67281df4",
    "agent.run_visual_session": "b8f0ccea4864e7e06f4008aa6f1fc9b5f0ac621564d494332e522492fb088c36",
    "agent.study": "5c29ffb227625199676d74dbb2e76d5f67b830de1079072e6a13ee7e8fc3e2f7",
}
STUDY = Path("/opt/dlami/nvme/3dhome-research-1220/study-store/rev2")
# One registered camera package is enough for this isolation test.
CAMERA = "0a0d7e3f5f983150ce573ddf1d3bbc1b402f1d48857663673f7a0e75f13a51bf"
HOME = Path("/home/ubuntu")
TOOLS = HOME / "3dhome-native-tools"
CODEX = HOME / ".codex/packages/standalone/releases/0.174.0-x86_64-unknown-linux-musl"

# Upstream also replays model-edited Python outside the original CLI turn.
# Establish /work as the writable root before restoring the caller's directory.
REPLAY = """#!/bin/bash
set -eu
original=$PWD
cd /work
export CODEX_HOME="$(mktemp -d)"
# Editor tools already inherit the Codex sandbox. A second invocation cannot
# open its private socket directory. Check both restrictions before reusing it.
if [[ "${CODEX_SANDBOX_NETWORK_DISABLED:-}" == 1 ]]; then
    /usr/bin/python3 -I - <<'PY'
import os, socket
if os.access("/account", os.X_OK):
    raise SystemExit("Editor replay can access the account")
try:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
except PermissionError:
    pass
else:
    raise SystemExit("Editor replay has network access")
PY
    cd "$original"
    exec /blender/blender --offline-mode "$@"
fi
exec /home/ubuntu/3dhome-native-tools/bin/codex sandbox \\
    -c 'default_permissions="trial"' \\
    -c 'permissions.trial={extends=":workspace",network={enabled=false},filesystem={"/account"="deny"}}' \\
    -- /bin/bash --norc -ec 'cd "$1" && shift && exec /blender/blender --offline-mode "$@"' _ "$original" "$@"
"""


def checked(path, expected):
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected file: {path}")
    return path


def weight_mounts(study):
    """Mount the previously hashed files individually. The service checks names and sizes."""
    base = study / "comparisons/external-models/games-384c299b"
    manifest = checked(base / "weights.json", WEIGHTS)
    legacy = Path("/opt/dlami/nvme/3dhome-native-office-ubuntu/weights")
    roots = (base / "model_cpt", study.parent / "sam3/weights", legacy / "dinov3",
             legacy / "hub/models--microsoft--TRELLIS.2-4B/blobs",
             legacy / "hub/models--microsoft--TRELLIS-image-large/blobs")
    mounts, sizes = [], {}
    for group in json.loads(manifest.read_text()):
        for item in group["files"]:
            name = Path(group["directory"]) / item.get("target", item["path"])
            if name.is_absolute() or ".." in name.parts or str(name) in sizes:
                raise ValueError(f"Invalid weight target: {name}")
            source = (base / "model_cpt" / name).resolve(strict=True)
            if not any(source.is_relative_to(root) for root in roots):
                raise ValueError(f"Unregistered weight location: {name}")
            if not source.is_file() or source.stat().st_size != item["bytes"]:
                raise ValueError(f"Invalid weight: {name}")
            mounts.append(f"{source}:/games/model_cpt/{name}")
            sizes[str(name)] = item["bytes"]
    if len(mounts) != 34:
        raise ValueError("Unexpected package size")
    return mounts, sizes


def camera_files(scene):
    info = json.loads(checked(scene.with_suffix(".json"), CAMERA).read_text())
    files = {
        "train_test_lists.json": info["split"],
        "nerfstudio/transforms_undistorted.json": info["transforms"],
    }
    files.update({f"resized_undistorted_images/{name}": sha for name, sha in info["photos"].items()})
    return files


def launch(study, scratch, *, login, locks=None, require_ready=False, capture=None, remaining=None,
           offline_rebuild=False):
    if offline_rebuild and (login or capture != "capture-01" or not remaining):
        raise ValueError("Offline rebuild requires the timed ARKit checkpoint without login")
    if login and locks is not None:
        raise ValueError("Never mount login state for the GPU check")
    full = capture is not None
    if remaining is not None and (not full or not 0 < remaining <= 7500):
        raise ValueError("Invalid GAMES continuation budget")
    if full:
        from pi3x_run import INFERENCE_CAPTURES
        if locks is None or capture not in INFERENCE_CAPTURES or study != STUDY:
            raise ValueError("A full run needs the registered capture and both study locks")
    build = study / "comparisons/games-build-384c299b"
    app = build / "adapted"
    work = scratch / "work"
    account = scratch / "account"
    for folder in (work, work / "home", account):
        folder.mkdir()
    if remaining is not None:
        (scratch / "results").rename(work / "results")
    launcher = checked(study / "method/benchmark/external/codex", LAUNCHER)
    cli = scratch / "codex"
    shutil.copyfile(launcher, cli)
    cli.chmod(0o700)
    mounts = [
        f"{cli}:/tools/codex", f"{CODEX}:{HOME}/.codex/packages/standalone/current",
        str(TOOLS / "bin"),
    ]
    if login or (full and not offline_rebuild):
        auth = HOME / ".codex/auth.json"
        if auth.is_symlink() or not auth.is_file():
            raise ValueError("Expected a local login")
        mounts.append(f"{auth}:/account/auth.json")
    if login:
        command = ["/bin/bash", "-eo", "pipefail", "-c",
                   "codex login status 2>&1 | grep -Fx 'Logged in using ChatGPT'"]
    else:
        preset = checked(study / "comparisons/external-presets-v3/games-high.json", PRESET)
        (account / "marker").write_text("test")
        replay = scratch / "blender"
        replay.write_text(REPLAY)
        replay.chmod(0o700)
        receipt = checked(Path(__file__).with_name("games_receipts.py").resolve(), ROUTES["agent.study"])
        mounts.extend([
            f"{replay}:/tools/blender", f"{receipt}:/games/src/agent/study.py",
            f"{receipt}:/games/.envs/games/lib/python3.12/site-packages/agent/study.py",
            str(build / "python"), f"{app}/.envs/games:/games/.envs/games",
            f"{preset}:/games/games.json", f"{app}/src:/games/src", f"{app}/module:/games/module",
            f"{TOOLS}/blender-5.1.2:/blender", f"{TOOLS}/ubuntu-libs/usr/lib/x86_64-linux-gnu:/libs",
            f"{Path(__file__).resolve()}:/tools/check.py",
        ])
        if full:
            cloud = study / "comparisons/pi3x-bb1deea4/inference" / capture / "output/cloud" / capture
            if not (app / ".envs/games/.games-native-ready").is_file():
                raise ValueError("Run the registered CUDA check first")
            checked(app / "src/run.py", "7fc6a8b67f045b697c56d591ca9b0d0b35b1f1b0f942bb35f242fe6bf569a25d")
            if (scratch / "adapter").exists():
                graph = checked(scratch / "adapter" / GRAPH_PATH, RECOVERY_GRAPH)
                mounts.append(f"{graph}:/games/{GRAPH_PATH}")
            mounts.append(f"{cloud}:/input/{capture}")
            if offline_rebuild:
                script = Path(__file__).resolve().with_name("games_rebuild.py")
                mounts.append(f"{script}:/tools/games_rebuild.py")
                command = ["python", "-B", "-c", "from games_rebuild import rebuild; rebuild()"]
            else:
                weights, _ = weight_mounts(study)
                mounts.extend([*weights, "/run/systemd/resolve/stub-resolv.conf"])
                command = ["python", "-B", "-c", "from check import full_room; full_room()", capture]
        elif locks is None:
            scene = study / "comparisons/projected-rgb-1e0f9dd7/games/capture-01"
            weights, sizes = weight_mounts(study)
            expected = dict(camera=camera_files(scene), weights=sizes)
            (scratch / "expected.json").write_text(json.dumps(expected))
            mounts.extend([f"{scene}/dslr:/input/dslr", f"{scratch}/expected.json:/tools/expected.json", *weights])
            command = ["python", "-B", "-c", f"from check import probe; probe({require_ready!r})"]
        else:
            script = checked(app / "docker/check.py", NATIVE_CHECK)
            mounts.append(f"{script}:/games/docker/check.py")
            command = ["python", "-B", "-c", "from check import native_probe; native_probe()"]

    # systemd splits BindReadOnlyPaths at whitespace and expands unit specifiers.
    if any(not re.fullmatch(r"/[\w./+-]+(?::/[\w./+-]+)?", mount) for mount in mounts):
        raise ValueError("Unsafe bind path")
    options = [
        "--quiet", "--wait", "--pipe", "--collect", "--service-type=exec", "--uid=ubuntu", "--gid=ubuntu",
        "WorkingDirectory=/work", "UMask=0077", "PrivateTmp=yes",
        "PrivateIPC=yes", "NoNewPrivileges=yes", "CapabilityBoundingSet=",
        "ProtectHome=tmpfs", "ProtectSystem=strict", "ProtectProc=invisible",
        "TemporaryFileSystem=/opt/dlami/nvme:ro /var/lib:ro /var/log:ro /run:ro /games:ro /input:ro /tools:ro",
        "InaccessiblePaths=-/usr/local/lib/3dhome-run-ops -/usr/local/lib/3dhome-product-search",
        f"BindPaths={work}:/work {account}:/account",
        "ReadWritePaths=/work /account", "BindReadOnlyPaths=" + " ".join(mounts),
    ]
    if full:
        if offline_rebuild:
            options.extend(["PrivateNetwork=yes", "PrivateDevices=yes"])
        if remaining is not None:
            # The continuation's copy and integrity check are inside the measured interval.
            start = json.loads((scratch / "dispatch.json").read_text())["start"]
            elapsed = time.time() - start
            if elapsed < 0 or elapsed + 1 > remaining:
                raise ValueError("No verified GAMES time left after staging")
            remaining = int(remaining - elapsed)
        options.extend(["MemoryMax=48G", f"RuntimeMaxSec={remaining or 7500}", "--unit=home-games-" + capture,
                        "IPAddressDeny=169.254.169.254/32 fd00:ec2::254/128"])
    else:
        options.extend(["PrivateNetwork=yes", "RuntimeMaxSec=300"])
    if locks is None:
        options.extend(["PrivateDevices=yes", "MemoryMax=3G", "CPUQuota=35%",
                        "CPUSchedulingPolicy=idle", "IOSchedulingClass=idle"])
    elif not full:
        options.extend(["MemoryMax=8G", "--unit=home-games-native-check"])
    args = [opt if opt.startswith("--") else "--property=" + opt for opt in options]
    result = subprocess.run([
        "sudo", "-n", "/usr/bin/systemd-run", *args, "/usr/bin/env", "-i",
        "HOME=/work/home", "USER=ubuntu", "LANG=C.UTF-8", "CODEX_HOME=/account",
        "PATH=/tools:/games/.envs/games/bin:/blender:/usr/bin:/bin", "PYTHONPATH=/tools",
        "LD_LIBRARY_PATH=/libs", "PYTHONDONTWRITEBYTECODE=1", "XDG_CACHE_HOME=/work/cache",
        "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1",
        *command,
    ], stdin=locks[0] if locks else None, stdout=locks[1] if locks else None)
    if full:
        return result.returncode
    if result.returncode:
        stage = "Subscription" if login else "Sandbox"
        raise RuntimeError(f"{stage} preflight exited {result.returncode}")
    if (account / "starts").exists():
        raise RuntimeError("Unexpected model start during offline check")


def readonly_files(root):
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"Unexpected input: {path}")
        if path.is_file():
            if not os.statvfs(path).f_flag & os.ST_RDONLY:
                raise ValueError(f"Writable mount: {path}")
            files[str(path.relative_to(root))] = path.stat().st_size
    return files


def verify_routes(package):
    from importlib import import_module

    for module, sha in ROUTES.items():
        path = Path(import_module(module).__file__)
        if path.parent != Path(package):
            raise ValueError(f"Unexpected import for {module}: {path}")
        checked(path, sha)


def hold_locks():
    # Keep the same lock descriptions open in the service if the supervisor disconnects.
    for fd in (0, 1):
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RuntimeError("Missing native check lock")
        os.dup2(fd, fd + 3)
        fcntl.flock(fd + 3, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.dup2(2, 1)


def room_stages(workspace):
    """The native CLI requires a specific stage and step when using --resume."""
    if not workspace.exists():
        return [["full"]]
    if (workspace / "scene_initialization/manifest.json").exists():
        if not (workspace / ".background-work/job.json").is_file():
            raise ValueError("Missing interrupted background job")
        stages = [["scene_refinement", "--refine", step]
                  for step in ("background", "objects", "completion", "contacts", "appearance")]
        stages[0].append("--resume")
        return stages
    return [["scene_parsing", "--resume"], ["scene_initialization"], ["scene_refinement", "--refine", "all"]]


def full_room():
    """Run the registered stages inside the same private modeling workspace."""
    hold_locks()
    scene = Path("/input") / sys.argv[1]
    if list(Path("/input").iterdir()) != [scene] or not Path("/dev/nvidia0").exists():
        raise ValueError("Expected one scene and the exclusive GPU")
    readonly_files(scene)
    os.chdir("/games/src")
    verify_routes("/games/src/agent")
    worker_paths(True)
    from agent.study import require_subscription
    require_subscription("codex", os.environ)
    os.chdir("/games")
    command = [sys.executable, "-B", "-u", "src/run.py", "run", str(scene),
               "--config", "/games/games.json", "--output-root", "/work/results", "--jobs", "1",
               "--model", "gpt-6.3-astra", "--codex-bin", "/tools/codex", "--render-device", INITIAL_RENDER_DEVICE,
               "--blender", "/tools/blender"]
    for stage in room_stages(Path("/work/results") / scene.name):
        code = subprocess.call(command + ["--stage", *stage])
        if code:
            raise SystemExit(code)


def native_probe():
    """Credential-free upstream GPU smoke test."""
    hold_locks()
    if Path("/account/auth.json").exists() or not Path("/account/marker").is_file():
        raise RuntimeError("Expected a dummy account")
    if not Path("/dev/nvidia0").exists() or any(Path("/input").iterdir()):
        raise RuntimeError("Expected an isolated GPU with no scan inputs")
    script = checked(Path("/games/docker/check.py"), NATIVE_CHECK)
    checked(Path("/games/src/utils/load_model_config.py"), WORKER_CONFIG)
    from utils import load_model_config

    installed = Path(sys.prefix) / "lib/python3.12/site-packages/utils/load_model_config.py"
    if Path(load_model_config.__file__) != installed:
        raise ValueError("Unexpected installed GAMES worker loader")
    checked(installed, WORKER_CONFIG)
    # docker/check.py only tests the appearance backend. Check both native consumers.
    from scene_refinement.refine_scene_appearance import AppearanceRefiner

    preset = json.loads(Path("/games/games.json").read_text())
    AppearanceRefiner(Path("/work"), "/tools/blender", preset["appearance_refinement"])
    check = (
        "import bpy, runpy\n"
        "module = runpy.run_path('/games/src/scene_initialization/assemble_initial_scene.py')\n"
        f"module['configure_render_device'](bpy.context.scene, {INITIAL_RENDER_DEVICE!r})"
    )
    subprocess.run(["/tools/blender", "--background", "--factory-startup", "--python-exit-code", "1",
                    "--python-expr", check], cwd="/work", check=True)
    env = dict(os.environ, PATH=str(TOOLS / "bin") + ":" + os.environ["PATH"])
    subprocess.run([sys.executable, "-B", script, "--single-env"], cwd="/games", env=env, check=True)


def check_native(study, ledger):
    """Follow native/setup.sh's last two steps without reinstalling the checked packages."""
    import batch

    formal = study / "formal"
    if ledger != study / "ledgers/verified-current.json":
        raise ValueError("Use the current verified study ledger")
    app = study / "comparisons/games-build-384c299b/adapted"
    marker = app / ".envs/games/.games-native-ready"
    if marker.parent.resolve(strict=True) != marker.parent or marker.is_symlink() or marker.exists():
        raise ValueError("Preserve the existing installation and readiness record")
    with (formal / "queue.lock").open("r") as queue, (formal / "measurement.lock").open("r") as measure:
        for stream in (queue, measure):
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget = batch.check_budget(ledger)
        batch.resources()
        with tempfile.TemporaryDirectory(dir=study / "comparisons") as temp:
            launch(study, Path(temp), login=False, locks=(queue, measure))
        if batch.check_budget(ledger) != budget:
            raise ValueError("Ledger changed during GPU check")
        marker.touch(exist_ok=False)
        print("Upstream single-environment check passed", NATIVE_CHECK, budget)


def worker_paths(require_ready):
    """Resolve the official CLI defaults in the mounted tree before spending on any room."""
    from scene_parsing.build_scene_graph import SOURCE_DIGEST, source_digest
    from scene_parsing.parse_scene import add_arguments
    from scene_parsing.segment_instances import BoxerInstanceSegmenter
    from utils.load_model_config import load_model_config, spatiallm_environment

    checked(Path("utils/load_model_config.py"), WORKER_CONFIG)
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(["/input", "--config", "/games/games.json"])
    workers = ("spatial_python", "orientation_python", "dinov3_python", "trellis_python")
    paths = ("orientation_source", "orientation_checkpoint", "dinov3_checkpoint",
             "trellis_source", "trellis_checkpoint")
    for key in (*workers, *paths):
        setattr(args, key, None)
    load_model_config(args)
    if args.model != "gpt-6.3-astra" or args.layout is not None:
        raise ValueError("Unexpected parser model or layout")
    BoxerInstanceSegmenter(boxer_python=args.boxer_python, boxer_checkpoints=args.boxer_checkpoints,
                           sam3_root=args.sam3_root, sam3_checkpoint=args.sam3_checkpoint,
                           sam3_python=args.sam3_python)
    if source_digest(args.spatial_source) != SOURCE_DIGEST:
        raise ValueError("Wrong SpatialLM source revision")
    for key in (*paths, "weights"):
        if not getattr(args, key).exists():
            raise FileNotFoundError(key)
    shared = Path(sys.executable)
    if not spatiallm_environment(shared):
        raise ValueError("Missing SpatialLM compatibility packages")
    different = [name for name in workers if getattr(args, name) != shared]
    if not (Path(sys.prefix) / ".games-native-ready").is_file():
        if require_ready:
            raise RuntimeError("Missing native marker in the active Python environment")
        print("Pending upstream GPU check. Worker paths outside shared environment:", different)
        return
    if different:
        raise ValueError(f"Unexpected worker interpreters after native setup: {different}")
    print("All four worker paths use the checked native interpreter", shared)


def sandbox(profile, command):
    subprocess.run([
        TOOLS / "bin/codex", "sandbox", "-c", 'default_permissions="trial"',
        "-c", 'permissions.trial={extends=":' + profile + '",filesystem={"/account"="deny"}}',
        "--", "/bin/bash", "--norc", "-eu", "-c",
        'if cat /account/marker >/dev/null 2>&1; then exit 77; fi\n'
        'cat /input/dslr/train_test_lists.json >/dev/null\n' + command,
    ], check=True)


def probe(require_ready=False):
    """Inside the no-credentials service. Check the exact read-only files and a nested tool."""
    if any(Path(p).exists() for p in ("/dev/nvidia0", "/account/auth.json", "/home/ubuntu/.aws")):
        raise ValueError("Unexpected device or credentials")
    if list(Path("/input").iterdir()) != [Path("/input/dslr")]:
        raise ValueError("Unexpected capture inputs")
    dslr = Path("/input/dslr")
    expected = json.loads(Path("/tools/expected.json").read_text())
    if readonly_files(dslr).keys() != expected["camera"].keys():
        raise ValueError("Unexpected DSLR files")
    for name, sha in expected["camera"].items():
        checked(dslr / name, sha)
    split = json.loads((dslr / "train_test_lists.json").read_text())
    transforms = json.loads((dslr / "nerfstudio/transforms_undistorted.json").read_text())
    frames = [row["file_path"] for row in transforms["frames"]]
    if split["test"] or transforms["test_frames"] or split["train"] != frames or len(frames) != 56:
        raise ValueError("Expected only the registered modeling views")
    if readonly_files(Path("/games/model_cpt")) != expected["weights"]:
        raise ValueError("Missing read-only model mounts")
    if Path("/account/marker").read_text() != "test":
        raise ValueError("Missing account isolation test marker")
    print("56 training views, 34 mounted files, no GPU or account credentials", flush=True)
    # run.py searches src first. Child programs outside src can use the installed package.
    for cwd, package in (("/games/src", "/games/src/agent"),
                         ("/games", "/games/.envs/games/lib/python3.12/site-packages/agent")):
        subprocess.run(["python", "-B", "-c",
                        "import sys, check; check.verify_routes(sys.argv[1])", package],
                       cwd=cwd, check=True)
    subprocess.run(["python", "/games/src/run.py", "run", "--help"], cwd="/games",
                   stdout=subprocess.DEVNULL, check=True)
    subprocess.run(["python", "-B", "-c", f"from check import worker_paths; worker_paths({require_ready!r})"],
                   cwd="/games/src", check=True)
    # Match the direct Blender --python replay, independently of the CLI editor policy.
    script = Path("/work/Room.py")
    script.write_text("""import bpy, socket
from pathlib import Path
for mode in ("r", "a"):
    try:
        with open("/account/marker", mode):
            raise RuntimeError("Replay can access the private account directory")
    except (PermissionError, FileNotFoundError):
        pass
try:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
except PermissionError:
    pass
else:
    raise RuntimeError("Replay network access enabled")
Path("/work/replayed").write_text(bpy.app.version_string)
""")
    subprocess.run(["/tools/blender", "-b", "-t", "1", "--factory-startup",
                    "--python-exit-code", "1", "--python", script], cwd="/games", check=True)
    print("Restricted direct replay", Path("/work/replayed").read_text())
    Path("/work/replayed").unlink()
    sandbox("workspace", '/tools/blender -b -t 1 --factory-startup --python-exit-code 1 --python /work/Room.py')
    print("Restricted nested editor replay", Path("/work/replayed").read_text())
    sandbox("workspace", 'echo passed > /work/result')
    sandbox("read-only", 'if (echo changed > /work/result) 2>/dev/null; then exit 78; fi')
    if Path("/work/result").read_text() != "passed\n":
        raise ValueError("Unexpected result after editor and reviewer permissions checks")
    print("Both module paths verified. Editor write passed. Reviewer write denied.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("--check-native", metavar="LEDGER", type=Path,
                        help="Require exclusive locks, run the upstream CUDA check and mark readiness")
    args = parser.parse_args()
    study = args.study.resolve(strict=True)
    if study != STUDY or not Path(__file__).resolve().is_relative_to(study / "comparisons"):
        raise ValueError("Run from the registered study volume")
    if args.check_native:
        check_native(study, args.check_native)
    for login in (True, False):
        with tempfile.TemporaryDirectory(dir=study / "comparisons") as temp:
            launch(study, Path(temp), login=login, require_ready=bool(args.check_native))
