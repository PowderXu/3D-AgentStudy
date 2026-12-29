"""One isolated, offline TRELLIS.2 asset for the interrupted 45663149 reconstruction."""
from pathlib import Path
import subprocess
import time

import batch
from checkpoint import atomic_json, digest, valid_index
from finish import read, transfer
import lr_assets
import recovery_window

HERE = Path(__file__).resolve().parent
JOB = lr_assets.JOB
ARM = "supplement-sofa1"
OUTPUT = Path(ARM, "work/generated")
EXTERNAL = batch.ROOT / "benchmark/external"
RATE = 2.24208 / 3600


def original_usage(job=JOB):
    row = next(x for x in read(HERE / "interim.json")["attempts"] if x["name"] == job)
    data = read(HERE / "recovery-evidence.json")
    case = data["cases"][job]
    remote = sum(case.get("remote_checks_s", {}).values())
    transfers = [t for t in data["charges"]["shared_exports"] if job in t["jobs"]]
    elapsed = remote + sum(t["seconds"] for t in transfers) + case.get("local_seconds", 0) + case.get("additional_seconds", 0)
    host = remote + sum(t["seconds"] / len(t["jobs"]) for t in transfers)
    return row, elapsed, host


def scripts(seconds):
    """Use the registered isolation boundaries, without account mounts or a network."""
    if not valid_index(EXTERNAL, {
        "scope.sh": "4957378ecdddab1a596d2a7879b5cbef1775096be54096c88c7e803f93d187fb",
        "native.sh": "5ba7fbb2256da1c8e4093488210d38ec55ccb40bf9ab7f32173e3dbeb7d746f0",
    }):
        raise ValueError("Unexpected external launcher")
    scope = (EXTERNAL / "scope.sh").read_text()
    scope = scope[:scope.index("entry=")] + (
        'entry=/application/sofa.sh\nopts+=(-p PrivateNetwork=yes)\n'
    ) + scope[scope.index("# The scene validator"):]
    scope = scope.replace("RuntimeMaxSec=7500", f"RuntimeMaxSec={seconds}")
    launch = (EXTERNAL / "native.sh").read_text()
    # Retain the exact native runtime and local weight setup. No provider or login commands.
    launch = launch[:launch.index("export LR_AGENT_PROVIDER")] + launch[
        launch.index("weights=/work/cache/weights"):launch.index('py="$repo/.venv')
    ]
    launch += """exec "$LITEREALITY_TRELLIS_PYTHON" -B "$repo/src/litereality_agent/models/trellis/inference.py" \\
    -i /inputs/Sofa1.png -o /work/generated/Sofa1.glb \\
    --parallel 1 --seed 42 --decimation 50000 --texture-size 1024 --skip-rembg
"""
    return scope, launch


def stage(formal, dest, seconds, expected):
    repo = formal / "repo"
    index = formal / "external-source.json"
    if (digest(index) != read(formal / JOB / "staged.json")["source"]
            or not valid_index(repo, read(index)["files"])):
        raise ValueError("Changed external source tree")
    launcher = repo / "src/litereality_agent/models/trellis"
    if not valid_index(launcher, {"inference.py": expected["inference"], "service.py": expected["service"]}):
        raise ValueError("Changed TRELLIS backend")
    base = dest / ARM
    app = base / "application"
    app.mkdir(parents=True)
    (base / "work/home").mkdir(parents=True)
    (dest / OUTPUT).mkdir()
    (dest / "repo").symlink_to(repo, target_is_directory=True)
    (dest / "trellis.lock").symlink_to(formal / "trellis.lock")
    reference = formal / JOB / lr_assets.SCENE / "scene_init/obj_stage/reconstructed_objs/_refs/Sofa1.png"
    image = base / "inputs/Sofa1.png"
    transfer(reference, image)
    if digest(image) != expected["reference_1024_and_staged_sofa1"]:
        raise ValueError("Wrong inference input")
    scope, launch = scripts(seconds)
    (dest / "scope.sh").write_text(scope)
    (app / "sofa.sh").write_text(launch)
    return {str(p.relative_to(dest)): digest(p) for p in (image, dest / "scope.sh", app / "sofa.sh")}


def unit_idle():
    units = subprocess.check_output([
        "systemctl", "list-units", "--no-legend", "--plain", "--no-pager",
        "--state=activating,active,reloading,deactivating", f"research-lr-{ARM}-freeze.service",
    ], timeout=5)
    return not units.strip()


def wait_for_exit(deadline, idle=None):
    """Hold the scheduler locks through startup, inference and systemd shutdown."""
    idle = idle or unit_idle
    while time.monotonic() < deadline:
        try:
            if idle():
                return True
        except (OSError, subprocess.SubprocessError):
            pass
        time.sleep(3)
    return False


def recover(root, budget, after, reason, primary):
    """Called under the two primary locks. Output is one asset, never a scorable room."""
    formal = root / "formal"
    first, elapsed, host = original_usage()
    if primary.get(JOB) != first["failed"] or not unit_idle():
        raise ValueError("Wrong failure or active asset worker")
    base = root / "recovery" / JOB / "sofa"
    dest, number, spent, previous = recovery_window.next_round(base, first["dispatch"], after, reason)
    if previous is not None:
        raise ValueError("Inspect the retained candidate without regenerating it")
    remaining = min(7500 - elapsed - spent, 100 / RATE - host - spent, 86400 - time.time() % 86400)
    # Reserve both integrity checks and the systemd shutdown interval.
    seconds = int(remaining) - 240
    if seconds < 300:
        raise RuntimeError("Insufficient ledger headroom for offline inference")
    dest.mkdir(parents=True)
    start = time.monotonic()
    record = dict(dispatch=first["dispatch"], round=number, start=time.time(), protocol="v3",
                  reason=reason.strip() if reason else "recover only the missing Sofa1 output",
                  previous=after, primary=primary, budget=budget, job=JOB, limit_s=seconds,
                  worker=digest(__file__), inventory=digest(lr_assets.__file__), native_published=False)
    atomic_json(dest / "start.json", record)
    record.update(start_record=digest(dest / "start.json"), scored=False, phase="inventory")
    original = formal / JOB
    obj = original / lr_assets.SCENE / "scene_init/obj_stage"
    idle = True
    try:
        evidence = lr_assets.parent(original)
        before = lr_assets.inventory(obj, evidence)
        atomic_json(dest / "before.json", before)
        record["before"] = digest(dest / "before.json")
        record["files"] = stage(formal, dest, seconds, evidence)
        if time.monotonic() - start > 60 or batch.check_budget(root / "ledgers/verified-current.json") != budget:
            raise RuntimeError("Refresh the reservation before starting")
        record["phase"] = "generate"
        idle = False
        deadline = time.monotonic() + seconds + 120
        try:
            with (dest / "trellis.log").open("x") as log:
                rc = subprocess.run(["bash", "scope.sh", ARM, "freeze"], cwd=dest,
                                    stdout=log, stderr=subprocess.STDOUT).returncode
        finally:
            idle = wait_for_exit(deadline)
        record.update(launcher_exit=rc, log=digest(dest / "trellis.log"))
        if not idle:
            raise RuntimeError("Asset worker exit not confirmed")
        output = dest / OUTPUT
        candidate = output / "Sofa1.glb"
        if candidate.is_file() and not candidate.is_symlink():
            record["raw_output_sha256"] = digest(candidate)
        record["phase"] = "readback"
        after_run = lr_assets.inventory(obj, lr_assets.parent(original))
        record["generated"] = lr_assets.check_result(before, after_run, output)
        if not valid_index(dest, record["files"]) or record["generated"]["sha256"] != record["raw_output_sha256"]:
            raise ValueError("Changed supplemental input or output")
        record.update(phase="asset_ready", sha256=record["raw_output_sha256"])
    except BaseException as exc:
        record.update(failure=type(exc).__name__, error=str(exc)[:500])
        raise
    finally:
        duration = time.monotonic() - start
        total = elapsed + spent + duration
        estimate = (host + spent + duration) * RATE
        record["usage"] = dict(worker_exit_confirmed=idle, fit_and_evaluation_seconds=duration,
                               recovery_seconds=total, cumulative_seconds=first["seconds"] + total,
                               round_instance_estimate_usd=duration * RATE, recovery_instance_estimate_usd=estimate,
                               cumulative_observed_usd=first["model"] + first["instance"] + estimate,
                               recovery_model_responses=0, recovery_model_equivalent_usd=0,
                               paid_api_usd=0, aws_billed_usd=None, cumulative_meter_complete=False)
        atomic_json(dest / "recovery.json", record)
