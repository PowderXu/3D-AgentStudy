"""Prepare a training-only continuation on a separate copy of a failed LR scene."""
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

import batch
from checkpoint import atomic_json, digest, file_index, valid_index
from finish import read, transfer
import lr_assets
import lr_layout_preview
import lr_sofa
import recovery_window

HERE = Path(__file__).resolve().parent
OBJECTS = lr_assets.SCENE / "scene_init/obj_stage"
PACKAGE = Path("src/litereality_agent/pipeline/scene_init")
LAYOUT = Path("object_init/input/scene_data/sample")
RGBD = Path("object_init/input/rgbd")


def copy_verified(source, target, index):
    """Copy an allowlist. Reject symlinks and escape paths, including in parent directories."""
    if source.is_symlink() or target.is_symlink():
        raise ValueError("Linked directory in recovery")
    source, target = source.resolve(strict=True), target.resolve()
    for name in index:
        path = source / name
        if (Path(name).is_absolute() or ".." in Path(name).parts or path.resolve() != path.absolute()
                or (target / name).resolve() != target / name or (target / name).exists()):
            raise ValueError(f"Unsafe checkpoint path {name}")
        if digest(path) != index[name]:
            raise ValueError("Changed checkpoint files")
        transfer(path, target / name)
        shutil.copystat(path, target / name)
    if not valid_index(target, index):
        raise ValueError("Checkpoint copy failed")


def add_sofa(job, dest, receipt):
    """Validate the original twelve assets and attach exactly the already generated thirteenth."""
    base = job.parent.parent / "recovery" / job.name / "sofa"
    dispatch = digest(job / "dispatch.json")
    recovery_window.history(base, dispatch, completed_asset=receipt)
    row = read(receipt)
    evidence = lr_assets.parent(job)
    scope, launch = lr_sofa.scripts(row["limit_s"])
    files = {
        "scope.sh": sha256(scope.encode()).hexdigest(),
        f"{lr_sofa.ARM}/application/sofa.sh": sha256(launch.encode()).hexdigest(),
        f"{lr_sofa.ARM}/inputs/Sofa1.png": evidence["reference_1024_and_staged_sofa1"],
    }
    if (row["job"] != lr_assets.JOB or row.get("failure") or row["scored"]
            or row["primary"][job.name] != digest(job / "failure.json")
            or row["before"] != digest(receipt.parent / "before.json")
            or row["log"] != digest(receipt.parent / "trellis.log")
            or row["files"] != files or not valid_index(receipt.parent, files)):
        raise ValueError("Wrong single-asset recovery")
    original = read(receipt.parent / "before.json")
    copied = lr_assets.inventory(dest, evidence)
    generated = receipt.parent / lr_sofa.OUTPUT
    checked = lr_assets.check_result(original, copied, generated)
    if (row["generated"] != checked or checked["sha256"] != row["sha256"]
            or row["raw_output_sha256"] != row["sha256"]):
        raise ValueError("Changed recovered asset")
    copy_verified(generated, dest / "reconstructed_objs", {"Sofa1.glb": checked["sha256"]})


def install_entry(app, stage, model_limit):
    """Re-extract derived frames inside the upstream environment using the bound training scan."""
    entry = app / "native.sh"
    if digest(entry) != "5ba7fbb2256da1c8e4093488210d38ec55ccb40bf9ab7f32173e3dbeb7d746f0":
        raise ValueError("Unexpected native launch script")
    setup, command = entry.read_text().rsplit('exec "$py"', 1)
    regenerate = """\"$py\" -B - <<'PY'
from pathlib import Path
from litereality_agent.codex_reference import verify_public_scan
from litereality_agent.pipeline.scene_init.ingest.preprocessing.scene_data import extract_rgbd

scan = Path("/inputs/sample")
verify_public_scan(scan)
output = Path("/work/runs/sample/scene_init/obj_stage/object_init/input/rgbd/sample")
output.mkdir(parents=True, exist_ok=False)
extract_rgbd(str(scan), str(output))
PY
"""
    transfer(HERE / "lr_limit.py", app / "lr_limit.py")
    transfer(batch.ROOT / "runner/budget.py", app / "budget.py")
    supervisor = f'exec "$py" -B /application/lr_limit.py {model_limit}'
    entry.write_text(setup + regenerate + supervisor + command.rstrip() + f" --from {stage}\n")


def install_layout_copy(repo):
    """Patch only the supplemental checkout, preserving original extraction and box geometry."""
    flow = repo / PACKAGE / "flow.py"
    if digest(flow) != "f63678d6578efa6dd790ce4d3bd880445054b05a4139ecb5aede811b00cc30a3":
        raise ValueError("Different ingest flow")
    subprocess.run(["git", "apply", HERE / "lr_layout_preview.diff"], cwd=repo, check=True)
    layout = flow.parent / "layout"
    transfer(HERE / "lr_layout_preview.py", layout / "preview.py")
    copy_verified(HERE, layout, lr_layout_preview.CHECKPOINTS)


def prepare(original, dest, *, model_limit, sofa_receipt=None):
    """Use only in a locked recovery round. Creates no launch, rating or publication receipt."""
    formal = original.parent
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(formal.resolve()):
        raise ValueError("Require a fresh output outside formal")
    if original.is_symlink() or not (original / "failure.json").is_file():
        raise ValueError("Missing original failure")
    if original.name == lr_assets.JOB:
        if sofa_receipt is None:
            raise ValueError("Missing recovered asset receipt")
        lr_assets.parent(original)
        stage = "seed"
    else:
        checkpoint = lr_layout_preview.checkpoint_for(original.name)
        if sofa_receipt is not None or not valid_index(original / OBJECTS / LAYOUT, checkpoint["files"]):
            raise ValueError("Wrong layout inputs")
        stage = "ingest"

    staged = read(original / "staged.json")
    source = formal / "external-source.json"
    if (staged["source"] != digest(source) or digest(original / "split.json") != staged["split"]
            or staged["layout"] != "inferred"):
        raise ValueError("Wrong source or input split")
    dest.mkdir(parents=True)
    app = dest / "application"
    copy_verified(original / "application", app, staged["files"])
    install_entry(app, stage, model_limit)
    if stage == "ingest":
        lr_layout_preview.bind_job(original, app)
    repo = dest / "repo"
    copy_verified(formal / "repo", repo, read(source)["files"])
    if stage == "ingest":
        install_layout_copy(repo)
    allowed = read(app / "allowed.json")
    split = read(original / "split.json")
    model, held = set(split["model_frames"]), set(split["review_frames"])
    if not model or model & held:
        raise ValueError("Invalid training partition")
    expected = {name: sha for frame in model for name, sha in split["frame_files"][str(frame)].items()}
    for name in ("room.usdz", "roomplan/room.usdz"):
        expected[name] = allowed["room.usdz"]
    if allowed != expected:
        raise ValueError("Wrong training file set")
    copy_verified(original / "inputs/sample", dest / "inputs/sample", allowed)

    # Do not import the previous pipeline state. A failed stage remains failed in the primary job.
    # The native runner can discover a complete reconstruction when starting at seed.
    source_obj = original / OBJECTS
    if source_obj.resolve() != original.resolve() / OBJECTS:
        raise ValueError("The object checkpoint leaves the failed job")
    files = list(source_obj.rglob("*"))
    if any(p.is_symlink() for p in files):
        raise ValueError("Inspect object-stage links before copying")
    # These are reindexed copies and camera arrays. Never inherit them from the failed crop cache.
    files = [p for p in files if not p.is_relative_to(source_obj / RGBD)]
    index = file_index(source_obj, files)
    objects = dest / OBJECTS
    copy_verified(source_obj, objects, index)
    # Opening and reference IDs can be represented by empty directories.
    for path in files:
        if path.is_dir():
            (objects / path.relative_to(source_obj)).mkdir(exist_ok=True, parents=True)
    if stage == "seed":
        add_sofa(original, objects, sofa_receipt)
    receipt = dict(
        job=original.name, stage=stage, primary_dispatch=digest(original / "dispatch.json"),
        primary_failure=digest(original / "failure.json"), split=staged["split"],
        training=digest(app / "allowed.json"), original_objects=index,
        repo=file_index(repo, repo.rglob("*")), application=file_index(app, app.rglob("*")),
        asset=digest(sofa_receipt) if sofa_receipt else None, native_published=False,
    )
    atomic_json(dest / "continuation.json", receipt)
    return receipt
