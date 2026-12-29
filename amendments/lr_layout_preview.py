"""Installed only in the isolated LiteReality-Agent v3 ingest copy, as layout/preview.py."""
from hashlib import sha256
import json
from pathlib import Path


CHECKPOINTS = {
    "kokko-preview-v3.json": "0321ae94bd492a297ee111f143b9bb8bdcc8ec4c932c0870f568a21881803d08",
    "room2-preview-v3.json": "9248f4d227fe6e528ec16fd353cacac0a15c685f70e6c03a61d4239df2f092a5",
}


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing independent copy of {path.name}")
    return sha256(path.read_bytes()).hexdigest()


def checkpoint_for(job):
    for name, expected in CHECKPOINTS.items():
        manifest = Path(__file__).with_name(name)
        if digest(manifest) != expected:
            raise ValueError("Wrong supplement manifest")
        checkpoint = json.loads(manifest.read_bytes())
        if checkpoint["job"] == job:
            return checkpoint
    raise ValueError("Unknown layout checkpoint")


def bind_job(job, application):
    """Run on the host. Only hashes and staging metadata enter the read-only application."""
    if application.resolve().is_relative_to(job.resolve()):
        raise ValueError("Use a separate application copy")
    checkpoint = checkpoint_for(job.name)
    files = {**checkpoint["original_job"], "dispatch.json": checkpoint["dispatch"]}
    for name, expected in files.items():
        if digest(job / name) != expected:
            raise ValueError(f"Wrong original job file {name}")
    with (application / "layout-recovery.json").open("x") as f:
        json.dump(dict(job=job.name, files=files), f)
    with (application / "staged.json").open("xb") as f:
        f.write((job / "staged.json").read_bytes())


def resume_layout(scene, inspect_layout, application):
    """Bind crop inputs to the original job before recomputing its failed verdict."""
    scene = Path(scene)
    application = Path(application)
    binding = json.loads((application / "layout-recovery.json").read_bytes())
    checkpoint = checkpoint_for(binding["job"])
    expected = checkpoint["original_job"]
    if (binding["files"] != {**expected, "dispatch.json": checkpoint["dispatch"]}
            or digest(application / "staged.json") != expected["staged.json"]):
        raise ValueError("Wrong failed job binding")
    staged = json.loads((application / "staged.json").read_bytes())
    if (staged["split"] != expected["split.json"] or staged["layout"] != "inferred"
            or digest(application / "allowed.json") != staged["files"]["allowed.json"]):
        raise ValueError("Wrong modeling packet")
    for name, expected in checkpoint["files"].items():
        if digest(scene / name) != expected:
            raise ValueError(f"Changed layout file {name}")

    # Native inspection also checks the extraction baseline against objects.extracted.pkl.
    measured = inspect_layout(scene)
    saved = json.loads((scene / "layout_validation.json").read_bytes())
    saved.pop("stage_error", None)
    report = json.loads((scene / "layout_report.json").read_bytes())
    return dict(report, validation=measured, supplemental=True, original_validation=saved,
                diagnostic_matches=measured == saved, native_passed=False, dispatch=checkpoint["dispatch"])
