"""Build a pinned external system and supply a single approved public training split."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "runner"))
from checkpoint import atomic_json, digest, file_index, valid_index, isolate_partial
from finish import read, transfer

UPSTREAM = "28ffe1fd4a1b03c93f1877a33a8bc9b806f72fe1"
DEVELOPMENT = {
    "89f9f0a67f226d9f8482d9cb0a60ee56fee1971271cf112a2c88e34bb0e3b35f": "supplied",
    "439773bf5dc2446170a7b98d8fd1d63e6a642515e8ba4bac5e30e29406534042": "inferred",
}


def layout_policy(split):
    sha = digest(split)
    if sha in DEVELOPMENT:
        return DEVELOPMENT[sha]
    # Only exact clean scans in the sealed cohort may enter a formal external trial.
    sys.path.insert(0, str(HERE.parent))
    from cohort import registered_rooms

    if sha not in {row["split"] for row in registered_rooms()["rooms"].values()}:
        raise ValueError("Split outside the approved public cohort")
    return "inferred"


def build(upstream):
    repo = Path("repo")
    repo.mkdir()
    paths = ["src", "models.env", "pyproject.toml", "uv.lock"]
    archive = subprocess.check_output(
        ["git", "-C", upstream, "archive", UPSTREAM, *paths]
    )
    subprocess.run(["tar", "xf", "-"], input=archive, cwd=repo, check=True)
    subprocess.run(["git", "apply", HERE / "provider.diff"], cwd=repo, check=True)
    pkg = repo / "src/litereality_agent"
    for target in [
        pkg / "codex_reference.py",
        pkg / "models/codex_sidecar.py",
        pkg / "pipeline/room_qc/validation_guard.py",
    ]:
        transfer(HERE / target.name, target)
    # The Linux entry point provides the Blender executable, not its containing directory.
    renderer = pkg / "room_ops/rendering/room_render/render_vs_capture.py"
    if (
        digest(renderer)
        != "5ef355f04e1f54987612f2264bddd92b8f77842270fad5a1b46da7ba1493ee90"
    ):
        raise ValueError("Upstream renderer changed")
    line = '    d = os.environ.get("LITEREALITY_BLENDER", "")\n'
    renderer.write_text(
        renderer.read_text().replace(
            line, line + "    if d and Path(d).is_file():\n        return d\n", 1
        )
    )
    if (
        digest(renderer)
        != "1aed100b68d5ae4fb21c162328bfa3d5f0c0ccb66ce820cffd6c476240cab653"
    ):
        raise ValueError("Unexpected renderer adaptation")
    atomic_json(
        "external-source.json",
        dict(commit=UPSTREAM, files=file_index(repo, sorted(repo.rglob("*")))),
    )
    Path("trellis.lock").touch()


def stage(job):
    if any((job / f).exists() for f in ("staged.json", "preflight.json", "run.json")):
        raise RuntimeError("External job already staged or started")
    for name in ("inputs", "application", "account", "work"):
        isolate_partial(job / name)
    split = job / "split.json"
    layout = layout_policy(split)
    manifest = read(split)
    if bool(manifest["layout"]) != (layout == "supplied"):
        raise ValueError("Wrong RoomPlan policy")
    source = read("external-source.json")
    if source["commit"] != UPSTREAM or not valid_index(Path("repo"), source["files"]):
        raise ValueError("External source mismatch")
    if layout == "inferred":
        report = read(job / "layout-report.json")
        if report["scan"] != digest(split) or report["receipt"] != digest(
            job / "jobs/layout/receipt.json"
        ):
            raise ValueError("Layout has no matching receipt")
        usdz, expected = job / "measured.usdz", report["roomplan_proxy"]
    else:
        usdz, expected = job / "raw/room.usdz", manifest["original_roomplan_sha256"]
    allowed = {}
    inputs = job / "inputs/sample"
    inputs.mkdir(parents=True)
    for frame in manifest["model_frames"]:
        for name, sha in manifest["frame_files"][str(frame)].items():
            transfer(job / "raw" / name, inputs / name)
            allowed[name] = sha
    # The upstream ingest and authoring stages look for the same layout in different places.
    for name in ("roomplan/room.usdz", "room.usdz"):
        transfer(usdz, inputs / name)
        allowed[name] = expected
    if not valid_index(inputs, allowed):
        raise ValueError("Altered training inputs")
    for name in ("account", "application", "work/home", "work/cache"):
        (job / name).mkdir(parents=True)
    app = job / "application"
    atomic_json(app / "allowed.json", allowed)
    for name in ("codex", "native.sh", "export.sh"):
        transfer(HERE / name, app / name)
    (app / "codex").chmod(0o755)
    atomic_json(
        job / "staged.json",
        dict(
            source=digest("external-source.json"),
            split=digest(split),
            layout=layout,
            files=file_index(app, sorted(app.iterdir())),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("build").add_argument("checkout", type=Path)
    sub.add_parser("stage").add_argument("job", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == "build":
        build(args.checkout)
    else:
        stage(args.job)
