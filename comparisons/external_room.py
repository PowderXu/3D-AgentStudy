"""Read back the sealed AHa-3D or Fire3D product in the common Blender frame."""
import argparse
import os
from pathlib import Path
import subprocess

import numpy as np

import aha_run
from checkpoint import digest
from cohort import registered_rooms
import fire3d_run
from finish import glb_parts, read
from fit.scene_io import B4, Scene, transform
import games_delivery
import games_preflight
import games_score
import room_worker


def checked_file(root, relative, sha):
    path = root / relative
    if (not path.is_relative_to(root) or path.resolve() != path or not path.is_file()
            or digest(path) != sha):
        raise ValueError(f"Changed or unregistered product {relative}")
    return path


def orient_fire(source, glb):
    """Match the -90° X correction on import in Fire3D's scene_comparison_blender."""
    glb_parts(source)
    raw = Scene(source)
    raw.write(glb, {name: B4.T for name in raw.meshes})
    corrected = Scene(glb)
    if not raw.meshes or raw.tail != corrected.tail or raw.meshes.keys() != corrected.meshes.keys():
        raise ValueError("Different Fire3D mesh or texture payload")
    for name, mesh in raw.meshes.items():
        target = corrected.meshes[name]
        expected = transform(B4.T, mesh.v)
        if (not np.array_equal(mesh.f, target.f)
                or not np.allclose(target.v, expected, atol=1e-8, rtol=0)):
            raise ValueError(f"Unexpected world coordinates for {name}")


def aha_checkpoint(work, records):
    # Preserve the latest recorded stage. An invalid appearance must not silently
    # downgrade to an earlier, better behaved geometry checkpoint.
    geometry, relative = aha_run.geometry_stage(work, records)
    stage = geometry
    if "run/appearance/materials_result.json" in records:
        stage = "appearance"
        relative = "run/appearance/materials_result.json"
    record = read(checked_file(work, relative, records[relative]))
    source = Path(record["scene"]).relative_to("/work/run")
    blend = str(Path("run") / source)
    path = checked_file(work, blend, records.get(blend))
    if path.suffix != ".blend" or path.stat().st_size != record["scene_file"]["size"]:
        raise ValueError("Incomplete AHa-3D checkpoint")
    return stage, path, geometry


def export_blend(work, blend, folder):
    """No credentials, GPU, network, evaluation images or embedded Blender code."""
    tools = games_preflight.TOOLS
    binds = [f"{work}:/work", f"{tools}/blender-5.1.2:/blender",
             f"{tools}/ubuntu-libs/usr/lib/x86_64-linux-gnu:/libs"]
    properties = [
        "WorkingDirectory=/output", "UMask=0077", "PrivateNetwork=yes", "PrivateDevices=yes",
        "PrivateTmp=yes", "PrivateIPC=yes", "NoNewPrivileges=yes", "CapabilityBoundingSet=",
        "ProtectHome=tmpfs", "ProtectSystem=strict", "ProtectProc=invisible",
        "TemporaryFileSystem=/opt/dlami/nvme:ro /var/lib:ro /var/log:ro /run:ro",
        "BindReadOnlyPaths=" + " ".join(binds), f"BindPaths={folder}:/output",
        "RuntimeMaxSec=900", "MemoryMax=24G",
    ]
    script = """import bpy
assert not bpy.data.libraries and not bpy.app.autoexec_fail
result = bpy.ops.export_scene.gltf(filepath='/output/scene.glb', export_format='GLB',
    export_apply=True, use_renderable=True, use_active_scene=True,
    export_animations=False, export_cameras=False, export_lights=False)
assert 'FINISHED' in result
"""
    with (folder / "export.log").open("x") as log:
        subprocess.run([
            "sudo", "-n", "/usr/bin/systemd-run", "--quiet", "--wait", "--pipe", "--collect",
            "--service-type=exec", "--uid=ubuntu", "--gid=ubuntu",
            *("--property=" + value for value in properties),
            "/usr/bin/env", "-i", "LD_LIBRARY_PATH=/libs", "HOME=/tmp", "PATH=/usr/bin:/bin",
            "/blender/blender", "-b", "--factory-startup", "--offline-mode", "--disable-autoexec",
            "-t", "2", Path("/work") / blend.relative_to(work), "--python-exit-code", "1",
            "--python-expr", script,
        ], stdout=log, stderr=subprocess.STDOUT, check=True, stdin=subprocess.DEVNULL)


def measure(method, room, pin, *, review=False):
    study = games_preflight.STUDY
    if review and method != "aha":
        raise ValueError("Only AHa has a separate appearance review")
    directory = "trio-aha-review" if review else "trio-" + method
    job = study / "comparisons" / directory / room
    result = read(checked_file(job, "exit.json", pin))
    dispatch = read(checked_file(job, "dispatch.json", result["dispatch"]))
    if review != bool(dispatch.get("review")):
        raise ValueError("Wrong AHa review path")
    if review:
        if result["exit"] or (job / "account/starts").exists():
            raise ValueError("AHa appearance review failed or started a model turn")
        report = "run/appearance_result.json"
        checked_file(job / "work", report, result["records"][report])
    provider = aha_run if method == "aha" else fire3d_run
    root = aha_run.INSTALL if method == "aha" else fire3d_run.CLIPS
    inputs = read(checked_file(root / room, "receipt.json", provider.RECEIPTS[room]))
    if (dispatch["room"] != room or dispatch["inputs"] != provider.RECEIPTS[room]
            or inputs["room"] != room or inputs["manifest"] != registered_rooms()["rooms"][room]["manifest"]):
        raise ValueError("External room mismatch")
    with room_worker.assessment_slot(study):
        folder = job / "converted"
        glb = folder / "scene.glb"
        if method == "fire":
            (entry,) = result["meshes"].items()
            source = checked_file(job / "output", *entry)
            stage, geometry = "world", None
        else:
            stage, source, geometry = aha_checkpoint(job / "work", result["records"])
        native = digest(source)
        folder.mkdir()
        if method == "fire":
            orient_fire(source, glb)
        else:
            export_blend(job / "work", source, folder)
        if glb.is_symlink() or digest(source) != native:
            raise ValueError("Product changed on conversion")
        if method == "aha":
            complete = geometry == "geometry" and stage == "appearance" and "run/all_result.json" in result["records"]
        else:
            complete = stage == "world"
        published = result["exit"] == 0 and complete and not review
        report = dict(inputs=dict(room=room, receipt=dispatch["inputs"]), production=pin,
                      native_exit=result["exit"], original=native, stage=stage, geometry=geometry,
                      candidate="published" if published else stage, published=published,
                      converter=digest(__file__), source="scene.glb", sha256=digest(glb))
        if review:
            report["recovered_from"] = dispatch["review"]
        target = job / "assessment"
        games_delivery.assess(study / "inputs", folder, target, report, method)
        receipt = digest(target / "outcome.json")
        print(method, room, games_score.score(target, receipt, study / "inputs", method), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["aha", "fire"])
    parser.add_argument("room", choices=aha_run.RECEIPTS)
    parser.add_argument("exit_sha256")
    parser.add_argument("--review", action="store_true", help="Read an offline AHa appearance review")
    args = parser.parse_args()
    os.umask(0o077)
    measure(args.method, args.room, args.exit_sha256, review=args.review)
