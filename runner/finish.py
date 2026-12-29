"""Freeze the editor output, apply calibration offline, replay and verify the delivery."""

import json
from pathlib import Path
import shutil
import struct
import subprocess
import time
import os

from checkpoint import atomic_json, build_sources, promote, isolate_partial, file_index, valid_index
from budget import equivalent, prior_seconds
from score import measure

from ledger import digest, receipt

editor = Path("jobs/room/work")
code = Path(__file__).resolve().parent
developer = code / "fit"
target = Path("jobs/aligned/work")
rebuild = Path("jobs/rebuild/work")
calibrator = (
    "refine.py",
    "scene_io.py",
    "constraints.py",
    "depth_fit.py",
    "raster.cpp",
    "collision.cpp",
)


def read(path):
    return json.loads(Path(path).read_text())


def check_job(folder):
    job = folder.parent
    recorded = read(job / "receipt.json")
    verified = receipt(job)
    if not verified["verified"] or not recorded["inputs_unchanged"]:
        raise ValueError(f"Unverified job {job}")
    if any(recorded[key] != value for key, value in verified.items()):
        raise ValueError(f"Receipt mismatch {job}")
    for name, expected in {**read(job / "input.json"), **recorded["artifacts"]}.items():
        path = folder / name
        if path.is_symlink() or digest(path) != expected:
            raise ValueError(f"Changed artifact {path}")


def offline(name, *args):
    print(time.time(), name, args, flush=True)
    with open(name + ".log", "w") as log:
        subprocess.run(
            ["bash", code / "offline", name, "python3", *args],
            check=True,
            timeout=1200,
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def transfer(src, dst):
    if src.is_symlink() or not src.is_file():
        raise ValueError(f"Expected a regular file {src}")
    dst.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(src, dst)


def glb_parts(path):
    data = path.read_bytes()
    magic, version, n, size, kind = struct.unpack_from("<4sIII4s", data)
    if (magic, version, n) != (b"glTF", 2, len(data)):
        raise ValueError("Invalid GLB envelope")
    if kind != b"JSON":
        raise ValueError(f"Missing GLB header {path}")
    header = json.loads(data[20 : 20 + size])
    for resource in header.get("buffers", []) + header.get("images", []):
        if "uri" in resource and not resource["uri"].startswith("data:"):
            raise ValueError("External resource")
    return header, data[20 + size :]


def align():
    start = time.time()
    isolate_partial(target.parent)
    target.mkdir(parents=True)
    for name in calibrator:
        transfer(developer / name, target / name)
    for name in read(editor.parent / "input.json"):
        if name.startswith(("depth_", "conf_", "frame_")) or name == "cameras.json":
            transfer(editor / name, target / name)
    transfer(editor / "groups.json", target / "groups.json")
    transfer(editor / "scene.glb", target / "input.glb")
    inputs = {f.name: digest(f) for f in target.iterdir()}
    offline("aligned", "refine.py", "input.glb", "scene.glb")
    if any(digest(target / k) != sha for k, sha in inputs.items()):
        raise ValueError("Calibration inputs changed")
    src, before = glb_parts(editor / "scene.glb")
    dst, after = glb_parts(target / "scene.glb")
    report = read(target / "refine.json")
    model = digest(target / "scene.glb")
    if before != after or report["checks"]["output_sha256"] != model:
        raise ValueError("Calibration changed the payload or reported another mesh")
    if src.keys() != dst.keys() or any(src[k] != dst[k] for k in src if k != "nodes"):
        raise ValueError("Unexpected edits outside nodes")
    end = time.time()
    record = dict(
        engine="offline",
        source="room",
        inputs_unchanged=True,
        inputs=inputs,
        start=start,
        end=end,
        seconds=end - start,
        artifacts={"scene.glb": model, "refine.json": digest(target / "refine.json")},
    )
    atomic_json(target.parent / "receipt.json", record)


def preserve_transforms():
    """Fitting ablation. Pass the original bytes to the same readback and repair jobs."""
    start = time.time()
    isolate_partial(target.parent)
    model = editor / "scene.glb"
    transfer(model, target / "scene.glb")
    sha = digest(model)
    if digest(target / "scene.glb") != sha:
        raise ValueError("Uncalibrated transfer changed the GLB")
    atomic_json(
        target / "refine.json",
        dict(
            checks=dict(input_sha256=sha, output_sha256=sha),
            motions_blender={},
            groups=[],
            support_contacts=[],
            lower_coverage_frames=[],
            rollback=False,
            skipped=True,
        ),
    )
    end = time.time()
    atomic_json(
        target.parent / "receipt.json",
        dict(
            engine="disabled",
            source="room",
            inputs_unchanged=True,
            start=start,
            end=end,
            seconds=end - start,
            artifacts=file_index(target, target.iterdir()),
        ),
    )


def replay():
    start = time.time()
    isolate_partial(rebuild.parent)
    rebuild.mkdir(parents=True)
    for src in build_sources(editor):
        transfer(src, rebuild / src.relative_to(editor))
    offline("rebuild", "build.py")
    for name in ("scene.glb", "groups.json"):
        if (rebuild / name).is_symlink() or not (rebuild / name).is_file():
            raise ValueError(f"Build must generate {name}")
    stats = dict(
        start=start,
        groups_sha=digest(rebuild / "groups.json"),
        source=digest(editor / "scene.glb"),
        rebuilt=digest(rebuild / "scene.glb"),
        same_groups=read(editor / "groups.json") == read(rebuild / "groups.json"),
    )
    a, b = glb_parts(editor / "scene.glb")
    c, d = glb_parts(rebuild / "scene.glb")
    stats.update(header_equal=a == c, binary_equal=b == d, end=time.time())
    atomic_json(Path("replay.json"), stats)
    print(stats, flush=True)
    return stats


def scoring_version():
    return {
        name: digest(code / name)
        for name in ("rays.py", "score.py", "room_render.py", "verify_room.py")
    }


def readback(job):
    folder = Path("run/results") / job
    work = Path("jobs", job, "work")
    sha = digest(work / "scene.glb")
    if read(work.parent / "receipt.json")["artifacts"]["scene.glb"] != sha:
        raise ValueError(f"Wrong scene for {job}")
    glb_parts(work / "scene.glb")
    validation = folder / "evidence.json"
    stamp = {
        "model": sha,
        "split": digest("split.json"),
        "groups": digest(editor / "groups.json"),
        "scoring": scoring_version(),
    }
    prior = read(validation) if validation.is_file() else {}
    if prior.get("inputs") != stamp or not valid_index(folder, prior.get("files", {})):
        isolate_partial(folder)
        with Path(job + "-check.log").open("w") as log:
            subprocess.run(
                [
                    Path(os.environ["BLENDER_DIR"]) / "blender",
                    "-b",
                    "--factory-startup",
                    "--offline-mode",
                    "--disable-autoexec",
                    "-t",
                    "4",
                    "--python-exit-code",
                    "1",
                    "-P",
                    code / "verify_room.py",
                    "--",
                    job,
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
        measure(folder, read("split.json"))
        atomic_json(validation, dict(inputs=stamp, files=file_index(folder, folder.iterdir())))
    info = read(folder / "verified.json")
    if info["sha"] != sha:
        raise ValueError("Readback report describes a different GLB")
    return info


def check_motion(info):
    if any(o["carried"] for o in info["objects"].values()) or any(
        not g["moved"] for g in info["families"]
    ):
        raise ValueError("Independent motion failed")


def costs():
    rows = {}
    seen = set()
    roles = ["survey", "room"]
    if read("run/workflow.json") == "routed":
        roles.insert(1, "planner")
    if read("run/workflow.json") == "handoff":
        roles.insert(1, "builder")
    for role in roles:
        record = read(Path("jobs", role, "receipt.json"))
        ids = set(record["receipts"])
        if ids & seen or not record["verified"]:
            raise ValueError(f"Unverified or duplicate usage for {role}")
        seen.update(ids)
        tok = record["tokens"]
        rows[role] = dict(
            seconds=record["seconds"],
            responses=len(ids),
            fresh_input=tok["input_tokens"] - tok["cached_input_tokens"],
            cached_input=tok["cached_input_tokens"],
            output=tok["output_tokens"],
            subscription_equivalent_usd=equivalent(tok),
        )
    start = float(Path("cold-start").read_text())
    end = time.time()
    model = sum(x["subscription_equivalent_usd"] for x in rows.values())
    # Reused role responses above already include the stopped attempt. Add its
    # active instance time once, excluding the wait for the next GPU slot.
    prior = prior_seconds()
    elapsed = end - start + prior
    compute = elapsed * 2.24208 / 3600
    return dict(
        start=start,
        end=end,
        elapsed_s=elapsed,
        prior_active_s=prior,
        roles=rows,
        api_paid_usd=0,
        subscription_equivalent_usd=model,
        instance_estimate_usd=compute,
        model_and_instance_estimate_usd=model + compute,
        aws_billed_usd=None,
    )


def main():
    check_job(editor)
    check_job(Path("jobs/survey/work"))
    routed = read("run/workflow.json") == "routed"
    if routed:
        check_job(Path("jobs/planner/work"))
    if read("run/workflow.json") == "handoff":
        check_job(Path("jobs/builder/work"))
        if read("jobs/room/handoff.json")["builder"] != digest("jobs/builder/receipt.json"):
            raise ValueError("Different builder at handoff")
    if not read("split.json")["layout"] and (editor / "room.json").exists():
        raise ValueError("RoomPlan may not be supplied to the no-layout arm")
    glb_parts(editor / "scene.glb")
    stats = read("replay.json") if Path("replay.json").is_file() else {}
    if stats.get("source") != digest(editor / "scene.glb") or not valid_index(
        rebuild, {"scene.glb": stats.get("rebuilt"), "groups.json": stats.get("groups_sha")}
    ):
        stats = replay()
    if not routed and not stats["same_groups"]:
        raise ValueError("Rebuild changed the declared movement groups")
    stats["exact"] = stats["source"] == stats["rebuilt"]
    if not routed and not stats["exact"]:
        raise ValueError("Source did not replay the original GLB")
    fitted = target.parent / "receipt.json"
    enabled = read("run/fit.json")
    if not fitted.is_file() or not valid_index(target, read(fitted)["artifacts"]):
        if enabled:
            align()
        else:
            preserve_transforms()
    report = read(target / "refine.json")
    if report.get("skipped", False) != (not enabled) or report["checks"]["input_sha256"] != digest(
        editor / "scene.glb"
    ):
        raise ValueError("Fit checkpoint belongs to another condition or editor output")
    if report["checks"]["output_sha256"] != digest(target / "scene.glb"):
        raise ValueError("Fit record no longer matches checkpoint")
    info = readback("aligned")
    if not routed:
        check_motion(info)
    results = Path("run/results/aligned")
    run_id = digest("split.json") + "-" + digest("source.json")
    previous = read("delivery.json") if Path("delivery.json").is_file() else None
    if previous and previous["run_id"] != run_id:
        raise ValueError("Delivery belongs to a different run")
    if previous and digest(target / "scene.glb") == previous["sha256"]:
        path = Path(previous["scene"])
        if path != Path("accepted") / (previous["sha256"] + ".glb"):
            raise ValueError("Unexpected delivery target")
        if not path.is_file() or digest(path) != previous["sha256"]:
            transfer(target / "scene.glb", path.with_suffix(".pending"))
            path.with_suffix(".pending").replace(path)
    path = promote(Path("accepted"), run_id, target / "scene.glb", results / "verified.json")
    calibration = {
        "enabled": enabled,
        "groups": len(info["families"]),
        "movable": sum(g["moved"] for g in info["families"]),
        "fitted": sum(r["accepted"] for r in report["groups"]),
        "contacts": len(report["support_contacts"]),
        "rollback": report["rollback"],
    }
    versions = {
        p.name: digest(p)
        for p in [
            code / "finish.py",
            code / "score.py",
            code / "rays.py",
            code / "room_render.py",
            code / "verify_room.py",
            *[developer / f for f in calibrator],
        ]
    }
    output = dict(
        run_id=run_id,
        workflow=read("run/workflow.json"),
        scene=str(path),
        sha256=info["sha"],
        meshes=len(info["objects"]),
        materials=info["materials"],
        images=info["images"],
        replay=stats,
        calibration=calibration,
        validation_code=versions,
        held=read(results / "metrics.json")["held"],
        costs=previous["costs"] if previous else costs(),
    )
    atomic_json(Path("delivery.json"), output)
    files = [
        path,
        Path("delivery.json"),
        Path("accepted/accepted.json"),
        Path("replay.json"),
        rebuild / "scene.glb",
        rebuild / "groups.json",
        fitted,
        target / "refine.json",
        target / "scene.glb",
        *results.iterdir(),
    ]
    if output["workflow"] == "handoff":
        files.extend([Path("jobs/room/handoff.json"), Path("jobs/builder/receipt.json")])
    if routed:
        files.extend([Path("jobs/planner/receipt.json"), editor / "graph.json"])
        files.extend(Path("run/assets").glob("*.json"))
    atomic_json(Path("run/delivery-files.json"), file_index(Path("."), files))
    print("reopened", info["sha"], "meshes", len(info["objects"]), calibration, flush=True)


if __name__ == "__main__":
    main()
