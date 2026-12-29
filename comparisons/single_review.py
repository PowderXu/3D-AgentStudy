"""Recompute V9 feedback and material evidence from the new draft alone."""

from contextlib import chdir
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

import atlas_views
from checkpoint import atomic_json, digest
from critique import assess
from depth_fit import Scan
import final_metrics
from finish import read, transfer
from fit.scene_io import Scene
from instance_boxes import endpoint
import refine_room
import replay_audit
import v9_arm
import v9_materials


def materials(source, asset):
    root = Path("jobs/material/work").resolve()
    model = root / "modeling"
    work = model / "jobs/room/work"
    original = source / "jobs/room/work"
    for name, sha in read(original.parent / "input.json").items():
        if name in ("graph.json", "cameras.json", "observations.json") or name.startswith(
                ("frame_", "conf_", "depth_")):
            if digest(original / name) != sha:
                raise ValueError("Changed modeling input")
            transfer(original / name, work / name)
    transfer(original / "routing-used.json", work / "routing-used.json")
    transfer(asset, model / "draft.glb")
    for mask in (source / "run/scan").glob("*.png"):
        transfer(mask, model / "run/scan" / mask.name)
    camera = Scan(Scene(asset), work)
    depth, labels = camera.compose(labels=True)
    np.savez_compressed(root / "modeling_raster.npz", ids=camera.ids, P=camera.P,
                        depth=depth, labels=labels)
    transfer(refine_room.CODE / "room_render.py", root / "room_render.py")
    passes = Path(__file__).with_name("light_passes.py")
    transfer(passes if passes.is_file() else refine_room.CODE / passes.name, root / passes.name)
    for stage in ("setup", "lights", "solve"):
        v9_materials.run(root, stage)
        if stage != "solve":
            with open(f"lighting-{stage}.log", "w") as log:
                subprocess.run(["bash", refine_room.CODE / "offline", "material", "/blender/blender",
                                "-b", "-t", "3", "--factory-startup", "--offline-mode",
                                "--python-exit-code", "1", "--python-expr",
                                "import sys;sys.path.insert(0,'/work')", "--python",
                                "/work/light_passes.py", "--", "/work"],
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)
    transfer(root / "materials.json", Path("materials.json"))


def additional_views(source, folder, pending, reasons):
    """Require an explicit, packet-bound screening decision before any new operation."""
    import v9_assets
    import routing
    decision = folder / "atlas-decision.json"
    if not decision.is_file():
        raise RuntimeError("Check additional eligible objects before returning any assets")
    rows = read(decision)
    if set(rows) != set(pending):
        raise ValueError("Unresolved view decisions")
    extra = folder / "additional" / folder.name
    accepted = set()
    for key, row in rows.items():
        if row["packet"] != digest(folder / (key + ".npz")) or not row["reason"].strip():
            raise ValueError("Screening needs a verified object and a reason")
        if row["action"] == "synthesize":
            if folder.name not in ("mushroom-honka", "replica-room1"):
                raise ValueError("Additional transmission outside the approved scope")
            accepted.add(key)
        elif row["action"] != "exclude":
            raise ValueError("Unknown Atlas action")
        reasons[key] = row["reason"]
    if not accepted:
        return {}, {}, 0
    binding = extra / "binding.json"
    if set(read(binding)["packets"]) != accepted:
        raise ValueError("Different objects in Atlas response")
    for key in accepted:
        if digest(extra / (key + ".npz")) != rows[key]["packet"]:
            raise ValueError("Changed Atlas packet")
    proposals = v9_assets.prepare(extra, digest(binding), source)
    if not (extra / "generation.json").exists():
        routing.generate(extra)
    run = read(extra / "generation.json")
    valid, failures = v9_assets.mesh_results(extra, proposals)
    for name in valid:
        transfer(extra / name, folder / name)
    return valid, failures, run["end"] - run["start"]


def cached_views(source, folder):
    """Expose only matching crops' meshes, never the prior graph, ranking or reviews."""
    old = Path(os.environ["SINGLE_STUDY"]) / "trio-v9" / folder.name
    original = Path(os.environ["SINGLE_ORIGINAL"])
    arm = read(old / "arm.json")
    outputs = read(old / "outputs.json")
    generation = read(old / "generation.json")
    if (digest(old / "arm.json") != read(folder / "protocol.json")["arm"]
            or digest(old / "binding.json") != arm["atlas"]
            or digest(old / "outputs.json") != read(folder / "protocol.json")["atlas_outputs"]
            or digest(old / "generation.json") != outputs["generation"]
            or digest(old / "dispatch.json") != outputs["dispatch"]
            or read(old / "dispatch.json")["graph"] != digest(original / "jobs/room/work/graph.json")):
        raise ValueError("Changed generation evidence")
    binding = read(old / "binding.json")
    proposals = read(old / "provenance.json")["candidates"]
    if digest(old / "atlas-input.tar.gz") != binding["archive"]:
        raise ValueError("Changed Atlas evidence")
    valid, reasons, pending = {}, {}, {}
    requested = sorted(atlas_views.eligible_objects(source))
    for key in requested:
        packet = folder / (key + ".npz")
        if not packet.exists():
            try:
                atlas_views.pack(source, key, packet)
            except ValueError as exc:
                if str(exc) not in ("Need at least two supported modeling views",
                                    "No measured object extent", "Degenerate object extent"):
                    raise
                reasons[key] = str(exc)
                continue
        with np.load(packet) as arrays:
            meta = json.loads(str(arrays["meta"]))
            support = atlas_views.support_fraction(meta["views"], arrays)
        if sum(v >= 0.5 for v in support.values()) < 2:
            reasons[key] = "Insufficient multi-view support"
            continue
        proof = binding["packets"].get(key)
        if not proof:
            reasons[key] = "Requires separate eligibility review"
            pending[key] = dict(packet=digest(packet), support=support)
            continue
        if (digest(packet) != proof["packet"] or proof["split"] != digest(source / "split.json")
                or not set(proof["frames"]) <= set(meta["views"])):
            raise ValueError("Atlas input differs from the archived request")
        for stem, record in proposals.items():
            if stem.split("-a")[0] != key:
                continue
            name = "meshes/" + stem + ".glb"
            if (record["operation"] != proof["operation"]
                    or digest(old / "crops" / (stem + ".png")) != record["sha256"]
                    or digest(old / name) != outputs["meshes"][name]):
                raise ValueError("Mismatched crop or mesh")
            transfer(old / name, folder / name)
            valid[name] = outputs["meshes"][name]
        reasons[key] = "Matched archived request and screening"
    seconds = generation["end"] - generation["start"] if valid else 0
    failures = {}
    if pending:
        atomic_json(folder / "screen.json", pending)
        extra, failures, elapsed = additional_views(source, folder, pending, reasons)
        valid.update(extra)
        seconds += elapsed
    atomic_json(folder / "view-decisions.json",
                dict(requested=requested, decisions=reasons, meshes=valid,
                     charged_seconds=seconds))
    return valid, failures


def revise(study, room):
    source = room / "draft"
    repair = room / "repair"
    repair.mkdir(exist_ok=True)
    with chdir(repair):
        if Path("terminal.json").exists():
            raise FileExistsError("Already scored")
        asset = refine_room.freeze(source)
        if not Path("raw").exists():
            Path("raw").symlink_to((source / "raw").resolve(strict=True))
        for name in ("split.json", "jobs/room/work/groups.json"):
            transfer(source / name, Path(name))
        # Never call v9_arm.common_review: this draft has its own independent observer.
        review = assess(source, asset, "review", "mixed")
        if review["model"] != digest(asset):
            raise ValueError("Review attached to a different export")
        if not review["verdict"]["issues"]:
            refine_room.record_no_repair(review)
        else:
            if not Path("materials.json").exists():
                materials(source, asset)
            v9_arm.verify_materials(source, asset, repair)
            transfer(Path("materials.json"), room / "materials.json")
            refine_room.run_arm(source, asset, review, "targeted",
                                lambda work: v9_arm.supplement(source, asset, room, work))
        refine_room.account(source, ["review", "targeted", "targeted-review"])
        location, role, sha = endpoint(source, repair, "targeted")
        selected = location / "jobs" / role / "work/scene.glb"
        candidate = Path("jobs/targeted/work/candidate.glb")
        if Path("jobs/targeted/rebuild.json").exists():
            replay_audit.audit(candidate, Path("jobs/targeted-replay/work/candidate.glb"))
        accepted = role == "targeted-quality"
        declared = candidate if accepted else source / "jobs/room/work/scene.glb"
        motions = {} if accepted else read(source / "jobs/aligned/work/refine.json")["motions_blender"]
        trace = v9_arm.trace_adoption(selected, declared, motions)
        result = final_metrics.evaluate(source, repair, "targeted", study / "inputs", room.name)
        if (result["sha256"] != sha or trace["selected"] != sha
                or set(map(int, result["frames"])) != set(read("split.json")["review_frames"])):
            raise ValueError("Selection and scoring disagree")
        atomic_json("adoption.json", trace)
        atomic_json("measurement.json", result)
        atomic_json("terminal.json", dict(selected=sha, accepted=accepted, end=time.time(),
                                         measurement=digest("measurement.json")))
