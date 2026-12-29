"""Generate Atlas-conditioned meshes without changing any registered draft or review."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
import re
import struct
import json
import subprocess
import tarfile
import time

import numpy as np

from atlas_views import eligible_objects
import batch
from checkpoint import atomic_json, digest
from finish import read
from fit.scene_io import Scene
from routing import generate
from three_rooms import FIRST, ROOMS


CONTINUATION = "b314f39295511caa67229ac0f985071abaff498660bb24165ad200f5a69210a3"


def draft_source(study, room):
    """The stopped Honka attempt has no delivery. Its two receipts feed trio-05b."""
    if room not in ROOMS:
        raise ValueError("Unregistered room")
    batch_dir, expected = ("trio-04", FIRST) if room == "arkit-42444953" else ("trio-05b", CONTINUATION)
    root = study / batch_dir / "runs"
    manifest = root / "registration.json"
    if digest(manifest) != expected:
        raise ValueError("Unexpected parent registration")
    source = root / (room + "-routed")
    task, = [row for row in read(manifest)["plan"]["jobs"] if row["key"] == source.name]
    if task["room"] != room or digest(source / "split.json") != task["split"]:
        raise ValueError("Unexpected parent split")
    return source


def exclusive(study, stack):
    for root in (study / "formal", study / "comparisons/vanilla-7beff4ab/paired-six",
                 study / "trio-04/runs", study / "trio-05b/runs"):
        for name in ("queue.lock", "measurement.lock"):
            stream = stack.enter_context((root / name).open("r"))
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if subprocess.run(["pgrep", "-x", "nvidia-smi"], stdout=subprocess.DEVNULL).returncode != 1:
        raise RuntimeError("GPU measurement is still active")
    batch.resources()
    return batch.check_budget(study / "ledgers/verified-current.json")


def prepare(folder, expected, source):
    binding = folder / "binding.json"
    if binding.is_symlink() or digest(binding) != expected:
        raise ValueError("Unexpected Atlas evidence")
    bound = read(binding)
    if bound["room"] != folder.name or source.name != folder.name + "-routed":
        raise ValueError("Different room")
    split = source / "split.json"
    model = {str(i) for i in read(split)["model_frames"]}
    planned = eligible_objects(source)
    for key, evidence in bound["packets"].items():
        if not key.isdecimal() or key not in planned:
            raise ValueError("Unverified object route")
        packet = folder / (key + ".npz")
        if packet.is_symlink() or digest(packet) != evidence["packet"]:
            raise ValueError("Mismatched source packet")
        with np.load(packet) as data:
            meta = json.loads(str(data["meta"]))
        if (meta["object_id"] != key or meta["split"] != digest(split)
                or meta["split"] != evidence["split"] or not set(meta["views"]) <= model
                or len(set(evidence["frames"])) < 2 or not set(evidence["frames"]) <= set(meta["views"])
                or not re.fullmatch("[a-f0-9]{64}", evidence["request"])):
            raise ValueError("Mismatched object or split")
    archive = folder / "atlas-input.tar.gz"
    if archive.is_symlink() or digest(archive) != bound["archive"]:
        raise ValueError("Unexpected Atlas packet")
    with tarfile.open(archive) as source:
        members = source.getmembers()
        for member in members:
            if not member.isfile() or not re.fullmatch(r"provenance\.json|crops/[0-9]+-a[012]\.png", member.name):
                raise ValueError("Unexpected packet member")
        if len({m.name for m in members}) != len(members):
            raise ValueError("Repeated candidate")
        for member in members:
            out = folder / member.name
            out.parent.mkdir(exist_ok=True)
            data = source.extractfile(member).read()
            if out.exists():
                if out.is_symlink() or out.read_bytes() != data:
                    raise ValueError("Candidate changed after staging")
            else:
                with out.open("xb") as f:
                    f.write(data)
    proposals = read(folder / "provenance.json")["candidates"]
    if not proposals or {p.name for p in (folder / "crops").iterdir()} != {s + ".png" for s in proposals}:
        raise ValueError("Different Atlas candidate set")
    for stem, entry in proposals.items():
        key, index = stem.split("-a")
        if (key not in bound["packets"] or entry["operation"] != bound["packets"][key]["operation"]
                or entry["view"] != int(index) or not entry["operation"]
                or digest(folder / "crops" / (stem + ".png")) != entry["sha256"]):
            raise ValueError("Unverified Atlas candidate")
    return proposals


def mesh_results(folder, proposals):
    meshes, failures = {}, {}
    for stem in proposals:
        path = folder / "meshes" / (stem + ".glb")
        if not path.is_file() or path.is_symlink():
            failures[stem] = "missing regular mesh"
            continue
        try:
            scene = Scene(path)
            if not scene.meshes or any(not np.isfinite(m.v).all() or not m.area.sum() > 0
                                       for m in scene.meshes.values()):
                raise ValueError("Empty or nonfinite mesh")
        except (ValueError, AttributeError, KeyError, IndexError, TypeError, struct.error) as error:
            failures[stem] = str(error)
            continue
        meshes[str(path.relative_to(folder))] = digest(path)
    return meshes, failures


def run(study, room, expected, execute):
    source = draft_source(study, room)
    folder = study / "trio-v9" / room
    graph = source / "jobs/room/work/graph.json"
    if digest(graph) != read(source / "jobs/room/input.json")["graph.json"]:
        raise ValueError("Changed scene graph")
    proposals = prepare(folder, expected, source)
    print("Verified crops", room, expected, flush=True)
    if not execute:
        return
    with ExitStack() as stack:
        budget = exclusive(study, stack)
        dispatch = folder / "dispatch.json"
        if dispatch.exists() or (folder / "meshes").exists():
            raise RuntimeError("Inspect prior Atlas mesh dispatch before proceeding")
        atomic_json(dispatch, dict(budget=budget, packet=expected, graph=digest(graph), start=time.time()))
        with (folder / "gpu.csv").open("x") as log:
            tracker = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                                        "--format=csv,noheader,nounits", "-l", "3"], stdout=log)
            try:
                generate(folder)
            finally:
                tracker.terminate()
                tracker.wait()
        record = read(folder / "generation.json")
        meshes, failures = mesh_results(folder, proposals)
        atomic_json(folder / "outputs.json", dict(generation=digest(folder / "generation.json"),
                                                  dispatch=digest(dispatch), meshes=meshes, failures=failures))
        print(room, record["exit"], len(meshes), "meshes", failures, flush=True)
        if not meshes:
            raise RuntimeError("No valid TRELLIS.2 outputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("room", choices=ROOMS)
    parser.add_argument("archive_sha256")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    run(args.study.resolve(), args.room, args.archive_sha256, args.run)
