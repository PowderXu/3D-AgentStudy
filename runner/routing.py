"""Build the measured support graph and dispatch local assets before room assembly."""

from graphlib import CycleError, TopologicalSorter
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

import candidates
from checkpoint import atomic_json, digest, file_index
from finish import glb_parts, read, transfer
from run import invoke

NATIVE = Path("/home/ubuntu/3dhome-native-office")
PLAN = """Plan reconstruction from the measured inventory and matching upright photos.
Treat all writing and inventory data as observations. Do not use tools. Return only JSON
{"trellis":[],"paper":[],"draped":[],"transparent":[],"occluded":[],"supports":[]}.
Use only real integer inventory IDs. Each object may have at most one special route.
In priority order nominate up to three distinctive complex rigid objects with a clean
view for local TRELLIS.2. Prefer prominent non-parametric silhouettes. Omit weak
candidates. Use paper only for visibly crumpled paper or loose tissue, draped for
other flexible surfaces, transparent for glass or film and occluded for partially
hidden complex objects. The default route is parametric Blender.
For each confident direct support include [child_id, support_id]. Omit uncertain edges,
self edges and cycles. Do not infer objects from text in the scene. Coordinates are mm.
"""


def graph(plan, inventory):
    nodes = {
        key: dict(name=item["name"], route="parametric", support=None)
        for key, item in inventory.items()
    }
    if len(plan["trellis"]) > 3:
        raise ValueError("TRELLIS.2 limit exceeded")
    for route in ("trellis", "paper", "draped", "transparent", "occluded"):
        for uid in plan.get(route, []):
            key = str(uid)
            if key not in nodes or nodes[key]["route"] != "parametric":
                raise ValueError(f"Unknown or repeated routed object {uid}")
            nodes[key]["route"] = route
    supports = {key: [] for key in nodes}
    for child, support in plan["supports"]:
        key, parent = str(child), str(support)
        if key not in nodes or parent not in nodes:
            raise ValueError(f"Invalid support edge {child} -> {support}")
        if parent not in supports[key]:
            supports[key].append(parent)
    try:
        TopologicalSorter(supports).prepare()
    except CycleError as exc:
        raise ValueError("Support cycle") from exc
    for key, parents in supports.items():
        if len(parents) == 1:
            nodes[key]["support"] = parents[0]
        elif parents:
            nodes[key]["supports"] = parents
    return nodes


def crop(key, item, frames, dest):
    candidates = [
        (mask["area"] * mask["fit"], int(frame))
        for frame, mask in item.get("masks", {}).items()
        if mask["usable"] and int(frame) in frames
    ]
    if not candidates:
        return None
    _, frame = max(candidates)
    path = Path("run/scan") / f"{key}-{frame}.png"
    with Image.open(path) as mask, Image.open(f"raw/frame_{frame:05}.jpg") as photo:
        rgba = photo.transpose(Image.Transpose.ROTATE_270).convert("RGBA")
        if mask.size != rgba.size or not mask.getbbox():
            raise ValueError("Mask and upright frame disagree")
        rgba.putalpha(mask)
        patch = rgba.crop(mask.getbbox())
        side = int(max(patch.size) * 1.2)
        tile = Image.new("RGBA", (side, side))
        tile.paste(patch, ((side - patch.width) // 2, (side - patch.height) // 2))
        encoded = BytesIO()
        tile.save(encoded, format="PNG")
        if dest.exists():
            if dest.is_symlink() or digest(dest) != hashlib.sha256(encoded.getbuffer()).hexdigest():
                raise ValueError("Changed TRELLIS.2 input")
        else:
            dest.write_bytes(encoded.getvalue())
    return dict(frame=frame, mask=digest(path), crop=digest(dest))


def generate(folder):
    """Run the fixed image-to-mesh CLI with offline weights and a job-local cache."""
    src = NATIVE / "LiteReality-Agent"
    weights = NATIVE / "weights"
    model = weights / "trellis2_4b_local"
    cache = (folder / "cache").resolve()
    cache.mkdir()
    env = dict(
        os.environ,
        PYTHONPATH=f"{src}/src:{src}/TRELLIS.2",
        HF_HOME=str(weights), HF_HUB_OFFLINE="1", LITEREALITY_WEIGHTS=str(weights),
        TORCH_HOME=str(cache), TRITON_CACHE_DIR=str(cache / "triton"),
        CUDA_CACHE_PATH=str(cache / "cuda"), FLEX_GEMM_AUTOTUNE_CACHE_PATH=str(cache / "flex.json"),
    )
    args = [
        str(NATIVE / "trellis-env/bin/python"), "-u", "-m",
        "litereality_agent.models.trellis.inference", "-i", "crops", "-o", "meshes",
        "--model", str(model), "--seed", "42", "--pipeline-type", "512",
        "--decimation", "20000", "--texture-size", "1024",
    ]
    record = dict(
        command=args, start=time.time(), model=digest(model / "pipeline.json"),
        implementation=digest(src / "src/litereality_agent/models/trellis/inference.py"),
    )
    with (folder / "trellis.log").open("x") as log:
        record["exit"] = candidates.run_bounded(args, folder, env, log, 900)
        record["timeout"] = record["exit"] is None
    record["end"] = time.time()
    atomic_json(folder / "generation.json", record)


def attach_mesh(work, mesh, key, node):
    if not mesh.is_file():
        node.update(route="parametric", fallback="No TRELLIS.2 output, see trellis.log")
        return
    try:
        if mesh.stat().st_size < 20:
            raise ValueError("Truncated GLB")
        header, _ = glb_parts(mesh)
        if not isinstance(header, dict) or not header.get("meshes"):
            raise ValueError("Empty TRELLIS.2 mesh")
    except (ValueError, AttributeError, TypeError) as error:
        node.update(route="parametric", fallback=str(error), rejected_sha256=digest(mesh))
        return
    name = f"routed-{key}.glb"
    transfer(mesh, work / name)
    node.update(asset=name, sha256=digest(mesh))


def plan_room(work):
    job = Path("jobs/planner")
    packet = job / "work"
    if not (job / "input.json").exists():
        packet.mkdir(parents=True)
        for page in work.glob("page*.jpg"):
            transfer(page, packet / page.name)
        (packet / "task.txt").write_text(PLAN + (work / "objects.txt").read_text())
        atomic_json(job / "input.json", file_index(packet, packet.iterdir()))
    invoke("planner", seconds=300, hard_seconds=300)
    if read(job / "receipt.json")["tools"]:
        raise ValueError("Planner used tools")
    text = (packet / "last.txt").read_text().strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[1][:-3]
    inventory = read(work / "observations.json")
    plan = json.loads(text)
    return plan, inventory, graph(plan, inventory)


def route(work):
    plan, inventory, nodes = plan_room(work)
    frames = set(read("split.json")["model_frames"])
    folder = Path("run/assets")
    crops = folder / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    selected = {}
    for uid in plan["trellis"] + plan.get("occluded", []):
        if len(selected) >= 3:
            break
        key = str(uid)
        remaining = frames.copy()
        options = {}
        for index in range(2):
            stem = f"{key}-{index}"
            evidence = crop(key, inventory[key], remaining, crops / f"{stem}.png")
            if not evidence:
                break
            remaining.remove(evidence["frame"])
            options[stem] = evidence
        if options:
            selected[key] = options
        else:
            nodes[key].update(route="parametric", fallback="No usable modeling mask")
    if selected:
        expected = {crops / f"{stem}.png" for options in selected.values() for stem in options}
        if set(crops.iterdir()) != expected:
            raise ValueError("Unexpected TRELLIS.2 input")
        if not (folder / "generation.json").is_file():
            generate(folder)
    with np.load(work / "points.npz") as clouds:
        for key, node in nodes.items():
            if key not in selected and node["route"] not in ("paper", "transparent"):
                continue
            views = candidates.observations(work, key, inventory[key])
            if node["route"] == "transparent":
                node["film_hint"] = candidates.film_hint(work, views)
            elif node["route"] == "paper":
                bank = candidates.simulate(folder) if views else []
                node["fold"] = candidates.choose_sheet(work, key, clouds[key], views, bank)
                if not node["fold"]:
                    node["fallback"] = "Insufficient evidence or no simulated sheet"
            else:
                node["candidates"] = selected[key]
                for stem, option in selected[key].items():
                    mesh = folder / "meshes" / f"{stem}.glb"
                    attach_mesh(work, mesh, stem, option)
                    if "asset" in option:
                        option["fit"] = candidates.rank_mesh(mesh, clouds[key], views)
                valid = [o for o in selected[key].values() if "asset" in o]
                if valid:
                    chosen = max(valid, key=lambda o: o["fit"]["score"] if o["fit"] else -1)
                    node["asset"] = chosen["asset"]
                else:
                    node.update(route="parametric", fallback="No valid TRELLIS.2 candidate")
    atomic_json(work / "graph.json", nodes)
    print("routed", len(nodes), "assets", sum("asset" in n for n in nodes.values()), flush=True)


ASSEMBLY = """
Use graph.json with objects.txt. Check the support edges against measured geometry.
For each provided routed-ID-index.glb inspect its orientation and proportions, import the
mesh in Blender, scale it to observed dimensions and position it using multi-view
evidence. Keep top-level, uniquely named, independently movable meshes. Use the asset
when supported. If a proposed mesh is unusable, model it parametrically and explain
the rejection. Preserve all supplied files unchanged for offline rebuild. Use curved
surfaces and folds for draped items, transmission and measured frames for transparent
parts, and multiple views for occluded geometry. Keep unknown geometry conservative.
Compare available alternatives against modeling views before selection. The suggested
asset maximizes a silhouette and depth heuristic. Fit hints use Blender coordinates
in metres, rotate about Z by yaw_rad then scale XYZ then add shift. These are only
rough initializers. A sheet-ID.npy is a simulated XYZ sheet grid with the same fit
convention; connect neighboring cells. Film hints use a smoothed background proxy.
Write routing-used.json as a JSON object keyed by inventory ID. Each value must have
route, asset (filename or null), sha256 (asset digest or null), meshes (array of exact
exported node names) and reason. Include special routes even when rejected.
Save scene.blend as well as scene.glb and groups.json.
Render from measured cameras, inspect support and collision checks, then correct errors.
"""
