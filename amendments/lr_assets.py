"""Read-only checks for the single missing LR asset in ARKitScenes 45663149.

Run under the supplemental worker's locks. No upstream stage or model is started.
The optional second directory must contain just the new TRELLIS result.
"""

import argparse
from io import BytesIO
import json
from pathlib import Path
import struct
import time

import numpy as np
from PIL import Image

from checkpoint import digest, valid_index
from finish import read
from fit.scene_io import Scene

HERE = Path(__file__).resolve().parent
JOB = "lr-arkit-45663149"
SCENE = Path("work/runs/sample")
PROCEDURAL = {
    "DisplayCabinet0", "Fireplace0", "Radiator0", "Radiator1",
    "SideTable0", "Sideboard0", "Television0", "TvStand0",
}
OPENINGS = {"Wall0_Door_0", "Wall1_Door_1", "Wall1_Window_0"}
MISSING = "Sofa1"


def parent(job):
    """Bind the failed run, provider, training allowlist and exact inference input."""
    archive = HERE / "recovery-evidence.json"
    if digest(archive) != "61f56183b3b97a15735d110e32d3bc05cdd2c35ee02ae310d221d9138687b534":
        raise ValueError("Changed diagnostic evidence")
    case = read(archive)["cases"][JOB]
    files = {
        "dispatch.json": case["dispatch"],
        "failure.json": "71567bd7f267d55a06b40885eb931e20abc8b707ef5bcce88f10566f8f87ac74",
        "staged.json": "e54ece8288ab9d2ed74c7123e96ff7084d8d24b81faef8e408e40e140b8e4049",
        "outcome.json": "2fbd4ee3d2b285fa160a27d335318753301cf6f134c70b1a8fabedbb3d50946f",
        SCENE / ".litereality/pipeline.json":
            "c1fe2f21abc2bd52fe12f4b5337a87a102672d8a833e0440d8c46208e2bb63f9",
    }
    if not valid_index(job, files):
        raise ValueError("Different parent or failure record")
    staged = read(job / "staged.json")
    app = job / "application"
    if (
        staged["source"] != "57573899fc3fd9f5f943afb3780fc3275236ac576500d5e637836e2f64855187"
        or digest(job / "split.json") != staged["split"]
        or not valid_index(app, staged["files"])
    ):
        raise ValueError("Unrecognized LR adaptation or split")
    inputs = job / "inputs/sample"
    allowed = read(app / "allowed.json")
    present = {str(p.relative_to(inputs)) for p in inputs.rglob("*") if p.is_file() or p.is_symlink()}
    if present != set(allowed) or not valid_index(inputs, allowed):
        raise ValueError("Changed modeling input set")
    return case["evidence"]


def check_uv(scene, attributes, key):
    """The frozen geometry loader reads positions and faces only."""
    doc = scene.doc
    if key not in attributes or not 0 <= attributes[key] < len(doc["accessors"]):
        raise ValueError("Missing UV accessor")
    uv = doc["accessors"][attributes[key]]
    count = doc["accessors"][attributes["POSITION"]]["count"]
    if (
        uv["type"] != "VEC2"
        or uv["count"] != count
        or "sparse" in uv
        or not 0 <= uv["bufferView"] < len(doc["bufferViews"])
    ):
        raise ValueError("Inconsistent UV layout")
    view = doc["bufferViews"][uv["bufferView"]]
    dtype = np.dtype({5121: "u1", 5123: "<u2", 5126: "<f4"}[uv["componentType"]])
    offset = uv.get("byteOffset", 0)
    start = view.get("byteOffset", 0)
    width = 2 * dtype.itemsize
    stride = view.get("byteStride", width)
    if (
        (dtype.kind == "u") != uv.get("normalized", False)
        or view.get("buffer", 0) != 0
        or min(start, offset) < 0
        or stride < width
        or offset + (count - 1) * stride + width > view["byteLength"]
        or start + view["byteLength"] > doc["buffers"][0]["byteLength"]
    ):
        raise ValueError("Invalid UV storage")
    coords = np.ndarray((count, 2), dtype, scene.bin, start + offset, (stride, dtype.itemsize))
    if not np.isfinite(coords).all():
        raise ValueError("Non-finite UV coordinates")


def active_meshes(doc):
    pending = list(doc["scenes"][doc.get("scene", 0)]["nodes"])
    while pending:
        node = doc["nodes"][pending.pop()]
        pending.extend(node.get("children", []))
        if "mesh" in node:
            yield doc["meshes"][node["mesh"]]


def inspect_textures(scene):
    doc = scene.doc
    images = doc.get("images", [])
    for image in images:
        if "uri" in image or not 0 <= image["bufferView"] < len(doc["bufferViews"]):
            raise ValueError("External or missing texture")
        view = doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        end = start + view["byteLength"]
        if view.get("buffer", 0) != 0 or not 0 <= start < end <= doc["buffers"][0]["byteLength"]:
            raise ValueError("Invalid texture extent")
        with Image.open(BytesIO(scene.bin[start:end])) as texture:
            texture.load()
    textures = doc.get("textures", [])
    for texture in textures:
        if not 0 <= texture["source"] < len(images):
            raise ValueError("Texture without image")
    textured = 0
    for mesh in active_meshes(doc):
        for prim in mesh["primitives"]:
            if "material" not in prim:
                continue
            if not 0 <= prim["material"] < len(doc["materials"]):
                raise ValueError("Missing material")
            material = doc["materials"][prim["material"]]
            pbr = material.get("pbrMetallicRoughness", {})
            for prop in (pbr, material):
                for name, ref in prop.items():
                    if not name.endswith("Texture"):
                        continue
                    uv = f"TEXCOORD_{ref.get('texCoord', 0)}"
                    if not 0 <= ref["index"] < len(textures):
                        raise ValueError("Missing texture binding")
                    check_uv(scene, prim["attributes"], uv)
            textured += int("baseColorTexture" in pbr)
    return dict(images=len(images), color_textured_primitives=textured)


def inspect_glb(path):
    """Read world-space triangles with the frozen loader and decode embedded textures."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or linked asset: {path.name}")
    scene = Scene(path)
    doc = scene.doc
    size = len(scene.bin)
    if (
        len(doc["buffers"]) != 1
        or "uri" in doc["buffers"][0]
        or not 0 <= size - doc["buffers"][0]["byteLength"] <= 3
        or struct.unpack("<I4s", scene.tail[:8]) != (size, b"BIN\0")
        or not scene.meshes
    ):
        raise ValueError("Expected embedded geometry")
    for mesh in scene.meshes.values():
        if not np.isfinite(mesh.v).all() or not np.isfinite(mesh.area).all() or mesh.area.sum() <= 0:
            raise ValueError("Invalid triangles")
    return dict(
        sha256=digest(path),
        meshes=len(scene.meshes),
        triangles=sum(len(m.f) for m in scene.meshes.values()),
        **inspect_textures(scene),
    )


def inventory(root, evidence):
    """Check LR's routing, both copies of the reference, and all twelve retained assets."""
    init, assets = root / "object_init", root / "reconstructed_objs"
    routing = init / "routing/routing_manifest.json"
    rows = read(routing)["scans"]["sample"]
    routes = {r["name"]: r["route"] for r in rows}
    openings = {p.name for p in (init / "opening_refs/sample").iterdir() if p.is_dir()}
    if (
        len(rows) != len(routes)
        or {k for k, v in routes.items() if v == "procedural"} != PROCEDURAL
        or {k for k, v in routes.items() if v == "trellis"} != {"Sofa0", MISSING}
        or len(routes) != len(PROCEDURAL) + 2
        or openings != OPENINGS
    ):
        raise ValueError("Different routing or opening set")
    reference = evidence["reference_1024_and_staged_sofa1"]
    refs = {
        "object_init/object_refs/sample/Sofa1/reference_1024.png": reference,
        "reconstructed_objs/_refs/Sofa1.png": reference,
    }
    if not valid_index(root, refs):
        raise ValueError("Different TRELLIS reference")
    with Image.open(assets / "_refs/Sofa1.png") as image:
        image.load()
    paths = {name: assets / name / f"{name}.glb" for name in PROCEDURAL | OPENINGS}
    paths["Sofa0"] = assets / "Sofa0.glb"
    found = set(assets.glob("*.glb")) | set(assets.glob("*/*.glb"))
    if found != set(paths.values()) or any(p.is_symlink() for p in assets.iterdir()):
        raise ValueError("Expected precisely the first twelve outputs")
    sources = {}
    for name in sorted(PROCEDURAL | OPENINGS):
        for filename in ("object.py", "object.md"):
            file = assets / name / filename
            if file.is_symlink() or not file.is_file() or not file.stat().st_size:
                raise ValueError(f"Incomplete procedural output: {name}")
            sources[str(file.relative_to(assets))] = digest(file)
    retained = {k: inspect_glb(paths[k]) for k in sorted(paths)}
    if retained["Sofa0"]["sha256"] != evidence["sofa0"]:
        raise ValueError("Changed first TRELLIS output")
    return dict(retained=retained, sources=sources, routing=digest(routing), reference=reference)


def check_result(before, after, output):
    if before != after:
        raise ValueError("Original assets or references changed")
    path = output / f"{MISSING}.glb"
    if output.is_symlink() or set(output.iterdir()) != {path}:
        raise ValueError("Expected only the missing asset")
    generated = inspect_glb(path)
    generated["same_bytes_as"] = [
        name for name, item in before["retained"].items() if item["sha256"] == generated["sha256"]
    ]
    generated["has_color_texture"] = bool(generated["color_textured_primitives"])
    return generated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formal", type=Path)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.before) != bool(args.output):
        parser.error("supply --before and --output together")
    start = time.monotonic()
    job = args.formal / JOB
    original = inventory(job / SCENE / "scene_init/obj_stage", parent(job))
    report = dict(job=JOB, original=original, missing=MISSING)
    if args.before:
        report["generated"] = check_result(read(args.before)["original"], original, args.output)
    report["seconds"] = time.monotonic() - start
    print(json.dumps(report, sort_keys=True))
