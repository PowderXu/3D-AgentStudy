"""Audit all mesh identities and their projected evidence after a decision is sealed."""

import argparse
from collections import defaultdict
from contextlib import chdir
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from checkpoint import digest, valid_index
from finish import glb_parts, read
from unplanned_repair import ROOT, meter, pin, source_for, verify_measurement


def materials(model):
    """Ignore material indices and names. Compare parameters, samplers and decoded texels."""
    header, binary = glb_parts(model)

    @lru_cache(None)
    def texture(index):
        item = header["textures"][index]
        image = header["images"][item["source"]]
        view = header["bufferViews"][image["bufferView"]]
        start = 8 + view.get("byteOffset", 0)  # binary starts with the BIN chunk header
        with Image.open(io.BytesIO(binary[start:start + view["byteLength"]])) as pixels:
            texels = hashlib.sha256(pixels.convert("RGBA").tobytes()).hexdigest()
            size = pixels.size
        sampler = header["samplers"][item["sampler"]] if "sampler" in item else {}
        return normalize(sampler), size, texels

    def normalize(value, key=""):
        if isinstance(value, dict):
            data = {k: normalize(v, k) for k, v in value.items() if k not in ("name", "extras")}
            if key.lower().endswith("texture") and "index" in value:
                data["index"] = texture(value["index"])
            return data
        if isinstance(value, list):
            return [normalize(v) for v in value]
        return round(value, 5) if isinstance(value, float) else value

    hashes = [json.dumps(normalize(v), sort_keys=True) for v in header.get("materials", [])]
    result = {}
    for node in header["nodes"]:
        if "mesh" in node:
            parts = header["meshes"][node["mesh"]]["primitives"]
            result[node["name"]] = {hashes[p["material"]] if "material" in p else "{}" for p in parts}
    return result


def load_scene(folder, model, split, measurement):
    proof = read(folder / "evidence.json")
    verified = read(folder / "verified.json")
    sha = digest(model)
    if (verified["sha"] != sha or proof["inputs"]["model"] != sha or sha != measurement["sha256"]
            or proof["inputs"]["split"] != split or digest(folder / "evidence.json") != measurement["evidence"]
            or not valid_index(folder, proof["files"])):
        raise ValueError("Scene does not match sealed evidence")
    objects = {v["name"]: v for v in verified["objects"].values()}
    surfaces = materials(model)
    if len(objects) != len(verified["objects"]) or objects.keys() != surfaces.keys():
        raise ValueError("Ambiguous or missing mesh names")
    return dict(folder=folder, ids=verified["objects"], objects=objects, materials=surfaces,
                sha=sha, frames=measurement["frames"])


def load_rays(scene, index, frames):
    lut = np.full(65536, -1, dtype=np.int32)
    lut[0] = 0
    for key, item in scene["ids"].items():
        number = 1000 + int(key[1:]) if key.startswith("S") else int(key)
        if lut[number] != -1:
            raise ValueError("Duplicate projection ID")
        lut[number] = index[item["name"]]
    with np.load(scene["folder"] / "rays.npz") as rays:
        if str(rays["sha256"]) != scene["sha"]:
            raise ValueError("Different projected scene")
        keep = np.isin(rays["frames"], frames)
        ids = lut[rays["ids"][keep]]
        if ids.min() < 0 or set(rays["frames"][keep]) != set(frames):
            raise ValueError("Unknown mesh or missing camera")
        return dict(zip(rays["frames"][keep], zip(ids, rays["depth"][keep].astype(np.int32))))


def projected_maps(raw, frame, scenes):
    """Reproduce room scores, then pool high-resolution RGB onto the depth grid."""
    depth = np.rot90(np.asarray(Image.open(raw / f"depth_{frame:05}.png")), -1).astype(np.int32)
    conf = np.rot90(np.asarray(Image.open(raw / f"conf_{frame:05}.png")), -1)
    valid = (conf >= 2) & (depth > 100) & (depth < 5000)
    x, y, w, h = read(raw / f"frame_{frame:05}.json").get("valid_rect_depth") or (0, 0, 256, 192)
    left, top = int(np.ceil(x * 4.5)), int(np.ceil(y * 4.5))
    right, bottom = int((x + w) * 4.5), int((y + h) * 4.5)
    box = left, top, right, bottom
    image = Image.open(raw / f"frame_{frame:05}.jpg").convert("RGB")
    photo = image.resize((1152, 864), Image.Resampling.LANCZOS).crop(box)
    xx = np.minimum(255, ((np.arange(left, right) + .5) / 4.5 + .5).astype(int))
    yy = np.minimum(191, ((np.arange(top, bottom) + .5) / 4.5 + .5).astype(int))
    bins = (xx[None, :] * 192 + 191 - yy[:, None]).ravel()
    pixels = np.bincount(bins, minlength=depth.size).reshape(depth.shape)
    maps = []
    for scene in scenes:
        ids, prediction = scene["rays"][frame]
        correct = (np.abs(prediction - depth) <= 50) & valid
        render = Image.open(scene["folder"] / f"frame-{frame}.png").convert("RGB").crop(box)
        mse = ((np.asarray(render, dtype=float) - np.asarray(photo)) ** 2).mean(axis=2)
        score = scene["frames"][str(frame)]
        if (score["valid"] != valid.sum() or score["correct"] != correct.sum()
                or abs(score["rgb_mse"] - mse.mean()) > 1e-6):
            raise ValueError("Projected metrics disagree with the measured frame")
        rgb = np.bincount(bins, weights=mse.ravel(), minlength=depth.size).reshape(depth.shape)
        maps.append((ids, correct, rgb))
    return valid, pixels, maps


def local_scores(raw, split, scenes, index):
    frames = split["review_frames"]
    for scene in scenes:
        scene["rays"] = load_rays(scene, index, frames)
    scores = defaultdict(list)
    for frame in frames:
        if not valid_index(raw, split["frame_files"][str(frame)]):
            raise ValueError("Changed test frame")
        valid, pixels, maps = projected_maps(raw, frame, scenes)
        ids, correct, errors = zip(*maps)
        for key in np.union1d(*ids):
            if key == 0:
                continue
            mask = (ids[0] == key) | (ids[1] == key)
            count = int(valid[mask].sum())
            area = int(pixels[mask].sum())
            if count >= 25 and area:
                depth = [float(c[mask].sum() * 100 / count) for c in correct]
                color = [float(e[mask].sum() / area) for e in errors]
                scores[key].append([frame, count, *depth, *color])
    return scores


def mentioned(review, names):
    hits = set()
    for issue in review["verdict"]["issues"]:
        for item in issue["objects"]:
            name = item.strip()
            if name in names:
                hits.add(name)
            elif re.fullmatch("I[0-9]+", name):
                options = [k for k in names if k.startswith(name + "_")]
                if len(options) == 1:
                    hits.add(options[0])
    return hits


def geometry(a, b):
    delta = np.abs(np.array(a["bounds"]) - np.array(b["bounds"]))
    mm = round(float(delta.max()) * 1000, 4)
    return mm, a["faces"] != b["faces"] or mm > 1


def audit(name):
    room = ROOT / name
    source = source_for(name)
    repair = room / ("autonomous" if ROOT.name == "expand-02" else "repair")
    complete = read(room / "complete.json")
    if (complete["name"] != name or not valid_index(repair, complete["files"])
            or not valid_index(ROOT, read(Path(__file__).with_name("code.json")))):
        raise ValueError("Room not sealed")
    draft = read(source / "measurement.json")
    selected = read(repair / "measurement.json")
    with chdir(repair):
        verify_measurement(selected, read("selected.json")["sha256"])
    before = load_scene(source / "run/results/aligned", source / "jobs/aligned/work/scene.glb",
                        draft["split"], draft)
    after = before
    if (repair / "targeted.json").exists():
        measured = read(repair / "candidate-measurement.json")
        if measured["sha256"] != draft["sha256"]:
            after = load_scene(repair / "run/results" / measured["endpoint"],
                               repair / "jobs/targeted/work/candidate.glb", draft["split"], measured)
    names = sorted(after["objects"])
    if not before["objects"].keys() <= after["objects"].keys():
        raise ValueError("Lost draft identity")
    index = {v: i for i, v in enumerate(names, 1)}
    flags = mentioned(read(repair / "jobs/review/review.json"), before["objects"])
    scores = local_scores(source / "raw", read(source / "split.json"), [before, after], index)
    rows = {}
    for key in names:
        a, b = before["objects"].get(key), after["objects"][key]
        mm, changed = geometry(a, b) if a else (None, None)
        material = before["materials"][key] != after["materials"][key] if a else None
        rows[key] = dict(flagged=key in flags, original_faces=a["faces"] if a else None,
                         faces=b["faces"], mm=mm, geometry=changed, material=material,
                         views=scores[index[key]])
    pin(room / "nodes.json", dict(complete=digest(room / "complete.json"), draft=before["sha"],
                                 candidate=after["sha"], selected=selected["sha256"], rows=rows))
    checksum = digest(room / "nodes.json")
    pin(room / "nodes.sha256.json", checksum)
    print(name, "audited", len(rows), "nodes", checksum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=meter.SECOND_ROOMS if ROOT.name == "expand-02" else meter.SELF_ROOMS)
    audit(parser.parse_args().name)
