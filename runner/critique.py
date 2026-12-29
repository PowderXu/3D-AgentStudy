"""Independent review of a frozen checkpoint using modeling views only."""

import json
from pathlib import Path
import time

import numpy as np
from paired_image import pair

from checkpoint import atomic_json, digest, valid_index, isolate_partial, file_index
from finish import glb_parts, offline, read, transfer
from run import CODE, invoke
from tools.evidence import catalog, choose_frames


def select(work, mode):
    train = list(map(int, read(work / "cameras.json")))
    records = catalog(
        work if (work / "observations.json").exists() else work.parents[2] / "run/private-survey"
    )
    fixed = [train[i] for i in np.linspace(0, len(train) - 1, 5, dtype=int)]
    if mode == "uniform":
        return fixed
    if mode == "coverage":
        initial = []
    elif mode == "mixed":
        initial = fixed
    else:
        raise ValueError("Unknown review policy")
    selected, _ = choose_frames(records, records, train, 5 + len(initial), initial)
    return selected


def render_pages(work, asset, frames, name):
    """Render through a clean, network-isolated worker that cannot read review data."""
    directory = Path("jobs", name + "-render")
    renders = directory / "work"
    index = directory / "index.json"
    stamp = dict(
        asset=digest(asset),
        frames=frames,
        cameras=digest(work / "cameras.json"),
        code=digest(CODE / "room_render.py"),
    )
    if index.is_file():
        prior = read(index)
        if prior["inputs"] == stamp and valid_index(renders, prior["outputs"]):
            return renders
    isolate_partial(directory)
    renders.mkdir(parents=True)
    transfer(asset, renders / "scene.glb")
    transfer(work / "cameras.json", renders / "cameras.json")
    transfer(CODE / "room_render.py", renders / "room_render.py")
    (renders / "preview.py").write_text(
        "import subprocess,sys\n"
        "subprocess.run(['/blender/blender','-b','--factory-startup','--offline-mode','--disable-autoexec','-t','3','--python-exit-code','1','-P','room_render.py','--','scene.glb','.',*sys.argv[1:]],check=True)\n"
    )
    offline(name + "-render", "preview.py", *map(str, frames))
    files = [renders / f"frame-{f}.png" for f in frames]
    outputs = file_index(renders, files)
    if len(outputs) != len(frames) or digest(renders / "scene.glb") != stamp["asset"]:
        raise ValueError("Incomplete view set or altered GLB")
    atomic_json(index, dict(inputs=stamp, outputs=outputs))
    return renders


def verdict(text, frames):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[1][:-3]
    result = json.loads(text)
    if type(result["score"]) not in (int, float) or not 0 <= result["score"] <= 10:
        raise ValueError("Invalid review score")
    for key in ("issues", "unverified", "strengths"):
        if not isinstance(result[key], list):
            raise ValueError(f"Invalid review field {key}")
    for item in result["issues"]:
        if (
            not isinstance(item, dict)
            or not item.get("frames")
            or not set(item["frames"]).issubset(frames)
        ):
            raise ValueError("Each visual finding needs an attached modeling frame")
    return result


def assess(source, asset, name, mode):
    work = source / "jobs/room/work"
    frames = select(work, mode)
    if not set(frames).issubset(read(source / "split.json")["model_frames"]):
        raise ValueError("Frame outside authorized set")
    identity = dict(
        model=digest(asset),
        frames=frames,
        role=name,
        policy=mode,
        prompt=digest(CODE.parent / "prompts/review.txt"),
    )
    job = Path("jobs", name)
    if (job / "identity.json").is_file() and read(job / "identity.json") != identity:
        raise ValueError("Review configuration changed")
    if not (job / "input.json").exists():
        if (job / "start").exists():
            raise RuntimeError("Cannot repeat an existing review without input receipts")
        isolate_partial(job)
        folder = job / "work"
        folder.mkdir(parents=True)
        atomic_json(job / "identity.json", identity)
        (job / "preparation").write_text(str(time.time()))
        renders = render_pages(work, asset, frames, name)
        for f in frames:
            pair(
                work / f"frame_{f:05}.jpg",
                renders / f"frame-{f}.png",
                f,
                folder / f"page{f:05}.jpg",
            )
        header, _ = glb_parts(asset)
        names = [n["name"] for n in header["nodes"] if "mesh" in n]
        prompt = (
            (CODE.parent / "prompts/review.txt")
            .read_text()
            .replace("10 attached", f"{len(frames)} attached")
        )
        prompt += " Each issue must give frames as a nonempty array of integer IDs visible in the pairs and objects as an array of names. Use arrays for strengths and unverified.\n"
        (folder / "task.txt").write_text(prompt + "\n".join(names))
        atomic_json(job / "input.json", file_index(folder, folder.iterdir()))
    if read(job / "identity.json") != identity:
        raise ValueError("No matching review identity")
    invoke(name)
    if read(job / "receipt.json")["tools"]:
        raise ValueError("Independent review must not take tool actions")
    report = verdict((job / "work/last.txt").read_text(), frames)
    passed = (
        report.get("pass") is True
        and report.get("all_objects_reviewed") is True
        and not report["issues"]
        and not report["unverified"]
        and report["score"] >= 8
    )
    summary = dict(**identity, passed=passed, verdict=report)
    atomic_json(job / "review.json", summary)
    return summary
