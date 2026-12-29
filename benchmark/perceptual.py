"""Held-camera LPIPS on validated sensor regions. Requires preloaded, fixed SqueezeNet weights."""

import argparse
from pathlib import Path
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runner"))
from checkpoint import digest, atomic_json
from score import valid_crop
from report import read

BACKBONE = "b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b"
HEAD = "4a5350f23600cb79923ce65bb07cbf57dca461329894153e05a1346bd531cf76"


def network():
    import lpips
    import torch

    weights = Path(torch.hub.get_dir()) / "checkpoints/squeezenet1_1-b8a52dc0.pth"
    head = Path(lpips.__file__).parent / "weights/v0.1/squeeze.pth"
    if digest(weights) != BACKBONE or digest(head) != HEAD:
        raise ValueError("Missing or changed LPIPS weights")
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    return lpips.LPIPS(net="squeeze", version="0.1", verbose=False).cpu().eval()


def tensor(image):
    import torch

    array = np.asarray(image.transpose(Image.Transpose.ROTATE_270), dtype=np.float32)
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0) / 127.5 - 1


def evaluate(metric, scan, split, results, model):
    import torch

    start = time.time()
    evidence = read(results / "evidence.json")
    if evidence["inputs"]["model"] != digest(model) or evidence["inputs"]["split"] != digest(split):
        raise ValueError("Unmatched GLB or input split")
    meta = read(split)
    values = {}
    for i in meta["review_frames"]:
        camera = scan / f"frame_{i:05}.json"
        original = scan / f"frame_{i:05}.jpg"
        render = results / f"frame-{i}.png"
        for path in (camera, original):
            if digest(path) != meta["frame_files"][str(i)][path.name]:
                raise ValueError("Changed source frame")
        if evidence["files"].get(render.name) != digest(render):
            raise ValueError("Unverified render")
        with Image.open(render) as image:
            target = image.convert("RGB")
        with Image.open(original) as image:
            source = image.convert("RGB").resize(target.size, Image.Resampling.LANCZOS)
        a, b = valid_crop(source, target, read(camera).get("valid_rect_depth"))
        with torch.inference_mode():
            values[str(i)] = float(metric(tensor(a), tensor(b)).item())
    if not values or not np.isfinite(list(values.values())).all():
        raise ValueError("Missing or nonfinite perceptual score")
    return dict(
        model=evidence["inputs"]["model"],
        split=evidence["inputs"]["split"],
        evidence=digest(results / "evidence.json"),
        backbone=BACKBONE,
        head=HEAD,
        frames=values,
        mean=float(np.mean(list(values.values()))),
        seconds=time.time() - start,
    )


def supplement(scan, baseline, pair):
    """Calculate each distinct accepted endpoint once. Use the independent first readback."""
    from surface import evaluate as geometry

    metric = network()
    result = {}
    for mode in ("initial", "full", "targeted"):
        if mode == "initial":
            folder = baseline / "run/results/aligned"
            model = baseline / "jobs/aligned/work/scene.glb"
        else:
            if not read(pair / (mode + ".json"))["accepted"]:
                continue
            folder = pair / "run/results" / (mode + "-quality")
            model = pair / "jobs" / mode / "work/candidate.glb"
        params = (scan, baseline / "split.json", folder, model)
        surface = geometry(*params)
        result[mode] = dict(
            lpips=evaluate(metric, *params),
            surface=surface["visible_surface"],
            rays=surface["rays_sha256"],
        )
    return result


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("scan", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("pair", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = supplement(args.scan, args.baseline, args.pair)
    atomic_json(args.output, result)
    print(digest(args.output))
