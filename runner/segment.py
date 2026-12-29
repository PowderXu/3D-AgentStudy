"""Convert the autonomous inventory to masks. No category-specific code or annotations."""

import re, json
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
import torch
from PIL import Image
from scan import inputs, train, write, digest, root
from proposals import backbone
from sam2.sam2_image_predictor import SAM2ImagePredictor
from ledger import receipt


def inventory(job):
    base = Path("jobs") / job
    bill = receipt(base)
    assert bill["verified"], bill
    assert not bill["tools"], bill["tools"]
    data = {}
    rejected = []
    for line in (base / "work/last.txt").read_text().splitlines():
        if not line.strip():
            continue
        fields = [p.strip() for p in line.strip(" |").split("|")]
        if len(fields) != 4 or not fields[0].isdigit():
            rejected.append(line)
            continue
        number, name, kind, observations = fields
        boxes = {}
        for group in observations.split(";"):
            nums = list(map(int, re.findall(r"\d+", group)))
            if len(nums) == 5:
                f, x, y, x2, y2 = nums
                if f in train and 0 <= x < x2 <= 1000 and 0 <= y < y2 <= 1000:
                    boxes[f] = [x, y, x2, y2]
        if not boxes:
            rejected.append(line)
            continue
        assert int(number) not in data
        data[int(number)] = {"name": name, "kind": kind, "boxes": boxes}
    print(
        "items",
        len(data),
        "observations",
        sum(len(d["boxes"]) for d in data.values()),
        "rejected",
        len(rejected),
    )
    write(f"run/{job}-rejected.json", rejected)
    assert data and len(rejected) < max(4, len(data) * 0.05)
    return data


def bounds(mask):
    x, y, w, h = cv2.boundingRect(mask.astype("uint8"))
    return np.array([x, y, x + w, y + h])


def iou(a, b):
    area = lambda v: np.prod(np.maximum(v, 0), axis=-1)
    overlap = area(np.minimum(a[..., 2:], b[2:]) - np.maximum(a[..., :2], b[:2]))
    return overlap / np.maximum(1, area(a[..., 2:] - a[..., :2]) + area(b[2:] - b[:2]) - overlap)


def best(net, box):
    masks, scores, _ = net.predict(box=box, multimask_output=True)
    fit = iou(np.stack([bounds(m) for m in masks]), box)
    idx = np.argmax(scores + 0.85 * fit)
    return masks[idx].astype("uint8"), float(scores[idx]), float(fit[idx])


@torch.inference_mode()
@torch.autocast("cuda", dtype=torch.bfloat16)
def process(records, out):
    inputs()
    out = Path(out)
    out.mkdir(exist_ok=True)
    net = SAM2ImagePredictor(backbone())
    byframe = defaultdict(dict)
    for uid, item in records.items():
        for f, box in item["boxes"].items():
            byframe[f][uid] = np.array(box, dtype="f") * [1.44, 1.92, 1.44, 1.92]
    for f, requests in sorted(byframe.items()):
        with np.load(f"run/auto/{f}.npz") as pack:
            proposals = np.unpackbits(pack["masks"], axis=-1) if len(pack["masks"]) else []
        auto = np.stack([bounds(m) for m in proposals]) if len(proposals) else np.zeros((0, 4))
        rgb = np.asarray(Image.open(root / f"frame_{f:05}.jpg").transpose(Image.Transpose.ROTATE_270))
        full = {}
        small = {}
        for uid, box in requests.items():
            side = max(box[2:] - box[:2])
            (small if side < 255 else full)[uid] = box
        if full:
            net.set_image(rgb)
        for uid, box in [*full.items(), *small.items()]:
            if uid in small:
                x, y, u, v = np.rint(box).astype(int)
                pad = int(1.5 * max(u - x, v - y))
                l, t = max(x - pad, 0), max(y - pad, 0)
                crop = rgb[t : v + pad, l : u + pad]
                net.set_image(crop)
                part, score, fit = best(net, box - [l, t, l, t])
                mask = np.zeros(rgb.shape[:2], dtype="uint8")
                mask[t : v + pad, l : u + pad] = part
            else:
                mask, score, fit = best(net, box)
            auto_iou = iou(auto, box * (384 / 1440))
            match = float(auto_iou.max(initial=0))
            method = "crop" if uid in small else "frame"
            if match > 0.66 and match > fit + 0.1:
                mask = cv2.resize(
                    proposals[auto_iou.argmax()], (1440, 1920), interpolation=cv2.INTER_NEAREST
                )
                method = "automatic"
                fit = match
            area = int(mask.sum())
            info = dict(
                area=area,
                method=method,
                prompt_score=score,
                fit=fit,
                auto_box_iou=match,
                usable=bool(area >= 30 and fit > 0.20 and area < 0.92 * mask.size),
            )
            records[uid].setdefault("masks", {})[f] = info
            if info["usable"]:
                cv2.imwrite(str(out / f"{uid}-{f}.png"), mask * 255)
        print(f, len(requests))
    write(out / "inventory.json", records)
    print("peak", torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    assert not Path("run/survey.lock").exists()
    process(inventory("survey"), "run/scan")
    Path("run/survey.lock").write_text(digest(Path("run/scan/inventory.json")))
