"""Retrieve measured neighbors and co-visible crops from an editor packet. No model calls."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def catalog(folder):
    lines = (folder / "objects.txt").read_text().splitlines()[1:]
    records = json.loads((folder / "observations.json").read_text())
    for line in lines:
        key, name, kind, center, extent, support, _ = line.split("|")
        item = records[key]
        item["summary"] = line
        if center != "-":
            middle = np.fromstring(center, sep=" ")
            half = np.fromstring(extent, sep=" ") / 2
            item["bounds"] = np.array([middle - half, middle + half])
    return records


def views(item):
    return {int(k) for k, v in item["masks"].items() if v["usable"] and k in item["boxes"]}


def choose_frames(records, targets, cameras, limit, initial=()):
    """Greedy coverage with diminishing returns for repeated observations of an instance."""
    visible = {i: set() for i in cameras}
    for key in targets:
        for i in views(records[key]):
            if i not in visible:
                raise ValueError("Observation outside camera packet")
            visible[i].add(key)
    chosen = list(initial)
    counts = Counter(key for i in chosen for key in visible[i])
    while len(chosen) < limit:
        candidates = [i for i in cameras if i not in chosen and visible[i]]
        if not candidates:
            break

        def score(i):
            return sum(1.0 / (1 + counts[k]) ** 2 for k in sorted(visible[i]))

        pick = max(candidates, key=score)
        chosen.append(pick)
        counts.update(visible[pick])
    return chosen, counts


def related(records, targets, groups):
    """Keep explicitly attached items before nearby measured or co-visible ones."""
    import re

    linked = set()
    for group in groups:
        names = [group["root"], *group["members"], group["support"] or ""]
        keys = {str(int(m.group(1))) for n in names if (m := re.match(r"I(\d+)(?:\b|_)", n))}
        if keys.intersection(targets):
            linked.update(keys)
    scores = []
    for key, item in records.items():
        if key in targets:
            continue
        distances = []
        common = set()
        for target in targets:
            current = records[target]
            common.update(views(current) & views(item))
            if "bounds" in current and "bounds" in item:
                a, b = current["bounds"], item["bounds"]
                gap = np.maximum(a[0], b[0]) - np.minimum(a[1], b[1])
                distances.append(np.linalg.norm(np.maximum(gap, 0)))
        distance = min(distances, default=np.inf)
        if key in linked or common or distance < 400:
            scores.append((key not in linked, distance > 400, -len(common), distance, key))
    return [row[-1] for row in sorted(scores)]


def sheet(folder, records, targets, frames, out):
    tiles = []
    for i in frames:
        with Image.open(folder / f"frame_{i:05}.jpg") as image:
            photo = image.transpose(Image.Transpose.ROTATE_270).convert("RGB")
        for key in targets:
            if i not in views(records[key]):
                continue
            a, b, c, d = records[key]["boxes"][str(i)]
            pad = max(20, 0.25 * max(c - a, d - b))
            box = (max(0, a - pad), max(0, b - pad), min(1000, c + pad), min(1000, d + pad))
            rect = (
                int(box[0] * photo.width / 1000),
                int(box[1] * photo.height / 1000),
                int(np.ceil(box[2] * photo.width / 1000)),
                int(np.ceil(box[3] * photo.height / 1000)),
            )
            tile = photo.crop(rect)
            tile.thumbnail((330, 300))
            tiles.append((f"ID {key}   frame {i}", tile))
    if not tiles:
        raise ValueError("No usable observations for these IDs")
    cols = min(3, len(tiles))
    page = Image.new("RGB", (344 * cols, 340 * ((len(tiles) + cols - 1) // cols)), "#152326")
    draw = ImageDraw.Draw(page)
    for j, (name, tile) in enumerate(tiles):
        x, y = (j % cols) * 344, (j // cols) * 340
        page.paste(tile, (x + (344 - tile.width) // 2, y + 30 + (300 - tile.height) // 2))
        draw.text((x + 9, y + 6), name, fill="white", font_size=17)
    page.save(out, quality=93)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--neighbors", type=int, default=5)
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    folder = Path(".")
    records = catalog(folder)
    targets = list(dict.fromkeys(str(int(i.lstrip("I"))) for i in args.ids))
    groupfile = folder / "groups.json"
    groups = json.loads(groupfile.read_text()) if groupfile.is_file() else []
    additional = related(records, targets, groups)[: args.neighbors]
    cameras = list(map(int, json.loads((folder / "cameras.json").read_text())))
    selected, _ = choose_frames(records, targets, cameras, args.views)
    print("Usable frames", selected)
    for k in targets + additional:
        print(records[k]["summary"])
    if args.out:
        sheet(folder, records, targets, selected, args.out)
