"""Compare equal numbers of training images without reading review images or model outcomes."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runner"))
from checkpoint import digest
from tools.evidence import catalog, choose_frames, views, related


def measure(folder, count=5):
    work = folder / "jobs/room/work"
    hashes = json.loads((work.parent / "input.json").read_text())
    for name in ("cameras.json", "objects.txt", "observations.json"):
        if digest(work / name) != hashes[name]:
            raise ValueError(f"Changed editor evidence {name}")
    records = catalog(work)
    cameras = list(map(int, json.loads((work / "cameras.json").read_text())))
    split = json.loads((folder / "split.json").read_text())
    if cameras != split["model_frames"] or set(cameras) & set(split["review_frames"]):
        raise ValueError("Training camera leak")
    if not all(views(x).issubset(cameras) for x in records.values()):
        raise ValueError("Mask outside modeling subset")
    evenly_spaced = [cameras[i] for i in np.linspace(0, len(cameras) - 1, count, dtype=int)]
    greedy, _ = choose_frames(records, records, cameras, count)
    first = list(records)

    def report(cells):
        _, hits = choose_frames(records, first, cameras, len(cells), cells)
        return dict(frames=cells, observed=len(hits), multiple=sum(n >= 2 for n in hits.values()))

    groups = json.loads((work / "groups.json").read_text())
    lines = []
    direct = []
    for key in first:
        neighborhood = [key, *related(records, [key], groups)[:5]]
        lines.append(sum(len(records[k]["summary"].encode()) + 1 for k in neighborhood))
        direct.append(len(views(records[key])))
    return dict(
        editor_packet=digest(work.parent / "input.json"),
        candidates=len(records),
        with_observations=sum(n > 0 for n in direct),
        uniform=report(evenly_spaced),
        selected=report(greedy),
        full_table_bytes=(work / "objects.txt").stat().st_size,
        median_six_row_bytes=float(np.median(lines)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({folder.name: measure(folder) for folder in args.folders}, indent=2))
