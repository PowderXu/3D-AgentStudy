"""Screen different ARKitScenes visits for repeated views using only modeling cameras."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import cv2
import numpy as np
from track import relative
from fetch import VISITS


def signatures(folder):
    split = json.loads((folder / "input-split.json").read_text())
    detector = cv2.SIFT_create(nfeatures=300)
    frames = []
    for i in split["model_frames"]:
        gray = cv2.imread(str(folder / f"frame_{i:05}.jpg"), cv2.IMREAD_GRAYSCALE)
        gray = cv2.resize(gray, (256, 192), interpolation=cv2.INTER_AREA)
        depth = cv2.imread(str(folder / f"depth_{i:05}.png"), cv2.IMREAD_UNCHANGED)
        record = json.loads((folder / f"frame_{i:05}.json").read_text())
        k = np.array(record["intrinsics"]).reshape(3, 3)
        k[:2] /= 7.5
        mask = (depth > 100).astype(np.uint8)
        keys, descriptors = detector.detectAndCompute(gray, mask)
        if len(keys) < 16:
            continue
        uv = np.array([point.pt for point in keys])
        u, v = np.rint(uv).astype(int).T
        z = depth[v, u] / 1000
        xyz = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(k).T * z[:, None]
        x, y, w, h = record["valid_rect_depth"]
        thumbnail = cv2.resize(gray[y : y + h, x : x + w], (16, 12), interpolation=cv2.INTER_AREA)
        f = thumbnail.astype(float).ravel()
        frames.append((i, descriptors, xyz, (f - f.mean()) / max(f.std(), 1)))
    if len(frames) < 16:
        raise ValueError(f"Insufficient distinctive frames for {folder}")
    return frames


def compare(a, b):
    sim = np.stack([f[3] for f in a]) @ np.stack([f[3] for f in b]).T
    # Check both directions to avoid concentrating all matches in one area.
    pairs = {(i, int(j)) for i, row in enumerate(sim) for j in np.argsort(-row)[:3]}
    pairs.update((int(i), j) for j, row in enumerate(sim.T) for i in np.argsort(-row)[:3])
    matches = []
    for i, j in sorted(pairs):
        result = relative(a[i], b[j])
        if result is not None:
            matches.append([a[i][0], b[j][0], result[1], round(1000 * result[2], 2)])
    return dict(tested=len(pairs), matches=matches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reserve", help="Screen an additional visit against all original candidates")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    scans = {n: signatures(args.root / "converted/arkit" / n) for n in VISITS}
    scans["dev"] = signatures(args.root / "dev/converted")
    if args.reserve:
        if args.reserve in VISITS or not args.reserve.isdigit():
            raise ValueError("Expected an additional numeric video ID")
        scans[args.reserve] = signatures(args.root / "converted/arkit" / args.reserve)
    control = compare(scans["dev"][::2], scans["dev"][1::2])
    if len(control["matches"]) < 10:
        raise RuntimeError("Could not find enough matches between disjoint development views")
    results = {
        a + "-" + b: compare(scans[a], scans[b])
        for a, b in combinations(scans, 2)
        if not args.reserve or b == args.reserve
    }
    print(len(results), sum(r["tested"] for r in results.values()), len(control["matches"]))
    print([pair for pair, v in results.items() if v["matches"]])
    report = dict(
        disjoint_dev_matches=control["matches"],
        eligible_frames={k: len(v) for k, v in scans.items()},
        pairs=results,
    )
    args.output.write_text(json.dumps(report, indent=2))
