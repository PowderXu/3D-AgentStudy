"""Reproduce the nine-room object audit from the original measured archives.

Use the original modeling inventory as the common coordinate system, including
for independent rebuilds. Never derive masks or choose cameras from new results.
"""

import csv
import json
import sys
from collections import Counter
from time import monotonic

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

import repair_nodes
from unplanned_repair import ROOT, STUDY as study
from finish import read
from checkpoint import digest

out = ROOT / "objects"


names = [
    "arkit-42444953",
    "mushroom-honka",
    "replica-room1",
    "arkit-47430023",
    "mushroom-coffee_room",
    "replica-room0",
    "arkit-48018375",
    "arkit-41069021",
    "mushroom-olohuone",
]


def dirs(i):
    n = names[i]
    f = study / (
        ["trio-04", "trio-05b", "trio-05b"][i] if i < 3 else ("expand-01" if i < 6 else "expand-02")
    )
    sub = study / "ablate-01" / n if i < 3 else f / n
    v = (
        study / "comparisons/vanilla-7beff4ab/paired-six" / (n + "-vanilla")
        if i < 3
        else f / "runs" / (n + "-vanilla")
    )
    if i == 1:
        v = study / "recovery" / (n + "-vanilla")
    if i == 3:
        v = f / n / "first"
    paths = dict(
        P=f / "runs" / (n + "-routed"),
        V=v,
        G=study / "trio-v9" / n / "repair" if i < 3 else f / n / "guided",
        S=sub / "repair",
        N=sub / "draft",
        U=study / "self-six-01" / n / "repair" if i < 6 else f / n / "autonomous",
    )
    if i < 3:
        paths.update(
            O=study / "formal" / ("lr-" + n),
            F=study
            / ("comparisons/trio-aha-review" if i == 0 else "comparisons/trio-aha")
            / n
            / "assessment",
        )
    return paths


def getm(path):
    return next(
        (
            read(p)
            for p in [
                path / "measurement.json",
                study / "trio-04/runs" / (path.name + "-measurement.json"),
                path.with_name(path.name + "-measurement.json"),
                study / "formal/measurements" / (path.name + ".json"),
            ]
            if p.exists()
        ),
        {},
    )


def num(s):
    return int(s) if not s.startswith("S") else 1000 + int(s[1:])


def scene(p, m, frames):
    fd = p / "run/results" / m["endpoint"]
    assert digest(fd / "evidence.json") == m["evidence"]
    proof = read(fd / "evidence.json")
    assert proof["inputs"]["model"] == m["sha256"] and proof["inputs"]["split"] == m["split"]
    for file in ["rays.npz", "verified.json"] + ["frame-%s.png" % f for f in frames]:
        assert digest(fd / file) == proof["files"][file], file
    a = np.load(fd / "rays.npz")
    assert str(a["sha256"]) == m["sha256"]
    rays = {
        int(f): (j, d.astype("i")) for f, j, d in zip(a["frames"], a["ids"], a["depth"]) if f in frames
    }
    assert len(rays) == len(frames) == 20
    ids = {num(k): v["name"] for k, v in read(fd / "verified.json")["objects"].items()}
    ids[0] = ""
    return dict(folder=fd, rays=rays, frames=m["frames"], ids=ids)


def cam(raw, f):
    b = read(raw / f"frame_{f:05}.json")
    t = np.array(b["cameraPoseARFrame"]).reshape(4, 4) @ np.diag([1, -1, -1, 1])
    k = np.array(b["intrinsics"]).reshape(3, 3) / 7.5
    d = np.array(Image.open(raw / f"depth_{f:05}.png"), float) / 1000
    ok = (np.array(Image.open(raw / f"conf_{f:05}.png")) >= 2) & (d > 0.1) & (d < 5)
    return t[:3, 3], t[:3, :3], k, d, ok


def occlusion(raw, frames, clouds, L):
    vs = np.zeros((L, 3), int)
    ids = np.concatenate([np.full(min(512, len(x)), j, int) for j, x in clouds.items()])
    pts = np.vstack(
        [x[np.linspace(0, len(x) - 1, min(512, len(x)), dtype=int)] for x in clouds.values() if len(x)]
    )
    for f in frames:
        eye, R, k, d, ok = cam(raw, f)
        x, y, z = ((pts - eye) @ R).T
        u = np.rint(x * k[0, 0] / np.maximum(0.001, z) + k[0, 2]).astype(int)
        v = np.rint(y * k[1, 1] / np.maximum(0.001, z) + k[1, 2]).astype(int)
        good = (z > 0.1) & (z < 5) & (u >= 0) & (u < 256) & (v >= 0) & (v < 192)
        a, b, j, c = u[good], v[good], ids[good], z[good]
        order = np.lexsort((c, j * 49152 + b * 256 + a))
        codes = (j * 49152 + b * 256 + a)[order]
        pick = order[np.diff(codes, prepend=-1) != 0]
        q = pick[ok[b[pick], a[pick]]]
        dd = c[q] - d[b[q], a[q]]
        for ii, th in enumerate([-99, 0.10, 0.20]):
            vs[:, ii] += np.bincount(j[q[dd > th]], minlength=L)
    return vs.tolist()


def refmask(raw, f, trees):
    eye, R, k, d, ok = cam(raw, f)
    v, u = np.nonzero(ok)
    w = (
        np.column_stack(((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones(len(v))))
        * d[v, u, None]
    ) @ R.T + eye
    first = np.full(len(w), np.inf)
    second = first.copy()
    label = np.zeros(len(w), "i")
    # Query only points inside each expanded bounding box.
    axes = [np.argsort(w[:, a]) for a in range(3)]
    orders = [w[t, a] for a, t in enumerate(axes)]
    for j, tree in trees.items():
        ranges = [
            np.searchsorted(q, [tree.mins[a] - 0.056, tree.maxes[a] + 0.056])
            for a, q in enumerate(orders)
        ]
        a = min(range(3), key=lambda b: ranges[b][1] - ranges[b][0])
        l, r = ranges[a]
        idx = axes[a][l:r]
        for b in range(3):
            if b != a:
                idx = idx[(w[idx, b] >= tree.mins[b] - 0.056) & (w[idx, b] <= tree.maxes[b] + 0.056)]
        if len(idx) == 0:
            continue
        dist = tree.query(w[idx], distance_upper_bound=0.056)[0]
        win = dist < first[idx]
        second[idx] = np.where(win, first[idx], np.minimum(second[idx], dist))
        label[idx[win]] = j
        first[idx[win]] = dist[win]
    H = np.zeros(d.shape, np.uint16)
    H[v, u] = np.where((first <= 0.05) & (second > first + 0.005), label, 0)
    D = np.ones(d.shape, float)
    D[v, u] = first
    return np.rot90(H, -1), np.rot90(D, -1)


def setup(i):
    paths = dirs(i)
    p = paths["P"]
    split = read(p / "split.json")
    frames = split["review_frames"]
    assert not set(frames) & set(split["model_frames"])
    raw = p / "raw"
    for f in frames + split["model_frames"]:
        for filename, sha in split["frame_files"][str(f)].items():
            if f in frames or not filename.endswith(".jpg"):
                assert digest(raw / filename) == sha
    a = p / "jobs/room/work"
    for filename in ("points.npz", "objects.txt", "observations.json"):
        assert digest(a / filename) == read(a.parent / "input.json")[filename]
    assert digest(a / "observations.json") == digest(paths["N"] / "jobs/room/work/observations.json")
    ms = {k: getm(path) for k, path in paths.items()}
    data = {}
    boxes = {}
    sources = {}
    look = {}
    for k, m in ms.items():
        assert m["split"] == digest(p / "split.json")
        sha = m["sha256"]
        if sha not in look:
            look[sha] = scene(paths[k], m, frames)
        data[k] = look[sha]
        sources[k] = [sha, m["held"]["within_50mm"]["mean"], str(data[k]["folder"].relative_to(study))]
        if "boxes" in m:
            b = m["boxes"]
            boxes[k] = {
                u: [b["category"][u]] + [b[th]["observed"]["matches"].get(u) for th in ["0.25", "0.5"]]
                for u in b["observable_clean_ids"]
            }
    return a, raw, data, split, sources, boxes


def run(i):
    t = monotonic()
    a, raw, data, split, sources, boxes = setup(i)
    obs = read(a / "observations.json")
    cloud = np.load(a / "points.npz")
    clouds = {int(j): cloud[j][:, [0, 2, 1]].astype(float) * [1, 1, -1] for j in cloud.files}
    assert set(cloud.files) == set(obs) and min(clouds) > 0
    L = max(clouds) + 1
    spans = {
        int(row.split("|")[0]): row.split("|")[-3]
        for row in (a / "objects.txt").read_text().splitlines()[1:]
    }
    meta = {
        int(j): [
            x["name"],
            x["kind"],
            spans[int(j)],
            len(clouds[int(j)]),
            sum(v.get("usable", False) or 0 for v in x["masks"].values()),
        ]
        for j, x in obs.items()
    }
    trees = {j: cKDTree(x) for j, x in clouds.items() if len(x)}
    occ = occlusion(raw, split["model_frames"], clouds, L)
    ids = {k: d["ids"] for k, d in data.items()}
    with (out / "edits.csv").open(encoding="utf-8-sig") as table:
        rows0 = [line for line in csv.reader(table) if line[0] == names[i]]
    target = {r[1] for r in rows0 if r[2:5] == ["1", "1", "0"]}
    named = {r[1] for r in rows0 if r[2] == "1"}
    assert named <= set(ids["P"].values())
    initial = [j for j, name in ids["P"].items() if name in named]
    assert target <= set(ids["P"].values()), target - set(ids["P"].values())
    byid = {k: [j for j, name in ids[k].items() if name in target] for k in "PGS"}
    rows = []
    images = []
    labels = {}
    for f in split["review_frames"]:
        valid, pixels, maps = repair_nodes.projected_maps(raw, f, list(data.values()))
        mp = dict(zip(data, maps))
        target_region = np.logical_or.reduce([np.isin(mp[k][0], byid[k]) for k in "PGS"])
        de = mp["G"][2] - mp["S"][2]
        dz = mp["G"][1].astype(int) - mp["S"][1].astype(int)
        images.append(
            [
                int(f),
                pixels[target_region].sum() / pixels.sum(),
                valid[target_region].sum() / valid.sum(),
                de[target_region].sum() / pixels.sum(),
                de[~target_region].sum() / pixels.sum(),
                dz[target_region].sum() / valid.sum(),
                dz[~target_region].sum() / valid.sum(),
            ]
        )
        area = np.isin(mp["P"][0], initial)
        images[-1].extend(
            [
                pixels[area].sum() / pixels.sum(),
                valid[area].sum() / valid.sum(),
                de[area].sum() / pixels.sum(),
                de[~area].sum() / pixels.sum(),
                dz[area].sum() / valid.sum(),
                dz[~area].sum() / valid.sum(),
            ]
        )
        h, dist = refmask(raw, f, trees)
        for rad in [20, 30, 50]:
            lab = np.where(dist <= rad / 1000, h, 0)
            if rad == 30:
                labels[str(f)] = lab
            assert not np.any(lab[~valid])

            def bc(x=None):
                return np.bincount(
                    lab.ravel(), weights=x.ravel() if x is not None else None, minlength=L
                )

            den = bc()
            rgbden = bc(pixels)
            hit = bc(target_region)
            scores = []
            for k, (mid, correct, err) in mp.items():
                counts = bc(correct)
                se = bc(err)
                vis = bc(mid > 0)
                scores.append((counts, se, vis))
            for j in np.where(den >= 25)[0]:
                if j == 0:
                    continue
                row = [rad, int(f), int(j), int(den[j]), int(rgbden[j]), int(hit[j])]
                for counts, se, vis in scores:
                    row.extend([int(counts[j]), round(se[j], 2), int(vis[j])])
                rows.append(row)
    print("done", i, len(meta), len(rows), len(images), round(monotonic() - t, 1), flush=True)
    np.savez_compressed(out / f"masks{i}.npz", **labels)
    (out / f"data{i}.json").write_text(
        json.dumps(
            dict(
                name=names[i],
                sources=sources,
                boxes=boxes,
                meta=meta,
                occ=occ,
                images=images,
                rows=rows,
                ids=ids,
            ),
            separators=(",", ":"),
        )
    )


def points(raw, f, conf=2):
    eye, R, k, d, ok = cam(raw, f)
    v, u = np.indices(d.shape)
    if conf == 1:
        ok = (np.array(Image.open(raw / f"conf_{f:05}.png")) >= 1) & (d > 0.1) & (d < 5)
    w = (
        np.stack(((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)), axis=-1)
        * d[:, :, None]
    ) @ R.T + eye
    return w, ok


def training(i, needed, split, raw, a):
    obs = read(a / "observations.json")
    clouds = np.load(a / "points.npz")
    v, u = np.indices((192, 256), dtype="f")
    ts = {j: [] for j in needed}
    for f in split["model_frames"]:
        ls = [j for j in needed if obs[str(j)]["masks"].get(str(f), {}).get("usable")]
        if not ls:
            continue
        w, ok = points(raw, f, 1)
        for j in ls:
            path = dirs(i)["P"] / "run/scan" / f"{j}-{f}.png"
            region = np.rot90(cv2.imread(str(path), 0), 1).astype("f") / 255
            vmask = cv2.remap(region, u * 7.5 - 0.5, v * 7.5 - 0.5, cv2.INTER_LINEAR)
            c = w[ok & (vmask > 0.6)]
            if len(c):
                ts[j].append(cKDTree(c))
    for j, trees in ts.items():
        combined = np.vstack([tree.data for tree in trees])
        assert np.allclose(combined[:, [0, 2, 1]] * [1, -1, 1], clouds[str(j)], atol=2e-6), (
            i,
            j,
            len(combined),
        )
    return ts


def strict(i):
    a, raw, data, split, sources, boxes = setup(i)
    labels = np.load(out / f"masks{i}.npz")
    old = read(out / f"data{i}.json")
    cnt = Counter(r[2] for r in old["rows"] if r[0] == 30)
    needed = [j for j, n in cnt.items() if n >= 3 and old["meta"][str(j)][1] != "shell"]
    ts = training(i, needed, split, raw, a)
    rows = []
    newlabs = {}
    hist = {}
    for f in split["review_frames"]:
        labels_f = labels[str(f)]
        w = np.rot90(points(raw, f)[0], -1)
        valid, pixels, maps = repair_nodes.projected_maps(raw, f, list(data.values()))
        d = np.rot90(np.array(Image.open(raw / f"depth_{f:05}.png"), dtype=int), -1)
        lab = np.zeros_like(labels_f)
        for j, trees in ts.items():
            y, x = np.where(labels_f == j)
            if len(x) < 25 or len(trees) < 2:
                continue
            dist = np.array([t.query(w[y, x], distance_upper_bound=0.061)[0] for t in trees])
            for th in (30, 60):
                ok = (dist <= th / 1000).sum(axis=0) >= 2
                if ok.sum() < 25:
                    continue
                aidx = (y[ok], x[ok])
                if th == 60:
                    lab[aidx] = j
                row = [th, int(f), j, int(ok.sum()), int(pixels[aidx].sum()), 0]
                for k, (mid, correct, se) in zip(data, maps):
                    row.extend(
                        [int(correct[aidx].sum()), round(se[aidx].sum(), 2), int((mid[aidx] > 0).sum())]
                    )
                    if th == 60:
                        counts, depth = hist.setdefault((j, k), (Counter(), np.zeros(4)))
                        m = mid[aidx]
                        ids, n = np.unique(m, return_counts=True)
                        counts.update({int(yy): float(zz / len(m)) for yy, zz in zip(ids, n)})
                        diff = data[k]["rays"][f][1][aidx] - d[aidx]
                        depth += [1, (diff > 100).mean(), (diff < -100).mean(), (m == 0).mean()]
                rows.append(row)
        newlabs[str(f)] = lab
    info = []
    for (j, k), (counts, h) in hist.items():
        key, size = counts.most_common(1)[0]
        info.append(
            [j, k, int(h[0]), int(key), round(size / h[0], 5), *np.round(h[1:] / h[0], 6).tolist()]
        )
    np.savez_compressed(out / f"conf{i}.npz", **newlabs)
    (out / f"conf{i}.json").write_text(json.dumps(dict(rows=rows, info=info), separators=(",", ":")))
    print(i, len(rows), flush=True)


def crops(i, demo=False):
    import tarfile
    from io import BytesIO

    meta = read(out / f"data{i}.json")
    labels = np.load(out / f"conf{i}.npz")
    raw = dirs(i)["P"] / "raw"
    cases = (
        [
            {"room": "replica-room0", "item": 86, "draft": "P", "frames": [975, 991, 960]},
            {"room": "replica-room0", "item": 89, "draft": "P", "frames": [1149, 1133, 1117]},
        ]
        if demo
        else read(out / "sample.json")["cases"]
    )
    tag = "demo" if demo else f"tiles{i}"
    guides = ROOT / names[i] / "guided-old"
    if not demo:
        selected = read(guides / "measurement.json")
        if selected["sha256"] == meta["sources"]["N"][0]:
            meta["sources"]["B"] = meta["sources"]["N"]
        else:
            report = scene(guides, selected, read(dirs(i)["P"] / "split.json")["review_frames"])
            meta["sources"]["B"] = [selected["sha256"], None, str(report["folder"].relative_to(study))]
    regions = {}
    with tarfile.open(out / (tag + ".tar"), "w") as tar:

        def put(name, payload):
            entry = tarfile.TarInfo(name)
            entry.size = len(payload)
            tar.addfile(entry, BytesIO(payload))

        for idx, case in enumerate(cases):
            if case["room"] != names[i]:
                continue
            for view, f in enumerate(case["frames"]):
                y, x = np.where(labels[str(f)] == case["item"])
                assert len(x) >= 25
                # Identical context in each column, with the reference ROI drawn in the UI.
                x0, x1 = np.percentile(x, [1, 99]) * 4.5
                y0, y1 = np.percentile(y, [1, 99]) * 4.5
                w = min(864, max(192, round(1.43 * max(x1 - x0 + 12, (y1 - y0 + 12) * 4 / 3))))
                h = round(w * 0.75)
                l = max(0, min(864 - w, round((x0 + x1) / 2) - w // 2))
                t = max(0, min(1152 - h, round((y0 + y1) / 2) - h // 2))
                name = f"{idx}-{view}"
                regions[name] = [
                    round(z, 5)
                    for z in [
                        max(0, (x0 - l - 5) / w),
                        max(0, (y0 - t - 5) / h),
                        min(1, (x1 - l + 5) / w),
                        min(1, (y1 - t + 5) / h),
                    ]
                ]
                for k in "RPGS" if case["draft"] == "P" else "RNBU":
                    if k == "R":
                        pic = (
                            Image.open(raw / f"frame_{f:05}.jpg")
                            .convert("RGB")
                            .resize((1152, 864), Image.Resampling.LANCZOS)
                        )
                    else:
                        pic = Image.open(study / meta["sources"][k][2] / f"frame-{f}.png").convert("RGB")
                    assert pic.size == (1152, 864)
                    tile = pic.transpose(Image.Transpose.ROTATE_270).crop((l, t, l + w, t + h))
                    tile.thumbnail((400, 300), Image.Resampling.LANCZOS)
                    buf = BytesIO()
                    tile.save(buf, "WEBP", quality=90)
                    put(f"{name}-{k}.webp", buf.getvalue())
        put("regions.json", json.dumps(regions).encode())
    print(tag, len(regions), (out / (tag + ".tar")).stat().st_size)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Archive verification requires assertions")
    for key in sys.argv[2:]:
        i = int(key)
        if sys.argv[1] == "audit":
            run(i)
            strict(i)
        elif sys.argv[1] == "demo" and i == 5:
            crops(i, True)
        elif sys.argv[1] == "crops":
            crops(i)
        else:
            raise ValueError("Unknown operation")
