"""Read sealed decisions, then score fixed P0 surfaces, boxes and review targets."""

import sys
import numpy as np

from checkpoint import atomic_json, digest, valid_index
from finish import read
import repair_nodes
from object_audit import dirs, getm, names, out, scene, ROOT


def geometry(folder, sha):
    data = read(folder / "verified.json")
    if (
        data["sha"] != sha
        or digest(folder / "verified.json") != read(folder / "evidence.json")["files"]["verified.json"]
    ):
        raise ValueError("Mismatched geometry")
    return {v["name"]: v for v in data["objects"].values()}


def proposal(folder, base, review):
    decision = folder / "targeted.json"
    if not decision.exists():
        if not (folder / "no-repair.json").exists():
            raise ValueError("Missing decision")
        return dict(seconds=0, changed=[], added=[])
    r = read(decision)
    gate = read(folder / "targeted-decision.json")
    model = folder / "jobs/targeted/work/candidate.glb"
    if gate["candidate"] != digest(model) or gate["draft"] != review["model"]:
        raise ValueError("Proposal changed")
    meshes = base
    if gate["candidate"] != gate["draft"]:
        role = "targeted-quality" if gate["keep"] else "candidate-quality"
        meshes = geometry(folder / "run/results" / role, gate["candidate"])
    if not base.keys() <= meshes.keys():
        raise ValueError("Proposal lost original identities")
    changes = [k for k, v in base.items() if repair_nodes.geometry(v, meshes[k])[1]]
    return dict(
        seconds=r["end"] - r["start"], changed=changes, added=sorted(meshes.keys() - base.keys())
    )


def evaluate(i, fresh):
    name = names[i]
    room = ROOT / name
    sealed = room / ("fresh.json" if fresh else "accepted.json")
    proof = read(sealed)
    if proof["room"] != name or not valid_index(ROOT, proof["files"]):
        raise ValueError("Evidence changed since acceptance")
    original = dirs(i)
    ref = original["P"]
    split = read(ref / "split.json")
    raw = ref / "raw"
    frames = split["review_frames"]
    folders = dict(N=original["N"], B=room / "guided-old")
    if "guided" in proof["scores"]:
        folders.update(P=ref, G=room / "guided", S=room / "repair")
    if fresh:
        folders.update(
            P=ROOT / "runs" / (name + "-routed"),
            N=room / "draft",
            B=room / "guided-new",
            U=room / "autonomous",
        )
    data = {}
    endpoints = {}
    for k in "PNGSBU":
        if k not in folders:
            continue
        path = folders[k]
        m = getm(path)
        if m["split"] != digest(ref / "split.json") or m["scene"] != name:
            raise ValueError("Different test split")
        parent = "P" if k in "GS" else "N"
        if k not in "PN" and m["sha256"] == endpoints[parent]["sha"]:
            data[k] = data[parent]
        else:
            data[k] = scene(path, m, frames)
        boxes = {}
        if "boxes" in m:
            b = m["boxes"]
            boxes = {
                u: [
                    b["category"][u],
                    *(b[t]["observed"]["matches"].get(u) is not None for t in ("0.25", "0.5")),
                ]
                for u in b["observable_clean_ids"]
            }
        endpoints[k] = dict(
            sha=m["sha256"],
            boxes=boxes,
            LPIPS=m["lpips"]["mean"],
            CD=m["surface"]["chamfer_mm"],
            D=m["held"]["within_50mm"]["mean"] * 100,
            views={f: [x, m["frames"][f]["within_50mm"] * 100] for f, x in m["lpips"]["frames"].items()},
        )
    proposals = {}
    targets = {}
    for k in "GSBU":
        if k not in data:
            continue
        parent = "P" if k in "GS" else "N"
        base = geometry(data[parent]["folder"], endpoints[parent]["sha"])
        review = read(folders[k] / "jobs/review/review.json")
        flags = repair_nodes.mentioned(review, base)
        record = proposal(folders[k], base, review)
        record.update(
            flagged=sorted(flags), nodes=len(base), review=digest(folders[k] / "jobs/review/review.json")
        )
        proposals[k] = record
        targets[parent] = [j for j, v in data[parent]["ids"].items() if v in flags]
    prior_seconds = {}
    if not fresh:
        for arm, code in (("G", "G"), ("S", "S"), ("B", "U")):
            if arm not in data:
                continue
            old = read(original[code] / "targeted.json")
            prior_seconds[arm] = old["end"] - old["start"]
        # The other half of the original unplanned pair was already judged and billed.
        previous = original["U"]
        review = read(previous / "jobs/review/review.json")
        base = geometry(data["N"]["folder"], endpoints["N"]["sha"])
        record = proposal(previous, base, review)
        record.update(
            flagged=proposals["B"]["flagged"],
            nodes=len(base),
            review=digest(previous / "jobs/review/review.json"),
        )
        if record["review"] != proposals["B"]["review"]:
            raise ValueError("Different frozen unplanned critiques")
        proposals["U"] = record
        original_outcome = getm(previous)
        if original_outcome["sha256"] == endpoints["N"]["sha"]:
            data["U"] = data["N"]
        else:
            data["U"] = scene(previous, original_outcome, frames)
    # Reruns are compared on exactly the same underlying object/point set.
    labels = np.load(out / f"conf{i}.npz")
    rows = []
    region = {}
    for f in frames:
        if not valid_index(raw, split["frame_files"][str(f)]):
            raise ValueError("Changed camera evidence")
        valid, pixels, maps = repair_nodes.projected_maps(raw, f, list(data.values()))
        lab = labels[str(f)]
        per_frame = {}
        for j, count in zip(*np.unique(lab, return_counts=True)):
            if not j:
                continue
            mask = lab == j
            assert count >= 25 and valid[mask].all()
            area = int(pixels[mask].sum())
            per_frame[int(j)] = [
                int(count),
                area,
                {
                    k: [int(ok[mask].sum()), round(err[mask].sum(), 2)]
                    for k, (_, ok, err) in zip(data, maps)
                },
            ]
        rows.append([int(f), per_frame])
        mp = dict(zip(data, maps))
        for a, b in ("GS", "BU"):
            if b not in mp:
                continue
            p = "P" if a == "G" else "N"
            mask = np.isin(mp[p][0], targets[p])
            rgb = mp[a][2] - mp[b][2]
            depth = mp[a][1].astype(int) - mp[b][1].astype(int)
            region.setdefault(a + b, []).append(
                [
                    int(f),
                    float(pixels[mask].sum() / pixels.sum()),
                    float(rgb[mask].sum() / pixels.sum()),
                    float(rgb[~mask].sum() / pixels.sum()),
                    float(depth[mask].sum() / valid.sum()),
                    float(depth[~mask].sum() / valid.sum()),
                ]
            )
    timing = {"prior_edit": prior_seconds}
    if fresh:
        for k in ("P", "N"):
            timing[k] = read(folders[k] / "delivery.json")["costs"]["elapsed_s"]
        shared = [room / (s + "-dispatch.json") for s in ("screen", "materials", "meshes")]
        review = read((ROOT / "runs" / (name + "-routed-targeted")) / "accounting.json")
        timing["P_review"] = review["common_review"]["elapsed_s"] + sum(
            read(p)["end"] - read(p)["start"] for p in shared if p.exists()
        )
        timing["N_review"] = (
            read(folders["U"] / "selected.json")["timestamp"]
            - read(folders["U"] / "started.json")
            - proposals["U"]["seconds"]
        )
    proof.pop("files")
    q = dict(
        name=name,
        acceptance=digest(sealed),
        proof=proof,
        timing=timing,
        endpoints=endpoints,
        proposals=proposals,
        regions=region,
        rows=rows,
    )
    result = out / (("fresh" if fresh else "frozen") + str(i) + ".json")
    atomic_json(result, q)
    print(result.name, digest(result), list(data), len(rows))


if __name__ == "__main__":
    for key in sys.argv[2:]:
        evaluate(int(key), sys.argv[1] == "fresh")
