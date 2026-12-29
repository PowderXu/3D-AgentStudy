"""Freeze the human validation set from round one before inspecting new outcomes."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random

BASE = Path(__file__).resolve().parents[1] / "outputs"
SOURCES = BASE / "object-audit-nine"
SEED = 20261226


def sample_controls(candidates, rows, count, rng):
    # Balance rooms first, then categories. Randomize ties and items within each stratum.
    rooms = Counter()
    kinds = Counter()
    sample = []
    pool = sorted(candidates)
    rng.shuffle(pool)
    for _ in range(count):
        item = min(pool, key=lambda k: (rooms[k[0]], kinds[rows[k][3]]))
        pool.remove(item)
        sample.append(item)
        rooms[item[0]] += 1
        kinds[rows[item][3]] += 1
    return sample


def select():
    rng = random.Random(SEED)
    with (SOURCES / "paired.csv").open(encoding="utf-8-sig") as f:
        pairs = defaultdict(dict)
        for row in list(csv.reader(f))[1:]:
            pairs[row[8], row[9]][row[0], row[1]] = row
    g = pairs["3DHome · Guided", "规划初稿"]
    s = pairs["规划 + Self", "规划初稿"]
    direct = pairs["3DHome · Guided", "规划 + Self"]
    u = pairs["无规划 + Self", "无规划初稿"]
    assert g.keys() == s.keys() == direct.keys() == u.keys() and len(g) == 169
    both = {"两项改善", "两项退步"}
    clear = {k for k in g if {g[k][7], s[k][7]} & both}
    extra = {k for k in g if direct[k][7] in both | {"方向相反"}} - clear
    crossed = {k for k in u if u[k][-1] in {"从未达标到达标", "从达标到未达标"}}
    small = {k for k in g if all(d[k][7] == "两项均未过阈值" for d in (g, s, direct))}
    controls = sample_controls(small, g, 14, rng)
    u_controls = sample_controls(u.keys() - crossed, u, 9, rng)
    strata = [
        ("P", "joint", sorted(clear)),
        ("P", "contrast", sorted(extra)),
        ("P", "control", controls),
        ("N", "crossing", sorted(crossed)),
        ("N", "control", u_controls),
    ]
    assert [len(v) for _, _, v in strata] == [50, 8, 14, 15, 9]
    views = defaultdict(list)
    with (SOURCES / "views.csv").open(encoding="utf-8-sig") as f:
        for r in list(csv.reader(f))[1:]:
            views[r[0], r[1]].append((-int(r[3]), int(r[2])))
    cases = []
    for draft, group, items in strata:
        for k in items:
            frames = [f for neg, f in sorted(views[k])[:3] if neg <= -25]
            assert len(set(frames)) == 3
            cases.append(
                dict(room=k[0], item=int(k[1]), kind=g[k][3], draft=draft, group=group, frames=frames)
            )
    assert len({(c["room"], c["item"], c["draft"]) for c in cases}) == 96
    hashes = {
        f: hashlib.sha256((SOURCES / f).read_bytes()).hexdigest() for f in ("paired.csv", "views.csv")
    }
    return dict(seed=SEED, sources=hashes, cases=cases)


if __name__ == "__main__":
    dest = BASE / "replicate-01"
    dest.mkdir(exist_ok=True)
    sample = select()
    path = dest / "sample.json"
    if path.exists() and json.loads(path.read_text()) != sample:
        raise ValueError("Sample has already been sealed")
    path.write_text(json.dumps(sample, indent=2))
    print(hashlib.sha256(path.read_bytes()).hexdigest(), Counter(x["room"] for x in sample["cases"]))
