"""Verify the archived study and print the paper's main contrasts without running agents."""

import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
RESULTS = Path("outputs/replicate-01")
METHODS = {
    "V": "Vanilla Agent",
    "P": "Planned draft",
    "N": "Unplanned draft",
    "G": "Planned + Guided",
    "S": "Planned + Self",
    "B": "Unplanned + Guided",
    "U": "Unplanned + Self",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def regenerate(work):
    """Leave derived tables out of the temporary copy so stale outputs cannot pass."""
    expected = []
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = Path(name)
        if sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed study file: {path}")
        if path.parent == RESULTS and path.suffix == ".csv":
            expected.append(path)
        else:
            (work / path.parent).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, work / path)

    # These modules resolve their inputs relative to their own location.
    (work / "comparisons").mkdir()
    for name in ("blind_sample", "replicate_tables", "verify_objects"):
        path = Path("comparisons") / f"{name}.py"
        shutil.copyfile(ROOT / path, work / path)
    for script in ("blind_sample", "replicate_tables"):
        subprocess.run([sys.executable, "-B", f"comparisons/{script}.py"], cwd=work,
                       check=True, stdout=subprocess.DEVNULL)

    for path in expected:
        if read_csv(work / path) != read_csv(ROOT / path):
            raise ValueError(f"Regenerated rows differ in {path}")
    print(f"Verified the data manifest and regenerated {len(expected)} CSV tables.")


def four_workflows():
    print("\nRQ1 | Set A, three selected rooms (Table 3)")
    print(f"{'Workflow':22}    D (%)       F1   CD (mm)    LPIPS")
    labels = {"vanilla": "Vanilla Agent", "object-wise": "Object-wise",
              "3d-feedback": "3D feedback", "planned-guided": "Planned + Guided"}
    rooms = ("arkit-42444953", "mushroom-honka", "replica-room1")
    for key, label in labels.items():
        records = [json.loads((ROOT / "measurements" / r / f"{key}.json").read_text())
                   for r in rooms]
        depth = mean(r["held"]["within_50mm"]["mean"] for r in records)
        f1 = mean(r["surface"]["f1"] for r in records)
        cd = mean(r["surface"]["chamfer_mm"] for r in records)
        lpips = mean(r["lpips"]["mean"] for r in records)
        print(f"{label:22} {100*depth:8.2f} {f1:8.3f} {cd:9.2f} {lpips:8.4f}")


def first_builds(folder):
    rows = [r for r in read_csv(folder / "paths.csv") if r["round"] == "1"]
    rooms = sorted({r["room"] for r in rows})
    paths = {(r["room"], r["method"]): r for r in rows}
    if len(rooms) != 9 or len(rows) != 63 or len(paths) != 63:
        raise ValueError("Expected seven first-build paths in each of nine rooms")

    print("\nNine rooms | Quality means and standalone resource totals (Table 7)")
    print(f"{'Path':22}    LPIPS   CD (mm)    D (%)   Minutes   Credits")
    totals = {}
    for key, label in METHODS.items():
        values = {}
        for field in ("LPIPS", "CD", "D", "minutes", "credits"):
            aggregate = sum if field in ("minutes", "credits") else mean
            values[field] = aggregate(float(paths[r, key][field]) for r in rooms)
        totals[key] = values
        print(f"{label:22} {values['LPIPS']:8.5f} {values['CD']:9.2f} {values['D']:8.2f}"
              f" {values['minutes']:9.1f} {values['credits']:9.2f}")

    print("\nPost hoc | Unplanned draft relative to Vanilla Agent (Table S12)")
    for k in ("LPIPS", "minutes", "credits"):
        print(f"  {k}: {100*(totals['N'][k]/totals['V'][k]-1):+.1f}%")
    both = sum(all(float(paths[r, "N"][m]) < float(paths[r, "V"][m])
                   for m in ("LPIPS", "CD")) for r in rooms)
    print(f"  Lower LPIPS and CD together in {both}/9 rooms.")
    return rooms


def regional_comparisons():
    # The original paired table keeps its historical Chinese labels.
    rows = read_csv(ROOT / "outputs/object-audit-nine/paired.csv")
    print("\nRegional comparisons | Joint depth and color changes")
    for label, method, baseline in (
        ("Planned + Guided vs Vanilla Agent", "3DHome · Guided", "Vanilla Agent"),
        ("Planned vs Unplanned draft", "规划初稿", "无规划初稿"),
    ):
        pairs = [r for r in rows if r["比较配置"] == method and r["参考配置"] == baseline]
        if len(pairs) != 169 or len({(r["房间"], r["清单ID"]) for r in pairs}) != 169:
            raise ValueError(f"Expected 169 distinct regions for {label}")
        counts = Counter(r["2pp和5%门槛"] for r in pairs)
        print(f"  {label}: {counts['两项改善']} gains, {counts['两项退步']} losses")


def assets():
    print("\nRQ2 | Distinct mesh sources (Table 6)")
    rows = read_csv(ROOT / "asset-traces.csv")
    for key, source in (("P", "observed"), ("N", "observed"), ("P", "atlas")):
        group = [r for r in rows if r["draft"] == key and r["input"] == source]
        print(f"  {METHODS[key]}, {source}: {len(group)} generated", end="")
        for stage in ("draft", "guided", "self"):
            if source == "atlas" and stage == "draft":
                continue
            count = sum(int(r[f"{stage}_max_matched_faces"]) > 0 for r in group)
            print(f", {stage} {count}", end="")
        print()


def repairs(folder, rooms):
    print("\nRQ3 | Joint regional gains and losses against the same draft (Table 8)")
    gaps = {(r["room"], r["method"]): float(r["proposal_gap"])
            for r in read_csv(folder / "targets.csv") if r["round"] == "1"}
    counts = Counter((r["room"], r["method"], r["joint"])
                     for r in read_csv(folder / "local-effects.csv") if r["round"] == "1")
    outcomes = Counter()
    for guided, autonomous in (("G", "S"), ("B", "U")):
        for method in (guided, autonomous):
            gains = sum(counts[r, method, "gain"] for r in rooms)
            losses = sum(counts[r, method, "loss"] for r in rooms)
            print(f"  {METHODS[method]}: {gains} gains, {losses} losses")
        for r in rooms:
            if gaps[r, guided] > gaps[r, autonomous]:
                delta = counts[r, guided, "gain"] - counts[r, autonomous, "gain"]
                outcomes["more" if delta > 0 else "fewer" if delta < 0 else "equal"] += 1
    print(f"  Larger Guided targeting gap in {sum(outcomes.values())}/18 pairs."
          f" More joint gains in {outcomes['more']}, equal in {outcomes['equal']},"
          f" fewer in {outcomes['fewer']}.")


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        work = Path(temp)
        regenerate(work)
        four_workflows()
        rooms = first_builds(work / RESULTS)
        regional_comparisons()
        assets()
        repairs(work / RESULTS, rooms)
    print("\nReview sensitivity | Set A only (Appendix S)", flush=True)
    subprocess.run([sys.executable, "-B", str(ROOT / "judge_consistency.py")], check=True)
