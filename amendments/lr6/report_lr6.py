"""Offline tabulation of the five experiments from verified numerical rows."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from paired import GUARDS, METHODS, VISUAL, compare, rows, service


def summarize(values):
    usable = [v for v in values if v is not None]
    return dict(
        total=len(values),
        available=len(usable),
        mean=float(np.mean(usable)) if usable else None,
        median=float(np.median(usable)) if usable else None,
    )


def requirements(result, rooms):
    """Numerical checks only. A passing interval cannot override a broken scene or missing evidence."""
    quality = result["jointly_scorable"]["release_minus_external"]
    guards = {**quality, "qualified_rate": result["qualified_rate"]}

    def bound(row, limit, upper=False):
        if row is None or row["estimate"] is None or row["ci95"] is None:
            return None
        if upper:
            return row["ci95"][1] < limit
        return row["ci95"][0] > limit

    coverage = result["coverage"]
    eligible = sum(r["qc"].get("reference", {}).get("observable", 0) > 0 for r in rooms.values())
    recall = guards["observable_arkit_iou25_recall"]
    latency = result["jointly_qualified"]["median_paired_time_reduction"]
    return dict(
        all_production_metered=all(m["metered"] == len(rooms) for m in result["methods"].values()),
        coverage_by_source={k: v["paired"] >= 0.8 * v["total"] for k, v in coverage.items()},
        arkit_observable_coverage=recall["n"] >= 0.8 * eligible if eligible else None,
        quality={
            k: (
                bound(guards[k], margin, True)
                if k == "lpips_increase"
                else bound(guards[k], -margin)
            )
            for k, margin in GUARDS.items()
        },
        cost=bound(result["cost_per_qualified_reduction"], 0.06),
        time=bound(latency, 0.08),
    )


def breakdown(pairs, rooms):
    groups = {}
    for source in sorted({r["source"] for r in rooms.values()}):
        keys = [k for k, r in rooms.items() if r["source"] == source]
        table = {}
        for method in METHODS:
            arm = [pairs[k][method] for k in keys if method in pairs[k]]
            good = [row for row in arm if row["scored"]]
            worst = min(good, key=lambda r: r["depth_fraction"], default={})
            table[method] = dict(
                service=service(arm),
                failed=[r["room"] for r in arm if not r["scored"]],
                worst_scored_depth_room=worst.get("room"),
                distribution={
                    key: summarize(
                        [r.get(key) if key != "cost" or r["meter_complete"] else None for r in arm]
                    )
                    for key in ["seconds", "cost", *GUARDS, *VISUAL, "laser_f1"]
                    if key != "qualified_rate"
                },
            )
        groups[source] = table
    return groups


def differences(table, baseline):
    """Signed changes relative to the same room's reference. Never score a missing artifact."""
    contrasts = {}
    for name, group in table.items():
        reference = group[baseline]
        contrasts[name] = {}
        for arm, trial in group.items():
            if arm == baseline:
                continue
            diff = {}
            for key in (
                "seconds",
                "cost",
                "scored",
                "qualified",
                *GUARDS,
                *VISUAL,
                "still_observable",
            ):
                if key == "qualified_rate":
                    continue
                before, after = reference.get(key), trial.get(key)
                if key == "cost" and not (reference["meter_complete"] and trial["meter_complete"]):
                    after = None
                diff[key] = after - before if before is not None and after is not None else None
            contrasts[name][arm] = dict(
                reference_scored=reference["scored"],
                trial_scored=trial["scored"],
                outcome=trial.get("candidate", "failed"),
                change=diff,
            )
    return contrasts


def scaling(pairs, rooms):
    rows = []
    for key, meta in rooms.items():
        qc = meta["qc"]
        ref = qc.get("reference", {})
        for arm, row in pairs[key].items():
            rows.append(
                dict(
                    room=key,
                    method=arm,
                    source=meta["source"],
                    training_views=qc["modeling"],
                    path_m=qc["trajectory_length_m"],
                    labeled=ref.get("total"),
                    observable=ref.get("observable"),
                    seconds=row["seconds"],
                    estimated_usd=row["cost"] if row["meter_complete"] else None,
                    qualified=row["qualified"],
                    depth_fraction=row.get("depth_fraction"),
                    ssim_y=row.get("ssim_y"),
                    lpips=row.get("lpips_increase"),
                )
            )
    return rows


def report(study, rooms):
    main = rows(study, "pairs")
    paired = {k: r for k, r in main.items() if "external" in r}
    if set(main) != set(rooms) or len(main) != 24 or len(paired) != 6:
        raise ValueError("Expected all 24 release rooms and the six authorized pairs")
    pair_rooms = {k: rooms[k] for k in paired}
    original = compare(paired, pair_rooms)
    clean = {k: v for k, v in pair_rooms.items() if not v["flags"]}
    audit = compare({k: main[k] for k in clean}, clean)
    by_sensor = {k: main[k] for k in rooms if rooms[k]["location"].startswith("kinect-upright/")}
    costs = list(study["attempts"].values())
    reviews = list(study["assessments"].values())
    return dict(
        registration=study["registration"],
        totals=dict(
            attempts=len(costs),
            metered=sum(x["meter_complete"] for x in costs),
            unique_responses=study["unique_responses"],
            observed_model_equivalent_usd=sum(x["model_equivalent_usd"] for x in costs),
            production_instance_estimate_usd=sum(x["instance_estimate_usd"] for x in costs),
            unique_assessments=len(reviews),
            review_model_equivalent_usd=sum(x["model_equivalent_usd"] for x in reviews),
            review_instance_estimate_usd=sum(x["instance_estimate_usd"] for x in reviews),
            aws_billed_usd=None,
        ),
        paired_rooms=sorted(paired),
        scope="Six paired attempts including failures. Descriptive only. Release summaries use all 24.",
        comparison=original,
        paired_diagnostics=requirements(original, pair_rooms),
        sensitivity=dict(unflagged=audit, kinect=by_sensor),
        ablation_minus_complete=differences(rows(study, "ablations"), "complete"),
        generalization=breakdown(main, rooms),
        scaling=scaling(main, rooms),
        perturbation_minus_clean=differences(rows(study, "robustness"), "clean"),
    )


def registered_report(study):
    root = Path(__file__).resolve().parent
    for name in ("lr6.py", "measure_lr6.py", "rows_lr6.py", "report_lr6.py"):
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != study["scope_files"][name]:
            raise ValueError(f"Use the six-room revision of {name}")
    benchmark = root / "method/benchmark"
    for name in ("candidate-inputs.json", "evaluation.json", "paired.py", "study_report.py"):
        path = benchmark / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != study["analysis_files"][name]:
            raise ValueError(f"Use the registered version of {name}")
    rooms = json.loads((benchmark / "candidate-inputs.json").read_text())["rooms"]
    return report(study, rooms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = registered_report(json.loads(args.study.read_text()))
    text = json.dumps(result, allow_nan=False, indent=2)
    if args.output.exists() and args.output.read_text() != text:
        raise ValueError("Different report at the requested path")
    args.output.write_text(text)
    print(result["totals"])
