"""Summarize clean release results and link independent modeling-view support."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import paired
from study_report import summarize

HERE = Path(__file__).resolve().parent


def scaling_snapshot():
    raw = (HERE / "arkit-scaling.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "2c2557492d03f51114fbc1d366d4496be5bd8a2796750a1a16849905799c14e5":
        raise ValueError("Changed ARKitScenes scaling snapshot")
    snapshot = json.loads(raw)
    guard = json.loads((HERE / "lr6/lr6.guard").read_text())
    if snapshot["registration"] != guard["registration"]:
        raise ValueError("Different scaling registration")
    cohort = (HERE.parent / "benchmark/candidate-inputs.json").read_bytes()
    if hashlib.sha256(cohort).hexdigest() != snapshot["cohort"]:
        raise ValueError("Different room registration")
    return snapshot, json.loads(cohort)["rooms"]


def depth_support(rooms, records):
    """Count modeling views per eligible box. Missing labels remain unknown."""
    eligible = {key for key, room in rooms.items() if room["source"] == "arkit"}
    if records.keys() != eligible:
        raise ValueError("Expected exactly the annotated ARKitScenes visits")
    support = dict.fromkeys(rooms)
    for key, record in records.items():
        qc = rooms[key]["qc"]
        reference = qc["reference"]
        rows = record["views_64px_and_peak_pixels"]
        if record["evidence"] != reference["evidence"] or len(rows) != reference["total"]:
            raise ValueError(f"Wrong annotation file or box count for {key}")
        views = []
        for count, peak in rows:
            if (type(count) is not int or type(peak) is not int
                    or not 0 <= count <= qc["modeling"] or not 0 <= peak <= 256 * 192
                    or (count > 0) != (peak >= 64)):
                raise ValueError(f"Invalid modeling depth counts for {key}")
            if count >= 2:
                views.append(count)
        if len(views) != reference["observable"]:
            raise ValueError(f"Changed observable box denominator for {key}")
        support[key] = dict(total=len(rows), observable=len(views),
                            views_per_observable_box=views, median_views=median(views) if views else None)
    return support


def sensitivity(study):
    # Paper builds need only the pinned numerical data, without the sensor readers.
    from cohort import registered_rooms
    from checkpoint import digest

    guard = json.loads((HERE / "lr6/lr6.guard").read_text())
    if study["registration"] != guard["registration"]:
        raise ValueError("Wrong registration")
    for filename in ("lr6.py", "measure_lr6.py", "rows_lr6.py", "report_lr6.py"):
        if digest(HERE / "lr6" / filename) != study["scope_files"][filename]:
            raise ValueError(f"Wrong scope file {filename}")
    rooms = registered_rooms()["rooms"]
    table = paired.rows(study, "pairs")
    if table.keys() != rooms.keys():
        raise ValueError("Missing or unexpected room")
    external = {v["external"]["job"] for v in study["arms"]["pairs"].values() if "external" in v}
    if external != set(guard["allowed"]):
        raise ValueError("Unexpected external comparison subset")
    for key, item in study["arms"]["pairs"].items():
        name = item["release"]["job"]
        if name != key + "-release" or item["release"]["endpoint"] != "initial":
            raise ValueError(f"Unexpected release endpoint for {key}")
        row = table[key]["release"]
        if row["source"] != name or row["condition"] != "clean":
            raise ValueError("Use only the original, unperturbed release")
    flagged = sorted(k for k in rooms if rooms[k]["flags"])
    snapshot, _ = scaling_snapshot()
    support = depth_support(rooms, snapshot["support"])
    result = {"excluded_in_sensitivity": flagged, "scaling": {}}
    for name, meta in rooms.items():
        row = table[name]["release"]
        result["scaling"][name] = dict(
            source=meta["source"],
            modeling_views=meta["qc"]["modeling"],
            rgb_canvas_wh=[1920, 1440],
            depth_canvas_wh=[256, 192],
            path_m=meta["qc"]["trajectory_length_m"],
            depth_support=support[name],
            seconds=row["seconds"],
            metered=row["meter_complete"],
            observed_usd=row["cost"],
            complete_estimate_usd=row["cost"] if row["meter_complete"] else None,
            scored=row["scored"],
            depth_fraction=row.get("depth_fraction") if row["scored"] else None,
        )
    for label, keys in [("all", sorted(rooms)), ("unflagged", sorted(rooms.keys() - set(flagged)))]:
        rows = [table[k]["release"] for k in keys]
        scored = [r for r in rows if r["scored"]]
        result[label] = dict(
            service=paired.service(rows),
            failed=[r["room"] for r in rows if not r["scored"]],
            measurements={
                field: summarize([r.get(field) for r in scored])
                for field in (*paired.GUARDS, *paired.VISUAL, "laser_f1")
                if field != "qualified_rate"
            },
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    print(json.dumps(sensitivity(json.loads(args.study.read_text())), indent=2, allow_nan=False))
