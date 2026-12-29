"""Build a reproducible schedule from the locked inputs. This module does not submit jobs."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from cohort import registered_rooms, registered_stress
from checkpoint import atomic_json, digest

# A single fully specified reference is retained even if development favors a cheaper release.
FULL = dict(packet="selected", workflow="unified", fit=True, repair="targeted")
REMOVALS = {
    "withhold-inventory": dict(workflow="private-survey"),
    "all-views": dict(packet="tools"),
    "handoff": dict(workflow="handoff"),
    "no-fit": dict(fit=False),
    "no-repair": dict(repair="none"),
}


def checked_inputs(root):
    """Check the original and normalized split hashes before preparing any work."""
    table = registered_rooms()
    stress = registered_stress()["variants"]
    records = {}
    for room, row in table["rooms"].items():
        for condition in ["clean", *stress.get(room, {})]:
            if condition == "clean":
                scan = root / "converted" / row["location"]
                expected = row["manifest"]
            else:
                scan = root / "dev/stress-15" / room / condition
                expected = stress[room][condition]["manifest"]
            manifest = scan / "input-split.json"
            if digest(manifest) != expected:
                raise ValueError(f"Unexpected split for {room}/{condition}")
            split = dict(json.loads(manifest.read_text()), layout=False)
            sha = hashlib.sha256(json.dumps(split, indent=2, allow_nan=False).encode()).hexdigest()
            if condition == "clean" and sha != row["split"]:
                raise ValueError("Different serialization of the registered clean split")
            records[room, condition] = dict(manifest=expected, split=sha)
    return records


def order_key(name):
    return hashlib.sha256(("20261220/order/" + name).encode()).digest()


def schedule(records, release):
    """Counterbalance the main pair and reuse only exact treatments or the pre-repair endpoint."""
    table = registered_rooms()
    if set(release) != set(FULL) or release["fit"] is not True or release["repair"] != "none":
        raise ValueError("Development retained fitting and did not adopt automatic repair")
    if release["packet"] not in ("standard", "tools", "selected") or release["workflow"] not in (
        "unified",
        "handoff",
        "private-survey",
    ):
        raise ValueError("Unknown release workflow")
    jobs = []
    cold = {}
    repairs = {}

    def add(room, condition, name, config):
        prefix = None if config is None else dict(config, repair="none")
        match = room, condition, json.dumps(prefix, sort_keys=True)
        if match not in cold:
            key = room + "-" + name
            if config is None:
                key = "lr-" + room.replace("_", "-")
                if not re.fullmatch("lr-[a-z0-9-]+", key):
                    raise ValueError("Invalid external trial name")
            cold[match] = dict(
                key=key, room=room, condition=condition, **records[room, condition], config=prefix
            )
            jobs.append(cold[match])
        key = cold[match]["key"]
        if config is None:
            return dict(job=key, endpoint="external")
        if config["repair"] == "none":
            return dict(job=key, endpoint="initial")
        repairs[key] = dict(key=key + "-targeted", source=key, mode="targeted")
        return dict(job=key, endpoint="targeted")

    pairs, ablations, robustness = {}, {}, {}
    for i, room in enumerate(sorted(table["rooms"], key=order_key)):
        methods = [("release", release), ("external", None)]
        if i % 2:
            methods.reverse()
        pairs[room] = {name: add(room, "clean", name, cfg) for name, cfg in methods}

    for room in table["subset"]:
        arms = {"complete": FULL}
        for name, change in REMOVALS.items():
            config = {**FULL, **change}
            if sum(config[k] != FULL[k] for k in FULL) != 1:
                raise ValueError("Expected a single intervention")
            if name != "no-repair":
                arms[name] = config
        group = {}
        for name in sorted(arms, key=lambda n: order_key(room + "/" + n)):
            group[name] = add(room, "clean", name, arms[name])
        group["no-repair"] = dict(job=group["complete"]["job"], endpoint="initial")
        ablations[room] = group

    for room in table["subset"]:
        group = {"clean": pairs[room]["release"]}
        for condition in sorted(
            ("half", "occluded", "noise"), key=lambda n: order_key(room + "/" + n)
        ):
            group[condition] = add(room, condition, condition, release)
        robustness[room] = group
    tasks = jobs + list(repairs.values())
    if len(set(j["key"] for j in tasks)) != len(tasks):
        raise ValueError("Duplicate job identity")
    return dict(jobs=jobs, repairs=repairs, pairs=pairs, ablations=ablations, robustness=robustness)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("decision", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = schedule(checked_inputs(args.data), json.loads(args.decision.read_text())["release"])
    if args.output.exists() and json.loads(args.output.read_text()) != plan:
        raise ValueError("Schedule changed")
    atomic_json(args.output, plan)
    print(len(plan["jobs"]), digest(args.output))
