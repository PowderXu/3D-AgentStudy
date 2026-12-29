"""Compare verified release and vanilla rows without substituting any LiteReality rows."""

import argparse
import json
from pathlib import Path

from budget import equivalent
from charges import check_amount
import paired
import study_report
from checkpoint import digest
from cohort import registered_rooms
from finish import read
from matrix import order_key
from vanilla import PRIMARY
from vanilla_six import ROOMS

COUNTS = ("responses", "fresh_input", "cached_input", "output")
SIX_CONTROL = "5a035bcfb0115a8cb8e2a17bff5202bff6ff6048896be63f2bd272d863640201"


def observed_usage(attempt, arm, scored):
    """Check role totals even when a failed job recorded only part of its usage."""
    roles = attempt["roles"]
    expected = {"room", "survey"} if arm == "release" else {"room"}
    if not roles.keys() <= expected or (scored and roles.keys() != expected):
        raise ValueError(f"Unexpected roles for {arm}")
    for role in roles.values():
        if any(type(role[k]) is not int or role[k] < 0 for k in COUNTS) or not role["responses"]:
            raise ValueError("Invalid response or token count")
        usage = dict(
            input_tokens=role["fresh_input"] + role["cached_input"],
            cached_input_tokens=role["cached_input"],
            output_tokens=role["output"],
        )
        check_amount(equivalent(usage), role["model_equivalent_usd"])
    model = sum(role["model_equivalent_usd"] for role in roles.values())
    instance = attempt["instance_estimate_usd"]
    check_amount(model, attempt["model_equivalent_usd"])
    hourly = paired.PROTOCOL["resources"]["instance_hour_estimate_usd"]
    check_amount(attempt["seconds"] * hourly / 3600, instance)
    check_amount(model + instance, attempt["cost"])
    return dict(
        roles=roles,
        model_equivalent_usd=model,
        instance_estimate_usd=instance,
        **{key: sum(role[key] for role in roles.values()) for key in COUNTS},
    )


def compare(release, control, control_sha):
    if release["registration"] != PRIMARY or control["registration"] != control_sha:
        raise ValueError("Wrong source tables")
    for name in ("candidate-inputs.json", "evaluation.json", "paired.py", "study_report.py"):
        expected = digest(Path(study_report.__file__).with_name(name))
        if any(table["analysis_files"][name] != expected for table in (release, control)):
            raise ValueError(f"Different registered evaluator for {name}")

    cohort = registered_rooms()["rooms"]
    reduced = control_sha == SIX_CONTROL
    primary = sorted(cohort, key=order_key)[:12] if reduced else list(cohort)
    rooms = {key: cohort[key] for key in ROOMS} if reduced else cohort
    pairs = {room: {} for room in rooms}
    for study, arm, suffix in ((release, "release", "release"), (control, "external", "vanilla")):
        refs = study["arms"]["pairs"]
        expected = primary if arm == "release" else rooms
        if refs.keys() != set(expected):
            raise ValueError(f"Expected all {len(expected)} {arm} rooms, including failures")
        for room in expected:
            job = f"{room}-{suffix}"
            if refs[room].get(arm) != dict(job=job, endpoint="initial"):
                raise ValueError(f"Wrong endpoint for {job}")
            row = study["outcomes"][job]
            if row["room"] != room or row["source"] != job or row["condition"] != "clean":
                raise ValueError(f"Not the clean initial attempt for {job}")
            attempt = study["attempts"][job]
            if any(attempt[field] != row[field] for field in ("cost", "seconds", "meter_complete")):
                raise ValueError(f"Different accounting for {job}")
            usage = observed_usage(attempt, arm, row["scored"])
            if room in pairs:
                pairs[room][arm] = dict(row, observed_usage=usage)

    full = paired.compare(pairs, rooms)
    deltas = study_report.differences(pairs, "external")
    for room, pair in pairs.items():
        ours, vanilla = pair["release"], pair["external"]
        complete = ours["meter_complete"] and vanilla["meter_complete"]
        change = deltas[room]["release"]["change"]
        for key in (*COUNTS, "model_equivalent_usd", "instance_estimate_usd"):
            change[key] = (
                ours["observed_usage"][key] - vanilla["observed_usage"][key] if complete else None
            )
    clean = {key: row for key, row in rooms.items() if not row["flags"]}
    return dict(
        release=PRIMARY,
        external=dict(method="Astra + Blender", registration=control_sha),
        scope=dict(
            original=len(cohort),
            release_rooms=primary,
            paired_rooms=list(rooms),
            post_registration_reduction=reduced,
        ),
        comparison=full,
        room_pairs={
            room: dict(
                release=pair["release"],
                vanilla=pair["external"],
                release_minus_vanilla=deltas[room]["release"]["change"],
            )
            for room, pair in pairs.items()
        },
        numerical_requirements=None if reduced else study_report.requirements(full, rooms),
        generalization=study_report.breakdown(pairs, rooms),
        scaling=study_report.scaling(pairs, rooms),
        sensitivity=dict(
            unflagged=paired.compare({key: pairs[key] for key in clean}, clean),
            kinect={
                key: pairs[key] for key, row in rooms.items()
                if row["location"].startswith("kinect-upright/")
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("primary_rows", type=Path)
    parser.add_argument("vanilla_rows", type=Path)
    parser.add_argument("vanilla_sha256")
    args = parser.parse_args()
    result = compare(read(args.primary_rows), read(args.vanilla_rows), args.vanilla_sha256)
    print(json.dumps(result, indent=2, allow_nan=False))
