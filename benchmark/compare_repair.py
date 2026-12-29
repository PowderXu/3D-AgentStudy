"""Reconcile both repair branches with one initial scene and one shared visual inspection."""

import argparse
import json
import math
from pathlib import Path

from report import digest, gallery, read, reconcile
from checkpoint import valid_index
from refine_room import choose_pages
from budget import equivalent
from perceptual import BACKBONE, HEAD


def role_costs(pair, initial):
    jobs = pair / "jobs"
    ledger = read(pair / "accounting.json")
    if ledger["api_paid_usd"] != 0:
        raise ValueError("Unexpected metered API use")
    ids = set()
    for name in read(initial / "delivery.json")["costs"]["roles"]:
        ids.update(read(initial / "jobs" / name / "receipt.json")["receipts"])
    for name, row in ledger["roles"].items():
        receipt = read(jobs / name / "receipt.json")
        if (
            receipt["models"] != ["gpt-6.3-astra"]
            or receipt["account"] != "ChatGPT"
            or not receipt["verified"]
            or not receipt["inputs_unchanged"]
        ):
            raise ValueError(f"Unverified role {name}")
        usage = receipt["receipts"]
        if ids.intersection(usage) or len(usage) != row["responses"]:
            raise ValueError("Missing or overlapping charges")
        ids.update(usage)
        totals = {
            k: sum(x[k] for x in usage.values())
            for k in ("input_tokens", "cached_input_tokens", "output_tokens")
        }
        if (
            receipt["seconds"] != row["seconds"]
            or not row["verified"]
            or totals["input_tokens"] != row["fresh_input"] + row["cached_input"]
            or totals["cached_input_tokens"] != row["cached_input"]
            or totals["output_tokens"] != row["output"]
            or abs(equivalent(totals) - row["equivalent_usd"]) > 1e-8
        ):
            raise ValueError(f"Inconsistent token or cost record for {name}")
    return ledger


def totals(roles):
    return {
        k: sum(r[k] for r in roles)
        for k in ("fresh_input", "cached_input", "output", "responses", "equivalent_usd")
    }


def review_info(path):
    record = read(path)
    verdict = record["verdict"]
    return dict(
        score=verdict["score"],
        issues=len(verdict["issues"]),
        unverified=len(verdict["unverified"]),
        passed=record["passed"],
    )


def check_charge(record, seconds, model_cost, total_key="total_equivalent_usd"):
    compute = seconds * 2.24208 / 3600
    expected = {
        "elapsed_s": seconds,
        "subscription_equivalent_usd": model_cost,
        "instance_estimate_usd": compute,
        total_key: model_cost + compute,
    }
    if seconds < 0 or any(
        not math.isclose(record[k], v, abs_tol=1e-7) for k, v in expected.items()
    ):
        raise ValueError("Inconsistent time, compute or subscription charge")


def measurements(path, row, sha, split, frames):
    r = row["lpips"]
    evidence = path / "evidence.json"
    stamp = read(evidence)
    values = r["frames"]
    if (
        r["model"] != sha
        or stamp["inputs"]["model"] != sha
        or r["split"] != split
        or stamp["inputs"]["split"] != split
        or r["evidence"] != digest(evidence)
        or not valid_index(path, stamp["files"])
        or (r["backbone"], r["head"]) != (BACKBONE, HEAD)
        or row["rays"] != digest(path / "rays.npz")
        or set(values) != set(map(str, frames))
        or not math.isclose(sum(values.values()) / len(frames), r["mean"], abs_tol=1e-7)
    ):
        raise ValueError("Mismatched perceptual or geometric evidence")


def compare(source, pair, readback, supplement_sha):
    base = reconcile(source)
    ledger = role_costs(pair, source)
    pin = read(pair / "origin.json")
    supplemental = pair / "held-supplement.json"
    if digest(supplemental) != supplement_sha:
        raise ValueError("Changed held-out measurements")
    extra = read(supplemental)
    review = pair / "jobs/review/review.json"
    start = read(review)
    if (
        pin["base"] != base["sha256"]
        or pin["split"] != digest(source / "split.json")
        or pin["split"] != digest(pair / "split.json")
        or pin["editor"] != digest(source / "jobs/room/receipt.json")
        or pin["motions"] != digest(source / "jobs/aligned/work/refine.json")
        or start["model"] != pin["base"]
        or not set(start["frames"]) <= set(read(source / "split.json")["model_frames"])
    ):
        raise ValueError("Different source or non-training review")
    aligned = readback / "run/results/aligned"
    columns = {"Capture": aligned, "Initial scene": aligned}
    costs = base["costs"]
    check_charge(
        costs,
        costs["end"] - costs["start"],
        sum(v["subscription_equivalent_usd"] for v in costs["roles"].values()),
        "model_and_instance_estimate_usd",
    )
    report = dict(
        initial=base["sha256"],
        split=pin["split"],
        review=review_info(review),
        accounting=ledger,
        inspection_views=start["frames"],
        initial_equivalent_usd=costs["model_and_instance_estimate_usd"],
        initial_seconds=costs["elapsed_s"],
        initial_held=read(aligned / "metrics.json")["held"],
        original_delivery_held=base["held"],
        supplement_sha256=supplement_sha,
        supplement=extra,
    )
    shared = ledger["common_review"]
    charged = ledger["roles"]
    review_job = pair / "jobs/review"
    review_time = float((review_job / "end").read_text().split()[0]) - float(
        (review_job / "preparation").read_text()
    )
    check_charge(shared, review_time, charged["review"]["equivalent_usd"])
    total = report["initial_equivalent_usd"] + shared["total_equivalent_usd"]
    for mode in ("full", "targeted"):
        job = pair / "jobs" / mode
        evidence = read(pair / (mode + "-evidence.json"))
        if not valid_index(pair, evidence):
            raise ValueError(f"Incomplete or modified evidence for {mode}")
        outcome = read(pair / (mode + ".json"))
        assignment = read(job / "assignment.json")
        if assignment["attached"] != choose_pages(start, mode) or assignment["review"] != digest(
            review
        ):
            raise ValueError("Unexpected attachments or inspection")
        roles = {k: v for k, v in charged.items() if k in (mode, mode + "-review")}
        if roles != outcome["roles"] or mode not in roles:
            raise ValueError("Repair charges differ")
        usage = totals(roles.values())
        seconds = outcome["end"] - outcome["start"]
        charge = usage["equivalent_usd"] + seconds * 2.24208 / 3600
        arm = ledger[mode]
        check_charge(arm["increment"], seconds, usage["equivalent_usd"])
        if (
            abs(arm["cumulative_s"] - costs["elapsed_s"] - review_time - seconds) > 1e-5
            or abs(arm["cumulative_equivalent_usd"] - total - charge) > 1e-6
        ):
            raise ValueError("Cumulative usage differs")
        result = dict(
            accepted=outcome["accepted"],
            errors=outcome["errors"],
            selection_order=assignment["attached"],
            attachment_order=sorted(assignment["attached"]),
            selected=outcome["sha256"],
            usage=usage,
            held=report["initial_held"],
            evidence=digest(pair / (mode + "-evidence.json")),
        )
        label = "All views" if mode == "full" else "Selected views"
        if mode + "-review" in roles:
            reviewed = pair / "jobs" / (mode + "-review") / "review.json"
            if read(reviewed)["frames"] != start["frames"] or read(reviewed)["model"] != digest(
                job / "work/candidate.glb"
            ):
                raise ValueError("Changed review cameras or model")
            result["review"] = review_info(reviewed)
        if outcome["accepted"]:
            path = pair / "run/results" / (mode + "-quality")
            if (
                outcome["sha256"] != digest(job / "work/candidate.glb")
                or outcome["sha256"] != read(path / "verified.json")["sha"]
                or outcome["held"] != read(path / "metrics.json")["held"]
                or result["review"]["score"] <= report["review"]["score"]
            ):
                raise ValueError("Invalid promotion")
            result["held"] = outcome["held"]
            columns[label] = path
        else:
            if result["selected"] != pin["base"]:
                raise ValueError("Did not roll back")
            columns[label + " · reverted"] = aligned
        report[mode] = result

    expected = {"initial": pin["base"]}
    expected.update(
        {m: report[m]["selected"] for m in ("full", "targeted") if report[m]["accepted"]}
    )
    if set(extra) != set(expected):
        raise ValueError("Incomplete perceptual measurements")
    for mode, sha in expected.items():
        path = aligned if mode == "initial" else pair / "run/results" / (mode + "-quality")
        measurements(
            path, extra[mode], sha, pin["split"], read(source / "split.json")["review_frames"]
        )
    report["combined_equivalent_usd"] = total + sum(
        ledger[m]["increment"]["total_equivalent_usd"] for m in ("full", "targeted")
    )
    report["repair_roles_total"] = totals(charged.values())
    gallery(
        pair,
        "Repair comparison",
        columns,
        read(aligned / "metrics.json")["frames"],
        "Both editors received the same inspection and could consult every modeling view. Only the initial attachments differed. Reverted columns show the original.",
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("pair", type=Path)
    parser.add_argument("readback", type=Path)
    parser.add_argument(
        "supplement_sha", help="Digest printed by the independent measurement command"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            compare(args.source, args.pair, args.readback, args.supplement_sha),
            indent=2,
            allow_nan=False,
        )
    )
