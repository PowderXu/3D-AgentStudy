"""Score complete, non-preview ballots only. Run on the study owner's machine."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from blind_pack import ROOT, PRIVATE
from blind_sample import select

DIMENSIONS = ("completeness", "geometry", "appearance", "overall")


def unpack(ballot, key):
    if (
        ballot.get("demo") is not False
        or key.get("demo") is not False
        or ballot.get("id") != key["id"]
        or ballot.get("complete") is not True
        or len(ballot["answers"]) != 106
    ):
        raise ValueError("Expected a complete formal assignment")
    first, repeated = {}, {}
    for task, row in zip(key["tasks"], ballot["answers"], strict=True):
        if len(row) != 12 or any(type(x) is not int or not 0 <= x <= 5 for x in row):
            raise ValueError("Invalid rating")
        target = repeated if task["repeat"] else first
        for d, dim in enumerate(DIMENSIONS):
            for j, method in enumerate(task["methods"]):
                target[task["case"], method, dim] = row[3 * d + j]
    if len(first) != 96 * 12 or len(repeated) != 10 * 12 or not repeated.keys() <= first.keys():
        raise ValueError("Inconsistent assignment")
    return first, repeated


def ordinal_alpha(units):
    # Zero means unassessable. Use only units with at least two usable answers.
    pairs = Counter()
    for unit in units:
        valid = [x for x in unit if x]
        if len(valid) < 2:
            continue
        for i, a in enumerate(valid):
            for j, b in enumerate(valid):
                if i != j:
                    pairs[a, b] += 1 / (len(valid) - 1)
    marginal = Counter()
    for (a, _), count in pairs.items():
        marginal[a] += count
    n = sum(marginal.values())
    if len(marginal) < 2:
        return None
    rank = {a: sum(marginal[b] for b in marginal if b < a) + marginal[a] / 2 for a in marginal}
    observed = sum(cnt * (rank[a] - rank[b]) ** 2 for (a, b), cnt in pairs.items())
    expected = sum(
        marginal[a] * marginal[b] * (rank[a] - rank[b]) ** 2 for a in marginal for b in marginal
    ) / (n - 1)
    return 1 - observed / expected


def agreement(first, repeated):
    pairs = [(v, first[k]) for k, v in repeated.items() if v and first[k]]
    return dict(
        comparable=len(pairs),
        missing=len(repeated) - len(pairs),
        exact=mean(a == b for a, b in pairs) if pairs else None,
        within_one=mean(abs(a - b) <= 1 for a, b in pairs) if pairs else None,
    )


def consensus(pairs):
    votes = []
    for a, b in pairs:
        if a and b:
            votes.append("better" if b > a else "worse" if a > b else "equal")
    if len(votes) < 2:
        return "insufficient"
    decision, count = Counter(votes).most_common(1)[0]
    return decision if count > len(pairs) / 2 else "disagree"


def analyze(ballots, cases, reference):
    if len(ballots) < 3 or len({b["id"] for b in ballots}) != len(ballots):
        raise ValueError("Need at least three distinct formal assignments")
    keys = {k["id"]: k for k in (json.loads(p.read_text()) for p in PRIVATE.glob("rater-*.json"))}
    ratings = []
    repeats = {}
    for ballot in ballots:
        if ballot["id"] not in keys:
            raise ValueError("Unknown assignment")
        first, second = unpack(ballot, keys[ballot["id"]])
        repeats[ballot["id"]] = agreement(first, second)
        ratings.append(first)
    alpha = {}
    for dim in DIMENSIONS:
        units = [[r[k] for r in ratings] for k in ratings[0] if k[-1] == dim]
        alpha[dim] = dict(
            ordinal_alpha=ordinal_alpha(units), unassessable=sum(a == 0 for u in units for a in u)
        )
    details = []
    summary = defaultdict(Counter)
    guided_vs_self = defaultdict(Counter)
    for idx, case in enumerate(cases):
        draft = case["draft"]
        guided, autonomous = "GS" if draft == "P" else "BU"
        for dim in DIMENSIONS:
            votes = consensus([(r[idx, autonomous, dim], r[idx, guided, dim]) for r in ratings])
            guided_vs_self[draft + "_" + dim][votes] += 1
        for method in (guided, autonomous):
            pairs = {
                dim: [(r[idx, draft, dim], r[idx, method, dim]) for r in ratings] for dim in DIMENSIONS
            }
            votes = {dim: consensus(values) for dim, values in pairs.items()}
            group = summary[draft + method]
            group[votes["overall"]] += 1
            # Protect means still at least 4/5, conditional on a good baseline.
            for a, b in pairs["overall"]:
                if a and b:
                    group["usable_votes"] += 1
                    if a >= 4:
                        group["good_before"] += 1
                        group["protected" if b >= 4 else "new_error"] += 1
                    else:
                        group["poor_before"] += 1
                        group["recovered"] += int(b >= 4)
            auto = reference[case["room"], str(case["item"]), method]
            for scope in ("shown", "all"):
                for metric, col in [("geometry", "delta"), ("appearance", "reduction")]:
                    value = float(auto[scope + "_" + col])
                    if votes[metric] in ("better", "worse") and abs(value) > 1e-6:
                        group[scope + "_" + metric + "_decisive"] += 1
                        group[scope + "_" + metric + "_agree"] += int(
                            (value > 0) == (votes[metric] == "better")
                        )
                group[scope + "_" + auto[scope + "_joint"] + "_" + votes["overall"]] += 1
            details.append(
                dict(
                    task=idx,
                    method=method,
                    stratum=case["group"],
                    shown=auto["shown_joint"],
                    all_views=auto["all_joint"],
                    **votes
                )
            )
    return dict(
        agreement=alpha, repeat=repeats, summary=summary, guided_vs_self=guided_vs_self, details=details
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ballots", type=Path, nargs="+")
    args = p.parse_args()
    with (ROOT / "blind-reference.csv").open(encoding="utf-8-sig") as stream:
        reference = {(x["room"], x["item"], x["method"]): x for x in csv.DictReader(stream)}
    sample = json.loads((ROOT / "sample.json").read_text())
    if sample != select():
        raise ValueError("The sealed sample or its source data changed")
    result = analyze([json.loads(file.read_text()) for file in args.ballots], sample["cases"], reference)
    (ROOT / "human-validation.json").write_text(json.dumps(result, indent=2, allow_nan=False))
