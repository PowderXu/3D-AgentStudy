"""Compute registered comparisons from frozen room rows without access to model workers."""

import json
from pathlib import Path
import warnings

import numpy as np

PROTOCOL = json.loads(Path(__file__).with_name("evaluation.json").read_text())
METHODS = ("release", "external")
GUARDS = PROTOCOL["quality"]["guards"]
VISUAL = ("layout", "objects", "geometry", "support", "appearance")


def screen(metrics, qc):
    """Evaluate both systems on the same bytes, regardless of their native publish decision."""
    held = metrics["held"]
    return {
        "reference": qc["held"] == 20 and qc["held_over_10pct"] >= 16,
        "renders": len(metrics["frames"]) == held["ssim_y"]["scored"] == 20,
        "coverage": metrics["pixel_coverage"] >= 0.90,
        "depth": held["within_50mm"]["mean"] >= 0.70,
        "appearance": held["ssim_y"]["mean"] >= 0.40,
        "motion": metrics["independently_moved"] == metrics["mesh_nodes"] > 0,
    }


def measurements(metrics):
    boxes = metrics.get("boxes", {})
    return dict(
        depth_fraction=metrics["held"]["within_50mm"]["mean"],
        ssim_y=metrics["held"]["ssim_y"]["mean"],
        pixel_coverage=metrics["pixel_coverage"],
        visible_surface_f1=metrics["surface"]["f1"],
        lpips_increase=metrics["lpips"]["mean"],
        observable_arkit_iou25_recall=boxes["0.25"]["observed"]["recall"] if boxes else None,
    )


def draws(sources):
    """Place the observed sample in row zero. Reuse identical room draws for every contrast."""
    settings = PROTOCOL["statistics"]
    generator = np.random.default_rng(settings["bootstrap_seed"])
    observed = np.arange(len(sources))
    index = np.tile(observed, (1 + settings["replicates"], 1))
    for source in sorted(set(sources)):
        ids = np.flatnonzero(np.asarray(sources) == source)
        index[1:, ids] = generator.choice(ids, (len(index) - 1, len(ids)), replace=True)
    return index


def interval(estimates):
    valid = estimates[1:][np.isfinite(estimates[1:])]
    return dict(
        estimate=float(estimates[0]) if np.isfinite(estimates[0]) else None,
        ci95=np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None,
        undefined=int(len(estimates) - 1 - len(valid)),
    )


def ratio(num, den):
    return np.divide(num, den, out=np.full_like(den, np.nan, dtype=float), where=den > 0)


def paired_values(a, b, index, include, latency=False):
    use = include & np.isfinite(a) & np.isfinite(b)
    if latency:
        use &= b > 0
        values = 1 - ratio(a, b)
    else:
        values = a - b
    sample = np.where(use, values, np.nan)[index]
    with warnings.catch_warnings():
        # A resample can miss every eligible pair. Keep it in the undefined count.
        warnings.simplefilter("ignore", RuntimeWarning)
        estimate = (np.nanmedian if latency else np.nanmean)(sample, axis=1)
    return dict(n=int(use.sum()), **interval(estimate))


def service(rows):
    """Ceilings count only qualified terminal artifacts with full observed resource use."""
    usd = np.array([r["cost"] for r in rows])
    seconds = np.array([r["seconds"] for r in rows])
    complete = all(r["meter_complete"] for r in rows)
    qualified = np.array([r["qualified"] for r in rows])
    n = int(qualified.sum())
    published = sum(r["published"] for r in rows)
    limits = PROTOCOL["resources"]
    by_ceiling = {}
    for ceiling in limits["budgets_equivalent_usd"]:
        for minutes in limits["elapsed_limits_min"]:
            passed = qualified & (usd <= ceiling) & (seconds <= minutes * 60)
            by_ceiling[f"{ceiling}usd_{minutes}min"] = int(passed.sum()) if complete else None
    return dict(
        attempts=len(rows),
        scorable=sum(r["scored"] for r in rows),
        qualified=n,
        published=published,
        metered=sum(r["meter_complete"] for r in rows),
        observed_equivalent_usd=float(usd.sum()),
        cost_per_qualified=float(usd.sum() / n) if n and complete else None,
        cost_per_published=float(usd.sum() / published) if published and complete else None,
        median_terminal_seconds=float(np.median(seconds)),
        qualified_at_limits=by_ceiling,
    )


def compare(pairs, rooms):
    """Compare release minus external. Resource savings use 1 - release / external."""
    names = sorted(rooms)
    if not names or set(names) != set(pairs):
        raise ValueError("Provide all attempts, including failures, for the requested rooms")
    sources = [rooms[key]["source"] for key in names]
    index = draws(sources)
    arms = [[pairs[key][method] for key in names] for method in METHODS]
    reports = {method: service(arm) for method, arm in zip(METHODS, arms)}

    def column(field):
        return [np.asarray([row.get(field) for row in arm], float) for arm in arms]

    qa, qb = column("qualified")
    joint = (qa == 1) & (qb == 1)
    complete = all(r["meter_complete"] for arm in arms for r in arm)
    savings = None
    if complete:
        per_delivery = []
        for costs, counts in zip(column("cost"), (qa, qb)):
            per_delivery.append(ratio(costs[index].sum(axis=1), counts[index].sum(axis=1)))
        savings = interval(1 - ratio(*per_delivery))
    outcome = dict(
        rooms=len(names),
        methods=reports,
        qualified_rate=paired_values(qa, qb, index, np.ones(len(names), bool)),
        cost_per_qualified_reduction=savings,
    )
    sa, sb = column("scored")
    paired = (sa == 1) & (sb == 1)
    coverage = {}
    for source in sorted(set(sources)):
        mask = np.asarray(sources) == source
        coverage[source] = dict(total=int(mask.sum()), paired=int(paired[mask].sum()))
    outcome["coverage"] = coverage
    for label, mask in (("jointly_scorable", paired), ("jointly_qualified", joint)):
        quality = {}
        for field in (*GUARDS, *VISUAL):
            if field != "qualified_rate":
                quality[field] = paired_values(*column(field), index, mask)
        outcome[label] = dict(
            n=int(mask.sum()),
            median_paired_time_reduction=paired_values(
                *column("seconds"), index, mask, latency=True
            ),
            release_minus_external=quality,
        )
    return outcome


def rows(study, group):
    arms = study["arms"]
    table = {}
    for room, members in arms[group].items():
        table[room] = {}
        for name, ref in members.items():
            job = ref["job"]
            if ref["endpoint"] == "targeted":
                job = arms["repairs"][job]["key"]
            row = study["outcomes"][job]
            if row["room"] != room:
                raise ValueError("Outcome belongs to a different room")
            table[room][name] = row
    return table
