"""Combine matched cells without counting old drafts, shared reviews or repeated rooms twice."""

import csv
from collections import Counter, defaultdict
import json
from statistics import mean

from blind_sample import BASE, select
from verify_objects import verify

ROOT = BASE / "replicate-01"
RECORDS = ROOT / "records"
COLUMNS = ("LPIPS", "CD", "D", "minutes", "credits")
LABELS = {
    "planned": "P",
    "draft": "N",
    "repair": "S",
    "guided": "G",
    "autonomous": "U",
    "guided-old": "B",
    "guided-new": "B",
}


def rows(name):
    with (BASE / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.reader(f))[1:]


def save(name, records):
    with (ROOT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def baseline():
    data = [r for r in rows("expand-02/paths") if int(r[2]) == 20]
    labels = {
        "Vanilla Agent": "V",
        "No Explicit Planner": "N",
        "3DHome Draft": "P",
        "Self-Refinement": "S",
        "3DHome Final": "G",
        "No Explicit Planner + Self-Refinement": "U",
    }
    scores = {}
    for r in data:
        decision = {"保留": "keep", "回退": "rollback", "": ""}[r[11]]
        scores[r[0], 1, labels[r[1]]] = dict(
            zip(COLUMNS, map(float, r[3:6] + r[8:10])), decision=decision
        )
    if len(scores) != len(data) or len(scores) != 54:
        raise ValueError("Expected six distinct original paths per room")
    edits = {}
    for r in rows("expand-02/rq3-targets"):
        edits[r[0], "G"] = float(r[13])
        edits[r[0], "S"] = float(r[7])
    for r in rows("self-six-01/usage"):
        if r[1] == "review":
            edits[r[0], "B"] = (
                scores[r[0], 1, "U"]["credits"] - scores[r[0], 1, "N"]["credits"] - float(r[6])
            )
    for r in rows("expand-02/usage"):
        if r[1:3] == ["autonomous", "review"]:
            edits[r[0], "B"] = (
                scores[r[0], 1, "U"]["credits"] - scores[r[0], 1, "N"]["credits"] - float(r[4])
            )
    return scores, edits


def initial_objects():
    obj = {}
    for r in rows("object-audit-nine/objects"):
        for i, m in enumerate("VNPSGU"):
            obj[r[0], int(r[1]), 1, m] = [float(r[10 + 2 * i]), float(r[11 + 2 * i]), int(r[4])]
    return obj


def local_scores(record, obj, fresh):
    n = record["name"]
    frames = {str(f) for f, _ in record["rows"]}
    if len(frames) != 20 or len(record["rows"]) != 20:
        raise ValueError("Expected 20 distinct held-out cameras")
    for end in record["endpoints"].values():
        if set(end["views"]) != frames:
            raise ValueError("Endpoint and region view sets differ")
        for j, metric in enumerate(("LPIPS", "D")):
            if abs(end[metric] - mean(v[j] for v in end["views"].values())) > 1e-5:
                raise ValueError("Endpoint disagrees with per-view measurements")
    methods = set(record["endpoints"]) | {"U"}
    totals = defaultdict(list)
    for _, items in record["rows"]:
        for j, (num, pix, metrics) in items.items():
            if num < 25 or pix <= 0 or set(metrics) != methods:
                raise ValueError("Incomplete regional evidence")
            for k, (correct, sse) in metrics.items():
                totals[int(j), k].append((100 * correct / num, sse / pix))
    expected = {j for room, j, rd, k in obj if room == n and rd == 1 and k == "P"}
    if {j for (j, _), pairs in totals.items() if len(pairs) >= 3} != expected:
        raise ValueError("A matched region was lost or added")
    for (j, k), pairs in totals.items():
        if len(pairs) < 3:
            continue
        original = obj[n, j, 1, "P"]
        if original[2] != len(pairs):
            raise ValueError("Changed support")
        result = [mean(q) for q in zip(*pairs)] + [len(pairs)]
        if not fresh and k in "PNU":
            if any(abs(x - y) > 1e-5 for x, y in zip(obj[n, j, 1, k], result)):
                raise ValueError("Inconsistent existing endpoint")
        else:
            obj[n, j, 1 if k == "B" and not fresh else 2, k] = result


def add_run(q, fresh, scores, edits, usage, decisions, targets):
    name = q["name"]
    a = q["proof"]
    times = q["timing"]
    stages = a["stages"]
    charges = {branch: sum(r["credits"] for r in seq.values()) for branch, seq in stages.items()}
    for branch, seq in stages.items():
        for role, r in seq.items():
            tokens = r["tokens"]
            rounded = (
                200 * tokens["input_tokens"]
                - 190 * tokens["cached_input_tokens"]
                + 1000 * tokens["output_tokens"]
            ) / 1e6
            if abs(rounded - r["credits"]) > 1e-5:
                raise ValueError("Stage credits differ from token counts")
            usage.append(
                dict(
                    room=name,
                    archive="fresh" if fresh else "frozen",
                    branch=branch,
                    role=role,
                    responses=r["count"],
                    credits=r["credits"],
                    seconds=r["seconds"],
                    receipt=r["receipt"],
                )
            )
    if fresh:
        for arm, k in (("planned", "P"), ("draft", "N")):
            credit = charges[arm] + (stages["planned"]["survey"]["credits"] if k == "N" else 0)
            e = q["endpoints"][k]
            if e["sha"] != a["scores"][arm]["sha"]:
                raise ValueError("Fresh draft does not match acceptance")
            scores[name, 2, k] = dict(
                LPIPS=e["LPIPS"],
                CD=e["CD"],
                D=e["D"],
                minutes=times[k] / 60,
                credits=credit,
                decision="",
            )
    for branch, gate in a["gates"].items():
        k = LABELS[branch]
        rd = 1 if branch == "guided-old" else 2
        parent = "P" if k in "GS" else "N"
        proposal = q["proposals"][k]
        e = q["endpoints"][k]
        draft = q["endpoints"][parent]["sha"]
        if gate and gate["draft"] != draft:
            raise ValueError("Selection used a different draft")
        if e["sha"] != (gate["candidate"] if gate and gate["keep"] else draft):
            raise ValueError("Endpoint disagrees with the selection gate")
        stat = a["scores"][branch]
        if any(abs(e[j] - stat[j]) > 1e-6 for j in ("LPIPS", "CD", "D")) or stat["sha"] != e["sha"]:
            raise ValueError("Scores differ from signed evidence")
        if fresh:
            base = scores[name, 2, parent]
            minutes = base["minutes"] + (times[parent + "_review"] + proposal["seconds"]) / 60
            common = charges["review"] if parent == "P" else stages["autonomous"]["review"]["credits"]
            credit = base["credits"] + common + charges[branch] - (common if k == "U" else 0)
        else:
            base = scores[name, 1, "U" if k == "B" else k]
            minutes = base["minutes"] + (proposal["seconds"] - times["prior_edit"][k]) / 60
            credit = base["credits"] - edits[name, k] + charges[branch]
        decision = ("keep" if gate["keep"] else "rollback") if gate else "skipped"
        scores[name, rd, k] = dict(
            LPIPS=e["LPIPS"], CD=e["CD"], D=e["D"], minutes=minutes, credits=credit, decision=decision
        )
        decisions.append(
            dict(
                room=name,
                round=rd,
                method=k,
                initial=gate["before"] if gate else None,
                final=gate["after"] if gate else None,
                decision=decision,
                reason=" | ".join(gate["errors"]) if gate else "",
                draft=gate["draft"] if gate else e["sha"],
                proposal=gate["candidate"] if gate else None,
                selected=e["sha"],
                review=proposal["review"],
                acceptance=q["acceptance"],
            )
        )
    for k, p in q["proposals"].items():
        flags = set(p["flagged"])
        edits_set = set(p["changed"])
        positive = len(flags & edits_set)
        negative = len(edits_set - flags)
        gap = (
            100 * (positive / len(flags) - negative / (p["nodes"] - len(flags)))
            if 0 < len(flags) < p["nodes"]
            else None
        )
        targets.append(
            dict(
                room=name,
                round=2 if fresh or k in "GS" else 1,
                method=k,
                flagged=len(flags),
                other=p["nodes"] - len(flags),
                flagged_changed=positive,
                other_changed=negative,
                proposal_gap=gap,
            )
        )


def classify(d, m, t=2, c=5):
    if d >= t and m >= c:
        return "gain"
    if d <= -t and m <= -c:
        return "loss"
    if abs(d) >= t and abs(m) >= c:
        return "tradeoff"
    if d >= t or m >= c:
        return "single_gain"
    if d <= -t or m <= -c:
        return "single_loss"
    return "small"


def effects(obj):
    changes = []
    for (n, j, rd, k), (d, m, v) in sorted(obj.items()):
        if k not in "GSBU":
            continue
        parent = "P" if k in "GS" else "N"
        # Only the repair-only cohort uses a first-round baseline in the second round.
        draft_round = 1 if n in {"replica-room0", "replica-room1", "mushroom-honka"} else rd
        d0, m0, _ = obj[n, j, draft_round, parent]
        diff = d - d0
        pct = 100 * (1 - m / m0)
        changes.append(
            dict(
                room=n,
                item=j,
                round=rd,
                method=k,
                views=v,
                draft_depth=d0,
                depth=d,
                draft_mse=m0,
                mse=m,
                delta_d5=diff,
                mse_reduction_pct=pct,
                joint=classify(diff, pct),
                strict=classify(diff, pct, 5, 10),
                crossing=int(d >= 50) - int(d0 >= 50),
            )
        )
    return changes


def contrasts(scores):
    first = sorted(n for n, r, a in scores if a == "B" and r == 1)
    fresh = sorted(n for n, r, a in scores if a == "B" and r == 2)
    frozen = sorted(n for n, r, a in scores if a == "G" and r == 2 and n not in fresh)
    groups = [
        ("all", 1, first),
        ("rebuild", 1, fresh),
        ("rebuild", 2, fresh),
        ("frozen", 1, frozen),
        ("frozen", 2, frozen),
    ]
    results = []
    for cohort, rd, names in groups:
        if not names:
            continue
        for metric in COLUMNS:
            for label, terms in [
                ("guided_planned", "GS"),
                ("guided_unplanned", "BU"),
                ("interaction", "GSBU"),
            ]:
                if cohort == "frozen" and terms != "GS":
                    continue
                values = []
                for n in names:
                    x = [scores[n, rd, k][metric] for k in terms]
                    values.append(x[0] - x[1] - (x[2] - x[3] if len(x) > 2 else 0))
                loo = [mean(values[:i] + values[i + 1 :]) for i in range(len(values))]
                results.append(
                    dict(
                        cohort=cohort,
                        round=rd,
                        metric=metric,
                        contrast=label,
                        rooms=len(names),
                        mean=mean(values),
                        below=sum(v < 0 for v in values),
                        above=sum(v > 0 for v in values),
                        loo_low=min(loo),
                        loo_high=max(loo),
                    )
                )
    return results


def blind_reference(changes):
    """Compute the same metrics on exactly the three poses shown for each case."""
    sample = json.loads((ROOT / "sample.json").read_text())
    if sample != select():
        raise ValueError("The sealed sample or the input tables changed")
    pooled = {(x["room"], x["item"], x["method"]): x for x in changes if x["round"] == 1}
    views = {}
    for r in rows("object-audit-nine/views"):
        for col, method in enumerate("VNPSGU"):
            views[r[0], int(r[1]), int(r[2]), method] = tuple(map(float, r[5 + 2 * col : 7 + 2 * col]))
    for path in sorted(RECORDS.glob("frozen[0-8].json")):
        q = json.loads(path.read_text())
        for frame, items in q["rows"]:
            for item, (n, pix, values) in items.items():
                ok, err = values["B"]
                views[q["name"], int(item), frame, "B"] = (100 * ok / n, err / pix)
    for case in sample["cases"]:
        room, item, draft = case["room"], case["item"], case["draft"]
        methods = "GS" if draft == "P" else "BU"
        scores = {}
        for k in draft + methods:
            samples = [views[room, item, f, k] for f in case["frames"]]
            scores[k] = tuple(map(mean, zip(*samples)))
        d0, m0 = scores[draft]
        for k in methods:
            depth, mse = scores[k]
            delta = depth - d0
            reduction = 100 * (1 - mse / m0)
            full = pooled[room, item, k]
            yield dict(
                room=room,
                item=item,
                method=k,
                views=full["views"],
                shown_delta=delta,
                shown_reduction=reduction,
                shown_joint=classify(delta, reduction),
                all_delta=full["delta_d5"],
                all_reduction=full["mse_reduction_pct"],
                all_joint=full["joint"],
            )


def replacement_check(scores, changes):
    """Use the three new builds in place of C, keeping each room in the mean once."""
    rooms = {n for n, r, k in scores if r == 1 and k == "B"}
    for label, c_round in (("original", 1), ("replace_C", 2)):
        use = {n: c_round if (n, 2, "B") in scores else 1 for n in sorted(rooms)}
        for method in "GSBU":
            local = [
                row for row in changes if row["round"] == use[row["room"]] and row["method"] == method
            ]
            if len(local) != 169:
                raise ValueError("Incomplete nine-room comparison")
            metrics = {col: mean(scores[n, r, method][col] for n, r in use.items()) for col in COLUMNS}
            yield dict(
                sample=label,
                method=method,
                **metrics,
                gains=sum(row["joint"] == "gain" for row in local),
                losses=sum(row["joint"] == "loss" for row in local),
                recovered=sum(row["crossing"] == 1 for row in local),
                regressed=sum(row["crossing"] == -1 for row in local),
            )


def annotated_boxes(q, fresh):
    for k, endpoint in q["endpoints"].items():
        if k in "PN":
            continue
        parent = "P" if k in "GS" else "N"
        draft = q["endpoints"][parent]["boxes"]
        if draft.keys() != endpoint["boxes"].keys():
            raise ValueError("Changed annotation set")
        for item, (category, lo, hi) in endpoint["boxes"].items():
            yield dict(
                room=q["name"],
                round=1 if k == "B" and not fresh else 2,
                item=item,
                category=category,
                method=k,
                draft25=draft[item][1],
                selected25=lo,
                draft50=draft[item][2],
                selected50=hi,
            )


def decompositions(q, fresh):
    for pair, frames in q["regions"].items():
        if {f[0] for f in frames} != {f[0] for f in q["rows"]} or len(frames) != 20:
            raise ValueError("Incomplete error decomposition")
        for frame, area, a, b, c, d in frames:
            yield dict(
                room=q["name"],
                round=1 if pair == "BU" and not fresh else 2,
                comparison=pair,
                frame=frame,
                flagged_rgb_pct=100 * area,
                mse_inside=a,
                mse_outside=b,
                depth_inside_pp=100 * c,
                depth_outside_pp=100 * d,
            )


def main():
    scores, edits = baseline()
    obj = initial_objects()
    usage, decisions, targets = [], [], []
    boxes, regions = [], []
    for record in rows("expand-02/rq3-targets"):
        for method, start in [("G", 9), ("S", 3)]:
            targets.append(
                dict(
                    room=record[0],
                    round=1,
                    method=method,
                    flagged=int(record[1]),
                    other=int(record[2]),
                    flagged_changed=int(record[start]),
                    other_changed=int(record[start + 1]),
                    proposal_gap=float(record[start + 2]),
                )
            )
    for i in range(9):
        verify(i)
        room = json.loads((RECORDS / f"data{i}.json").read_text())["name"]
        for fresh in [False, True] if i >= 6 else [False]:
            q = json.loads((RECORDS / (("fresh" if fresh else "frozen") + str(i) + ".json")).read_text())
            if q["name"] != room or q["proof"]["room"] != room:
                raise ValueError("Room identity mismatch")
            local_scores(q, obj, fresh)
            add_run(q, fresh, scores, edits, usage, decisions, targets)
            boxes.extend(annotated_boxes(q, fresh))
            regions.extend(decompositions(q, fresh))
    expected = Counter({(1, "B"): 9, (2, "G"): 6, (2, "S"): 6, (2, "B"): 3, (2, "U"): 3})
    actual = Counter((x["round"], x["method"]) for x in decisions)
    if len({x["receipt"] for x in usage}) != len(usage) or actual != expected:
        raise ValueError("Incomplete replication or repeated receipt")
    changes = effects(obj)
    for arm, gain, loss in [("G", 17, 15), ("S", 26, 6), ("U", 30, 4)]:
        counts = Counter(z["joint"] for z in changes if z["round"] == 1 and z["method"] == arm)
        assert (counts["gain"], counts["loss"]) == (gain, loss)
    assert len([r for r in changes if r["round"] == 1]) == 169 * 4
    sensitivity = list(replacement_check(scores, changes))
    subset = list(blind_reference(changes))
    save("blind-reference", subset)
    save("paths", [dict(room=n, round=r, method=k, **d) for (n, r, k), d in sorted(scores.items())])
    save("replacement", sensitivity)
    save("usage", usage)
    save("decisions", decisions)
    save("targets", targets)
    save("local-effects", changes)
    save("added-boxes", boxes)
    save("inside-outside", regions)
    save("contrasts", contrasts(scores))
    print("unique model credits", sum(row["credits"] for row in usage))
    for label, rd, rooms in [
        ("original", 1, {n for n, r, k in scores if r == 1}),
        ("frozen", 2, {n for n, r, k in scores if r == 2 and (n, r, "B") not in scores}),
        ("rebuild", 2, {n for n, r, k in scores if r == 2 and k == "B"}),
    ]:
        for method in "GSBU":
            events = Counter(
                z["joint"]
                for z in changes
                if z["round"] == rd and z["method"] == method and z["room"] in rooms
            )
            if events:
                print(label, method, events)


if __name__ == "__main__":
    main()
