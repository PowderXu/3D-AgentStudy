"""Reproduce the frozen-review analysis in the appendix. No model or network access."""

import hashlib
import json
import re
from decimal import Decimal
from itertools import combinations, product
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parent
EDITS = (("A", "B"), ("A", "F"), ("C0", "C1"))


def absolute_icc(rows):
    """Two-way absolute agreement for one score, ICC(A,1)."""
    n, k = len(rows), len(rows[0])
    row_means = [mean(row) for row in rows]
    round_means = [mean(column) for column in zip(*rows)]
    grand = mean(row_means)
    scene_ms = k * sum((x - grand) ** 2 for x in row_means) / (n - 1)
    round_ms = n * sum((x - grand) ** 2 for x in round_means) / (k - 1)
    residual_ss = sum(
        (score - row_means[i] - round_means[j] + grand) ** 2
        for i, row in enumerate(rows)
        for j, score in enumerate(row)
    )
    error_ms = residual_ss / ((n - 1) * (k - 1))
    denominator = scene_ms + (k - 1) * error_ms + k * (round_ms - error_ms) / n
    return (scene_ms - error_ms) / denominator


def target_overlap(packet):
    targets = [set(v["named"]) for v in packet["votes"]]
    return mean(len(a & b) / len(a | b) for a, b in combinations(targets, 2))


def expand_ranges(names, unmatched):
    """Sensitivity analysis only. Skip entire ranges with a missing or ambiguous ID."""
    indices = {}
    for i, name in enumerate(names):
        match = re.match(r"I(\d+)_", name)
        if match:
            indices.setdefault(int(match[1]), []).append(i)
    expanded = set()
    for text in unmatched:
        match = re.fullmatch(r"I(\d+)–I(\d+) .+", text)
        if match:
            start, end = map(int, match.groups())
            span = [indices.get(number, []) for number in range(start, end + 1)]
            if all(len(group) == 1 for group in span):
                expanded.update(group[0] for group in span)
    return expanded


def check_draft(packet, nodes, counts, expanded_counts):
    # Each target index refers to the sorted mesh names of this packet alone.
    ordered = sorted(nodes)
    digest = hashlib.sha256(json.dumps(ordered).encode()).hexdigest()
    if digest != packet["names_sha256"]:
        raise ValueError("Incompatible draft node inventory")
    changed = set()
    for i, name in enumerate(ordered):
        node = nodes[name]
        final = node["final"]
        if final["faces"] != node["faces"] or final["boundary_mm"] > 1:
            changed.add(i)
    for r, vote in enumerate(packet["votes"]):
        if vote["score"] is None:
            raise ValueError("Incomplete shared draft for target analysis")
        named = set(vote["named"])
        expanded = named | expand_ranges(ordered, vote["unmatched"])
        if r == 0 and named != {i for i, name in enumerate(ordered) if nodes[name]["mentioned"]}:
            raise ValueError("Original draft mention mismatch")
        for targets, totals in [(named, counts), (expanded, expanded_counts)]:
            hits = len(changed & targets)
            misses = len(changed - targets)
            others = len(ordered) - len(targets)
            totals[r]["named"][0] += hits
            totals[r]["named"][1] += len(targets)
            totals[r]["other"][0] += misses
            totals[r]["other"][1] += others
            if totals is counts or expanded != named:
                rule = "exact or short ID" if totals is counts else "including resolved ranges"
                print(f"  Draft {r} ({rule}), named {hits}/{len(targets)}, other {misses}/{others}")


def paired_means(pairs):
    """Discard a round on both sides if either review is invalid."""
    valid = [(Decimal(str(x)), Decimal(str(y))) for x, y in pairs if None not in (x, y)]
    if not valid:
        raise ValueError("No paired reviews for this comparison")
    drafts, edits = zip(*valid)
    return len(valid), mean(drafts), mean(edits)


def report_mean_selection(rooms):
    """Replay the score rule on technically eligible exports in Tables S28 and S29."""
    selections = {"Paired mean": [], "Repeats only": [], "Three required": []}
    credits = 0
    for name, room in rooms.items():
        for before, after in EDITS:
            rounds = zip(room[before]["votes"], room[after]["votes"])
            pairs = [(a["score"], b["score"]) for a, b in rounds]
            n, draft, edit = paired_means(pairs)
            _, repeat_draft, repeat_edit = paired_means(pairs[1:])
            print(f"{name} {after} n={n} draft={draft:.2f} edit={edit:.2f} "
                  f"gain={edit - draft:+.2f} repeats={repeat_edit - repeat_draft:+.2f}")
            if after == "F":
                selections["Paired mean"].append(after if edit > draft else before)
                selections["Repeats only"].append(after if repeat_edit > repeat_draft else before)
                selections["Three required"].append(after if n == 3 and edit > draft else before)
                credits += sum(v["credits"] for k in (before, after) for v in room[k]["votes"][1:])

    print(f"3DHome additional reviews {credits:.2f} credits, model USD {credits / 25:.2f}")
    for rule, keys in selections.items():
        results = [room[key]["held_out"] for room, key in zip(rooms.values(), keys)]
        lpips = mean(v["LPIPS"] for v in results)
        cd = mean(v["CD_mm"] for v in results)
        print(f"{rule} {keys} LPIPS {lpips:.4f}, CD {cd:.2f} mm")


def main():
    rooms = json.loads((ROOT / "judge-consistency.json").read_text())["rooms"]
    geometry = json.loads((ROOT / "paired-evidence.json").read_text())["rooms"]
    packets = [packet for room in rooms.values() for packet in room.values()]
    votes = [v for packet in packets for v in packet["votes"]]
    if len(packets) != 15 or any(len(p["votes"]) != 3 for p in packets):
        raise ValueError("Expected 15 packets with three judgments each")
    if len({p["input_sha256"] for p in packets}) != 15 or len({v["id_sha256"] for v in votes}) != 45:
        raise ValueError("Repeated packet or response ID")
    valid = [v for v in votes if v["score"] is not None]
    complete = [p for p in packets if all(v["score"] is not None for v in p["votes"])]
    rows = [[v["score"] for v in p["votes"]] for p in complete]
    print(f"Complete packets {len(complete)}, ICC(A,1) {absolute_icc(rows):.4f}")
    print(f"Mean sample SD {mean(map(stdev, rows)):.4f}")
    print(f"Strict passes {sum(v['strict'] for v in valid)}/{len(valid)} valid reviews")
    print(f"Mean pairwise target Jaccard {mean(map(target_overlap, complete)):.4f}")
    print(f"Credits for repeats {sum(v['credits'] for p in packets for v in p['votes'][1:]):.4f}")

    counts = [{"named": [0, 0], "other": [0, 0]} for _ in range(3)]
    expanded_counts = [{"named": [0, 0], "other": [0, 0]} for _ in range(3)]
    decisions = []
    selected = [[] for _ in range(3)]
    for name, room in rooms.items():
        scores = {key: [v["score"] for v in p["votes"]] for key, p in room.items()}
        print(name, scores)
        print(f"Shared draft target Jaccard {target_overlap(room['A']):.4f}")
        check_draft(room["A"], geometry[name]["nodes"], counts, expanded_counts)
        for before, after in EDITS:
            # Pair by review round first. The nine combinations reuse ratings.
            old, new = scores[before], scores[after]
            kept = [None if None in (x, y) else y > x for x, y in zip(old, new)]
            decisions.extend(kept[1:])
            cross = [y > x for x, y in product(old, new) if None not in (x, y)]
            print(f"  {after} retained {kept}, all valid pairings {sum(cross)}/{len(cross)}")
            if after == "F":
                for r, keep in enumerate(kept):
                    # Invalid output leaves selection undefined. Bound both possibilities.
                    choices = (before, after) if keep is None else (after if keep else before,)
                    selected[r].append([room[key]["held_out"] for key in choices])
    print(f"Repeat decisions, retained {decisions.count(True)}, reverted {decisions.count(False)}, "
          f"undefined {decisions.count(None)}")
    for r, options in enumerate(selected):
        print(f"Round {r}, changed / total {counts[r]}")
        if expanded_counts[r] != counts[r]:
            print(f"  With fully resolved ranges {expanded_counts[r]}")
        for outcomes in product(*options):
            lpips = mean(v["LPIPS"] for v in outcomes)
            cd = mean(v["CD_mm"] for v in outcomes)
            print(f"  Possible selection LPIPS {lpips:.4f}, CD {cd:.3f} mm")

    report_mean_selection(rooms)


if __name__ == "__main__":
    main()
