"""Reconcile a delivered model with its receipts. Generate the local, matched-view evidence page."""

import argparse
from collections import Counter
from html import escape
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runner"))
from checkpoint import digest
from budget import equivalent
from contacts import contacts
from fit.scene_io import Scene


def read(path):
    return json.loads(path.read_text())


def reconcile(folder):
    delivery = read(folder / "delivery.json")
    mesh = folder / "jobs/aligned/work/scene.glb"
    scores = folder / "run/results/aligned"
    info = read(scores / "verified.json")
    sha = digest(mesh)
    if sha != delivery["sha256"] or sha != info["sha"]:
        raise ValueError("Different frozen GLBs")
    roles = delivery["costs"]["roles"]
    responses = set()
    for role, row in roles.items():
        rec = read(folder / "jobs" / role / "receipt.json")
        if (
            not rec["verified"]
            or not rec["inputs_unchanged"]
            or rec["models"] != ["gpt-6.3-astra"]
            or rec["account"] != "ChatGPT"
        ):
            raise ValueError(role)
        usage = rec["receipts"]
        if responses.intersection(usage) or len(usage) != row["responses"]:
            raise ValueError("Unexpected response count or repeated response")
        responses.update(usage)
        sums = {
            k: sum(v[k] for v in usage.values())
            for k in ("cached_input_tokens", "input_tokens", "output_tokens")
        }
        if (row["fresh_input"], row["cached_input"], row["output"]) != (
            sums["input_tokens"] - sums["cached_input_tokens"],
            sums["cached_input_tokens"],
            sums["output_tokens"],
        ):
            raise ValueError("Token counts differ")
        if abs(equivalent(sums) - row["subscription_equivalent_usd"]) > 1e-8:
            raise ValueError("Cost attribution differs")
    inventory = read(folder / "run/scan/inventory.json")
    ids = Counter(
        int(i)
        for o in info["objects"].values()
        for i in re.findall(r"(?<![A-Za-z0-9])I(\d+)", o["name"])
    )
    expected = set(map(int, inventory))
    fit = read(folder / "jobs/aligned/work/refine.json")
    if fit["checks"]["output_sha256"] != sha:
        raise ValueError("Different calibration")
    groups = folder / "jobs/room/work/groups.json"
    if digest(groups) != read(folder / "jobs/room/receipt.json")["artifacts"]["groups.json"]:
        raise ValueError("Altered movement groups")
    gaps = contacts(read(groups), Scene(mesh).meshes)
    result = {
        "sha256": sha,
        "mesh_count": len(info["objects"]),
        "responses": len(responses),
        "inventory_count": len(expected),
        "mapped_ids": len(expected & ids.keys()),
        "unmapped_ids": sorted(expected - ids.keys()),
        "multiple_mesh_ids": sorted(i for i in ids if ids[i] > 1),
        "groups_tested": len(info["families"]),
        "groups_moved": sum(g["moved"] for g in info["families"]),
        "fitter_support_checks": len(fit["support_contacts"]),
        "max_fitter_support_gap_mm": max(
            (abs(g["after_mm"]) for g in fit["support_contacts"]), default=None
        ),
        "declared_contacts": len(gaps),
        "contact_bounds": {
            key: dict(unverified=sum(r[key] is None for r in gaps),
                      over_5mm=sum(r[key] is not None and abs(r[key]) > 5 for r in gaps),
                      max_abs_mm=max((abs(r[key]) for r in gaps if r[key] is not None), default=None))
            for key in ("root_mm", "family_mm", "nearest_surface_mm")
        },
        "training_views_with_lower_depth_coverage": fit["lower_coverage_frames"],
        "replay": delivery["replay"],
        "held": delivery["held"],
        "costs": delivery["costs"],
    }
    if delivery.get("workflow") == "private-survey":
        for field in ("mapped_ids", "unmapped_ids", "multiple_mesh_ids"):
            result[field] = None
    return result


def view_page(folder, control):
    current = folder / "run/results/aligned"
    metrics = read(current / "metrics.json")["frames"]
    title = "Office" if control else "Room reconstruction"
    columns = {"Capture": current}
    note = ""
    if control:
        if control.parent != folder.parent or read(folder / "split.json") != read(
            control / "split.json"
        ):
            raise ValueError("Input splits differ")
        columns["LiteReality-Agent · adapted preview"] = control / "run/results/author"
        note = "The adapted control failed its native acceptance checks. Its frozen preview remains visible for comparison."
    columns["3DHome"] = current
    gallery(folder, title, columns, metrics, note)


def gallery(folder, title, columns, metrics, note):
    """Use the same fixed crop for the capture (first column) and every candidate."""
    heading = "".join(f"<h3>{escape(name)}</h3>" for name in columns)
    sections = []
    for key, row in sorted(metrics.items(), key=lambda x: (not x[1]["held_out"], int(x[0]))):
        if "ssim_y" not in row:
            continue
        frame = int(key)

        pictures = ""
        for i, src in enumerate(columns.values()):
            path = src / f"pair-{frame}.jpg"
            if not path.is_file():
                raise ValueError(f"Missing view {path}")
            side = "right" if i else "left"
            url = escape(os.path.relpath(path, folder))
            pictures += f'<div><img class="{side}" src="{url}" loading="lazy" alt="Frame {frame}"></div>'
        usage = "Held-out" if row["held_out"] else "Modeling"
        sections.append(
            f'<section id="f{frame}"><h2>{usage} view {frame} · Initial depth agreement {row["within_50mm"]:.2%}</h2><article>{heading}{pictures}</article></section>'
        )
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font:16px system-ui;color:#193532;background:#f5f7f5;margin:auto;max-width:1440px;padding:3vw}
h1{font-size:clamp(24px,4vw,48px)} h2{font-size:20px;margin:35px 0 0}h3{font-size:clamp(10px,1.6vw,18px);margin:8px 0}
article{display:grid;gap:6px;grid-template-columns:repeat(COLS,1fr)}
div{aspect-ratio:3/4;position:relative;overflow:hidden}
img{display:block;position:absolute;bottom:0;width:200%}.right{right:0}
section{break-inside:avoid}p{max-width:70ch;line-height:1.55}
</style>""".replace(
        "COLS", str(len(columns))
    )
    html += f"<title>{escape(title)}</title><h1>{escape(title)}</h1><p>One fixed camera and crop per row. Depth agreement counts sensor pixels within 5 cm. {escape(note)}</p>"
    (folder / "views.html").write_text(html + "".join(sections) + "</html>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--control", type=Path)
    args = parser.parse_args()
    data = reconcile(args.run)
    view_page(args.run, args.control)
    print(json.dumps(data, indent=2, allow_nan=False))
