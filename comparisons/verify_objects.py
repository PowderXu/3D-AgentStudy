"""Check the offline reconstruction of the original nine-room P0 data, before adding cells."""

from collections import Counter
import csv
import json
import sys

from blind_sample import BASE, SOURCES

RECORDS = BASE / "replicate-01" / "records"

LABELS = dict(
    zip(
        "VNPSGUOF",
        (
            "Vanilla Agent",
            "无规划初稿",
            "规划初稿",
            "规划 + Self",
            "3DHome · Guided",
            "无规划 + Self",
            "Object-wise",
            "3D feedback",
        ),
    )
)
ORDER = {name: k for k, name in LABELS.items()}


def table(name, room):
    with (SOURCES / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return [r for r in csv.reader(f) if r[0] == room]


def compare(row, actual):
    if len(row) != len(actual) or any(not abs(float(x) - y) < 1e-6 for x, y in zip(row, actual)):
        raise ValueError(f"Mismatch {row} vs {actual}")


def verify(i):
    old = json.loads((RECORDS / f"data{i}.json").read_text())
    audit = json.loads((RECORDS / f"conf{i}.json").read_text())
    room = old["name"]
    raw = {
        (str(j), str(f)): (den, pix, dict(zip(old["sources"], zip(*[iter(values)] * 3), strict=True)))
        for rad, f, j, den, pix, _, *values in audit["rows"]
        if rad == 60
    }
    count = Counter(j for j, f in raw)
    available = {key for key in raw if count[key[0]] >= 3}
    objects = table("views", room)
    if available != {(r[1], r[2]) for r in objects}:
        raise ValueError("Different object/view selection")
    for row in objects:
        den, pix, vals = raw[row[1], row[2]]
        compare(row[3:5], [den, pix])
        for col, k in enumerate(LABELS):
            if k in vals:
                ok, err, _ = vals[k]
                compare(row[5 + 2 * col : 7 + 2 * col], [100 * ok / den, err / pix])
    mesh = {(str(j), k): row for j, k, *row in audit["info"]}
    links = table("mesh-correspondence", room)
    for row in links:
        k = ORDER[row[3]]
        values = mesh[row[1], k]
        compare(row[4:6] + row[7:], values)
        if row[6] != old["ids"][k][row[5]]:
            raise ValueError("Mesh correspondence changed")
    boxes = table("arkit-boxes", room)
    if len(boxes) != sum(map(len, old["boxes"].values())):
        raise ValueError("Box selection changed")
    for row in boxes:
        category, lo, hi = old["boxes"][ORDER[row[3]]][row[1]]
        if [category, str(lo is not None), str(hi is not None)] != row[2:3] + row[4:6]:
            raise ValueError("Box match changed")
        if lo:
            compare(row[6:7], [lo["iou"]])
    regions = table("inside-outside", room)
    for r in regions:
        if not r[1].isdigit():
            continue
        offset = 1 if r[2].startswith("点名") else 7
        image = next(t for t in old["images"] if str(t[0]) == r[1])
        area, depth, a, b, c, d = image[offset : offset + 6]
        compare(r[3:], [area * 100, depth * 100, a, b, a + b, c * 100, d * 100, (c + d) * 100])
    print(room, len(objects), "views", len(links), "mesh correspondences", len(boxes), "box comparisons")


if __name__ == "__main__":
    for i in sys.argv[1:] or range(9):
        verify(int(i))
