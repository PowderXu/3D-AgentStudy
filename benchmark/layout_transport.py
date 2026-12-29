"""Serialize an already measured Z-up layout for the pinned external RoomPlan reader.

This converter estimates no objects, coordinates or sizes. A missing wall assignment,
polygon, opening transform or dimension must be resolved by the upstream layout role.
"""

from collections import defaultdict
import argparse
import json
from pathlib import Path
import re
import struct
from zipfile import ZipFile, ZipInfo

import numpy as np

HEADER = '#usda 1.0\n(\n    defaultPrim = "{name}"\n    metersPerUnit = 1\n    upAxis = "Y"\n)\n'
BASIS = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])


def literal(matrix):
    return repr(tuple(tuple(row) for row in matrix.tolist()))


def geometry(key, row):
    center = np.asarray(row["center"], float)
    angle = float(row["yaw"])
    if center.shape != (3,) or not np.isfinite([*center, angle]).all():
        raise ValueError(key)
    c, s = np.cos(angle), np.sin(angle)
    transform = np.eye(4)
    transform[3, :3] = BASIS @ center
    transform[:3, :3] = [[c, 0, -s], [0, 1, 0], [s, 0, c]]
    if key == "Floor0":
        # Preserve every vertex and triangle. The floor's local XY plane maps to horizontal XZ.
        transform[:3, :3] = transform[[0, 2, 1], :3] * np.array([[1], [-1], [1]])
        points = np.asarray(row["points"], float)
        faces = np.asarray(row["triangles"])
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not np.isfinite(points).all()
            or faces.ndim != 2
            or faces.shape[1] != 3
            or faces.dtype.kind not in "iu"
            or not len(faces)
            or faces.min() < 0
            or faces.max() >= len(points)
        ):
            raise ValueError("Floor vertices and triangles must be supplied")
        local = (points @ BASIS.T - transform[3, :3]) @ transform[:3, :3].T
        fields = [
            "def Mesh",
            f"int[] faceVertexCounts = {[3]*len(faces)}",
            f"int[] faceVertexIndices = {faces.ravel().tolist()}",
            f"point3f[] points = {[tuple(p) for p in local.tolist()]}",
            'uniform token subdivisionScheme = "none"',
        ]
        order = ["xformOp:transform"]
    else:
        size = np.asarray(row["size"], float)
        if size.shape != (3,) or not np.isfinite(size).all() or min(size) <= 0:
            raise ValueError(f"Invalid dimensions for {key}")
        fields = [
            "def Cube",
            "double size = 1",
            f"double3 xformOp:scale = {tuple(size[[0,2,1]].tolist())}",
        ]
        order = ["xformOp:transform", "xformOp:scale"]
    shape = fields.pop(0)
    fields += [
        f"matrix4d xformOp:transform = {literal(transform)}",
        f"uniform token[] xformOpOrder = {json.dumps(order)}",
    ]
    props = "\n        ".join(fields)
    return (
        HEADER.format(name=key)
        + f'\ndef Xform "{key}"\n{{\n    {shape} "{key}"\n    {{\n        {props}\n    }}\n}}\n'
    )


def store(z, path, text):
    item = ZipInfo(path)
    padding = (-(z.fp.tell() + 30 + len(path))) % 64
    if padding:
        if padding < 4:
            padding += 64
        item.extra = struct.pack("<HH", 0x1986, padding - 4) + bytes(padding - 4)
    z.writestr(item, text.encode("utf-8"))


def pack(layout, output):
    if "Floor0" not in layout or "Wall0" not in layout:
        raise ValueError("Missing measured room structure")
    files = {}
    groups = defaultdict(list)
    for key, row in layout.items():
        match = re.fullmatch(r"([A-Z][A-Za-z]{1,39})(0|[1-9][0-9]{0,3})", key)
        if not match:
            raise ValueError(f"Invalid instance key {key}")
        kind = match[1]
        if key == "Floor0":
            path = "Floors"
            category = "Floor"
        elif kind in ("Window", "Door", "Wall"):
            wall = key if kind == "Wall" else row["wall"]
            if not re.fullmatch(r"Wall[0-9]+", wall) or wall not in layout:
                raise ValueError(f"Unknown parent wall of {key}")
            path = "Walls/" + wall
            category = "Wall"
        else:
            if kind in ("Floor", "Opening"):
                raise ValueError(
                    "Only one floor and explicitly typed openings are supported"
                )
            path = kind
            category = "Object"
        name = f"assets/Parametric/{path}/{key}.usda"
        files[name] = geometry(key, row)
        groups[category].append(
            f'        def Xform "Group{key}" (\n            prepend references = @./{name}@\n        )\n        {{\n        }}'
        )
    root = HEADER.format(name="room") + '\ndef Xform "room"\n{\n'
    for label in ("Wall", "Floor", "Object"):
        root += (
            f'    def Xform "{label}_grp"\n    {{\n'
            + "\n".join(groups[label])
            + "\n    }\n"
        )
    with ZipFile(output, "x") as archive:
        store(archive, "room.usda", root + "}\n")
        for name, text in files.items():
            store(archive, name, text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("measurements", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(json.loads(args.measurements.read_text()), args.output)
