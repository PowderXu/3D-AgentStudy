"""Project the single rejected ARKit door in the pinned GAMES CPU reader."""

import json
from pathlib import Path
import sys

import numpy as np
from scene_parsing import build_scene_graph as graph

from checkpoint import atomic_json, digest
from games_preflight import ORIGINAL_GRAPH


def project_door(source, layout):
    """Change only door_0's lateral offset, then run the unmodified parser."""
    walls, openings = graph.read_layout(source)
    door, = [o for o in openings if o["id"] == "door_0" and o["kind"] == "door"]
    wall = walls[door["wall"]]
    start = np.array(wall["start"], float)
    axis = np.array(wall["end"]) - start
    xy = np.array(door["center"][:2])
    if not axis.any():
        raise ValueError("Degenerate door host")
    projected = start + axis * ((xy - start) @ axis / (axis @ axis))
    values = [door["wall"], *projected.tolist(), door["center"][2], door["width"], door["height"]]
    lines = source.read_text().splitlines()
    index, = [i for i, line in enumerate(lines) if line.startswith("door_0=")]
    lines[index] = "door_0=Door(" + ",".join(map(str, values)) + ")"
    with layout.open("x") as out:
        out.write("\n".join(lines) + "\n")
    room = graph.RoomStructureExtractor.parse(layout)
    room["inference"] = dict(seed=43, operation="project_door", source=digest(source),
                             original_xy=xy.tolist(), projected_xy=projected.tolist(),
                             distance_m=float(np.linalg.norm(projected - xy)))
    return room


def prepare(parsing):
    parser = digest(graph.__file__)
    if parser != ORIGINAL_GRAPH:
        raise ValueError("Expected the original GAMES geometry parser")
    manifest = parsing / "manifest.json"
    state = json.loads(manifest.read_text())
    layout = parsing / "relations/layout.txt"
    room = project_door(parsing / "relations/rejected-43.txt", layout)
    atomic_json(parsing / "room.json", room)
    state["door_projection"] = dict(room["inference"], manifest=digest(manifest),
                                    code=digest(__file__), parser=parser)
    for name in ("relations/layout.txt", "room.json"):
        state["products"][name] = digest(parsing / name)
    atomic_json(manifest, state)
    print(json.dumps(state["door_projection"]), flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
