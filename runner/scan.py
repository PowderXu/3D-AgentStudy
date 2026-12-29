"""Read only the authorized modeling subset of an iPhone scan."""

from pathlib import Path
import json

import numpy as np
from checkpoint import atomic_json as write, digest

root = Path("raw")
split_hash = digest("split.json")
split = json.loads(Path("split.json").read_text())
train = split["model_frames"]


def cv_camera(frame):
    if frame not in train:
        raise ValueError("Camera outside modeling split")
    data = json.loads((root / f"frame_{frame:05}.json").read_text())
    pose = np.asarray(data["cameraPoseARFrame"], dtype=float).reshape(4, 4)
    pose[3] = [0, 0, 0, 1]
    k = np.asarray(data["intrinsics"], dtype=float).reshape(3, 3)
    if not np.isfinite([*pose.flat, *k.flat]).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError(f"Invalid camera {frame}")
    return pose @ np.diag([1, -1, -1, 1]), k


def inputs():
    for frame in train:
        for name, expected in split["frame_files"][str(frame)].items():
            if digest(root / name) != expected:
                raise ValueError(name)
    poses, intrinsics = map(np.stack, zip(*(cv_camera(i) for i in train)))
    return poses, intrinsics, [root / f"frame_{i:05}.jpg" for i in train]
