"""Last independently reopened GLB for a single, locked reconstruction directory."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import time


def digest(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def atomic_json(path, record):
    path = Path(path)
    tmp = path.with_suffix(".pending")
    with tmp.open("w") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def isolate_partial(directory):
    """Called under the run lock before recreating an uncommitted stage."""
    if directory.exists():
        if (directory / "start").exists() and not (directory / "end").exists():
            raise RuntimeError(f"Check existing session before resuming {directory}")
        dest = Path("interrupted") / f"{directory.name}-{time.time_ns()}"
        dest.parent.mkdir(exist_ok=True)
        directory.rename(dest)


def file_index(base, files):
    return {str(path.relative_to(base)): digest(path) for path in files if path.is_file()}


def build_sources(work):
    """Include local dependencies in nested folders, never a previous scene or QA image."""
    for src in work.rglob("*"):
        if src.is_symlink():
            raise ValueError(f"Unexpected symlink {src}")
        key = src.relative_to(work)
        if key.match("routed-*.glb") and len(key.parts) == 1 and src.is_file():
            yield src
            continue
        if (
            not src.is_file()
            or key.parts[0] in {"checks", "previews"}
            or "__pycache__" in key.parts
            or src.suffix.lower() in (".glb", ".blend", ".blend1", ".pyc", ".log")
            or str(key)
            in {
                "groups.json",
                "task.txt",
                "last.txt",
                "deadline.txt",
                "budget.txt",
                "findings.json",
            }
            or (
                len(key.parts) == 1
                and src.suffix == ".jpg"
                and src.name.startswith(("page", "optional"))
            )
        ):
            continue
        yield src


def valid_index(base, index):
    return bool(index) and all(
        (base / name).is_file()
        and not (base / name).is_symlink()
        and digest(base / name) == expected
        for name, expected in index.items()
    )


def accepted(directory, run_id):
    history = directory / "accepted.json"
    if not history.exists():
        return None
    state = json.loads(history.read_text())
    if state["run"] != run_id:
        raise ValueError("Checkpoint belongs to another run")
    for item in reversed(state["versions"]):
        path = directory / (item["sha"] + ".glb")
        if path.is_file() and digest(path) == item["sha"]:
            return path
    raise ValueError("No intact accepted checkpoint remains")


def promote(directory, run_id, candidate, verification):
    """The independent Blender report must match the bytes that will be served."""
    directory.mkdir(parents=True, exist_ok=True)
    current = accepted(directory, run_id)
    report = json.loads(verification.read_text())
    sha = digest(candidate)
    if report["sha"] != sha or not report["objects"]:
        raise ValueError("GLB does not match independent readback")
    target = directory / (sha + ".glb")
    if current == target:
        return target
    pending = directory / "candidate.pending"
    shutil.copyfile(candidate, pending)
    if digest(pending) != sha:
        raise ValueError("GLB changed during copy")
    pending.replace(target)
    path = directory / "accepted.json"
    state = json.loads(path.read_text()) if path.exists() else {"run": run_id, "versions": []}
    state["versions"].append({"sha": sha, "verification": digest(verification)})
    atomic_json(path, state)
    return target
