"""Serialize full-room validation on the L40S and reuse a completed input revision."""

import fcntl
import hashlib
import json
import os
import sys
import tempfile
from importlib import metadata
from pathlib import Path


# Created once by the installer. Read-only access also works inside workspace-write.
HOST_LOCK = Path("/application/trellis.lock")


def write_report(path, report):
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, encoding="utf-8"
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, indent=1)
            stream.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def fingerprint(room, preview):
    qc = Path(__file__).resolve().parent
    collisions = qc.parents[1] / "agent/tools/check_collisions/source"
    manifest = preview / "manifest.json"
    assets = json.loads(manifest.read_text(encoding="utf-8")).get("assets", [])
    inputs = [
        room / "Room.py",
        preview / "Room.glb",
        manifest,
        *(preview / asset["glb"] for asset in assets),
        preview / "room_layout.json",
        *sorted(qc.glob("*.py")),
        *sorted(collisions.glob("*.py")),
    ]
    packages = {}
    for name in (
        "numpy",
        "scipy",
        "trimesh",
        "python-fcl",
        "networkx",
        "rtree",
        "shapely",
    ):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    # Recovery runs may mount a different checkpoint at the original path.
    identity = [(str(p), p.stat().st_dev, p.stat().st_ino) for p in (room, preview)]
    digest = hashlib.sha256(
        json.dumps([identity, sys.prefix, sys.version, packages]).encode()
    )
    for path in inputs:
        content = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                content.update(block)
        digest.update(os.fsencode(path))
        digest.update(content.digest())
    return digest.hexdigest()


def validate_once(validate, room, preview=None):
    room = Path(room).resolve()
    requested = Path(preview) if preview is not None else room.parent / "room_preview"
    built = requested.resolve()
    name = (
        hashlib.sha256(os.fsencode(room) + b"\0" + os.fsencode(built)).hexdigest()
        + ".json"
    )
    # A shell and an agent may have different XDG caches and working directories.
    # Both look for the result in the same places, including the parent of a frozen checkpoint.
    caches = [
        Path.home() / ".cache" / "3dhome-room-validation" / name,
        room / ".validation-cache" / name,
        room.parent / ".validation-cache" / name,
        built.parent / ".validation-cache" / name,
    ]
    with HOST_LOCK.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            key = fingerprint(room, built)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return validate(
                room, requested
            )  # Retain upstream's incomplete-input diagnostics.
        for cache in caches:
            try:
                saved = json.loads(cache.read_text(encoding="utf-8"))
                report = saved["report"]
                if (
                    saved["key"] == key
                    and report["ok"] is True
                    and isinstance(report["pass"], bool)
                ):
                    print(
                        f"whole-room validation reuse {key} pid={os.getpid()}",
                        file=sys.stderr,
                    )
                    return dict(report, preview=str(requested))
            except (OSError, ValueError, KeyError, TypeError):
                continue

        print(f"whole-room validation execute {key} pid={os.getpid()}", file=sys.stderr)
        report = validate(room, requested)
        incomplete = {
            "strict_check_unavailable",
            "mesh_check_unavailable",
            "mesh_check_failed",
            "articulated_unchecked",
            "source_animation_unchecked",
        }
        if not report.get("ok") or any(
            f.get("kind") in incomplete for f in report["failing"]
        ):
            return report
        try:
            unchanged = key == fingerprint(room, built)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            unchanged = False
        if not unchanged:
            return {
                "ok": False,
                "pass": False,
                "error": "room inputs changed during validation",
            }
        for cache in caches:
            try:
                cache.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                write_report(cache, {"key": key, "report": report})
                break
            except OSError:
                continue
        else:
            print("whole-room validation: no writable report cache", file=sys.stderr)
        return report
