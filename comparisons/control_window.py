"""Exclusive handoff for offline scoring and the separate two-room development probe."""

from contextlib import chdir, contextmanager, ExitStack
import fcntl
from pathlib import Path
import subprocess

import batch
from checkpoint import digest
from finish import read
from recovery_window import handoff
from vanilla import PRIMARY
from vanilla_pairs import SIX_CONTROL


def control_path(study):
    return study / "comparisons/vanilla-7beff4ab/paired-six"


@contextmanager
def exclusive(study):
    roots = {study / "formal": PRIMARY, control_path(study): SIX_CONTROL}
    with ExitStack() as stack:
        for base in roots:
            for name in ("queue.lock", "measurement.lock"):
                lock = stack.enter_context((base / name).open("r"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for base, registration in roots.items():
            with chdir(base):
                if digest("registration.json") != registration:
                    raise ValueError("Unexpected handoff registration")
                tasks = read("registration.json")["plan"]["jobs"]
                # Exclude the ordinary boundary files but require all dispatches to be closed.
                handoff([t for t in tasks if Path(t["key"]).is_dir()], registration)
        if subprocess.run(["pgrep", "-x", "nvidia-smi"], stdout=subprocess.DEVNULL).returncode != 1:
            raise RuntimeError("Whole-card sampling may still be active")
        if subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
        ).strip():
            raise RuntimeError("GPU in use")
        if subprocess.check_output(
            [
                "systemctl",
                "list-units",
                "--no-legend",
                "--plain",
                "--state=active,activating,deactivating",
                "office-ablation-*.service",
            ]
        ).strip():
            raise RuntimeError("A previous isolated worker is still present")
        budget = batch.check_budget(study / "ledgers/verified-current.json")
        batch.resources()
        yield budget
