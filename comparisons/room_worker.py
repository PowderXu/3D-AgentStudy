"""Reserve one whole device and record start and end evidence for each external room."""
from contextlib import contextmanager, ExitStack
import fcntl
import subprocess
import time

import batch
from checkpoint import atomic_json, digest
from pi3x_run import sampled_peak
from rollout_audit import audit


def room_locks(study, stack):
    """Reserve every registered GPU queue. Pass both formal descriptors to the worker."""
    locks = []
    for root in (study / "formal", study / "comparisons/vanilla-7beff4ab/paired-six",
                 study / "trio-04/runs", study / "trio-05b/runs"):
        for name in ("queue.lock", "measurement.lock"):
            stream = stack.enter_context((root / name).open("r"))
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(stream)
    if subprocess.run(["pgrep", "-x", "nvidia-smi"], stdout=subprocess.DEVNULL).returncode != 1:
        raise RuntimeError("Another GPU sampler is active")
    return locks[:2]


@contextmanager
def assessment_slot(study):
    """Keep offline readback separate from the method timer and every other GPU queue."""
    with ExitStack() as stack:
        room_locks(study, stack)
        batch.resources()
        batch.check_budget(study / "ledgers/verified-current.json")
        yield


@contextmanager
def measured(study, job, identity):
    """Yield both live lock descriptors. Preserve elapsed time even on a launcher exception."""
    if job.exists():
        raise FileExistsError("Review the preserved room dispatch before any further work")
    with ExitStack() as stack:
        locks = room_locks(study, stack)
        batch.resources()
        budget = batch.check_budget(study / "ledgers/verified-current.json")
        start = time.time()
        if start % 86400 > 86400 - 7560:
            raise RuntimeError("A full attempt could cross the UTC budget boundary")
        job.mkdir(parents=True)
        atomic_json(job / "dispatch.json", dict(**identity, budget=budget, start=start, worker=digest(__file__)))
        with (job / "gpu.csv").open("x") as log:
            sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                                        "--format=csv,noheader,nounits", "-l", "3"], stdout=log)
            try:
                yield locks
            finally:
                before = sampler.poll()
                sampler.terminate()
                sampler.wait()
                seconds = time.time() - start
                atomic_json(job / "elapsed.json", dict(
                    seconds=seconds, instance_estimate_usd=seconds * 2.24208 / 3600,
                    gpu=digest(job / "gpu.csv"), peak_mib=sampled_peak(job / "gpu.csv", before)))


def finish(job, code, *, per_turn=False, **outputs):
    atomic_json(job / "exit.json", dict(exit=code, dispatch=digest(job / "dispatch.json"), **outputs))
    if (job / "account/starts").exists():
        _, report = audit(job / "account", per_turn=per_turn)
        atomic_json(job / "usage.json", report)
