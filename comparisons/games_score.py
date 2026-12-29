"""Score the GAMES delivery pinned by the supervisor, without importing GAMES."""

import argparse
from pathlib import Path

import final_metrics
from checkpoint import atomic_json, digest
from finish import read


def verify(job, outcome_sha256, method="games"):
    outcome = read(job / "outcome.json")
    receipt = read(job / "readback.json")
    native = read(job / "native.json")
    if (digest(job / "outcome.json") != outcome_sha256
            or digest(job / "readback.json") != outcome["readback"]
            or digest(job / "native.json") != receipt["native"]
            or digest(job / "run/results/author/evidence.json") != receipt["evidence"]):
        raise ValueError("Changed GAMES delivery receipt")
    if (outcome["method"] != method or outcome["scored"] is not True
            or outcome["meter_complete"] is not False
            or outcome["published"] is not native["published"]
            or outcome["candidate"] != native["candidate"]
            or not outcome["sha256"] == native["sha256"] == receipt["sha256"]):
        raise ValueError("Inconsistent external delivery status")
    return native["inputs"]["room"]


def score(job, outcome_sha256, data, method="games"):
    output = job / "measurement.json"
    if output.exists():
        raise FileExistsError("Keep the original measurement")
    room = verify(job, outcome_sha256, method)
    result = final_metrics.evaluate(job, data=data, name=room)
    if result["selection"]["outcome"] != outcome_sha256:
        raise ValueError("Selection changed during scoring")
    atomic_json(output, result)
    return digest(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    parser.add_argument("outcome_sha256")
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(score(args.job, args.outcome_sha256, args.data))
