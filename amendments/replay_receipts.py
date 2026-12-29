"""The paper and the worker must accept exactly the same replay evidence."""

import hashlib
import json

EVIDENCE = {
    "interim.json": "808c5e5c8dc6a2c7ba1b3cbf15f4b5dad8039330850ae14211d1555b6f66148e",
    "replay-room1-v1.json": "1e5f6a04e4acb86eefa5f9d408816f924717f0df5f21d68b9cd2568fe674dd0c",
    "recovery-evidence.json": "0161990d37e72341c3db800ddbb398b5149e0ea640399c6abe628c9c6ce632ca",
    "observed-2146.json": "cc20846811a45900aca3473938e56bbac7469e22aaf24823a9d09d904d3052e7",
    "honka-continuation.json": "bd03d65f552fed05057f77360b98eb312e1b10347ca3455ac7f1220452fdf383",
    "replay-honka-v2.json": "73d103134892d63b07fc8835b9ca9cadee1d012ea088ab6b0e531aa35f7567a5",
}


def honka_records(folder, prior):
    def pinned(name):
        path = folder / name
        raw = path.read_bytes()
        if path.is_symlink() or hashlib.sha256(raw).hexdigest() != EVIDENCE[name]:
            raise ValueError(f"Changed replay evidence: {name}")
        return json.loads(raw)

    audit = pinned("honka-continuation.json")
    proof = pinned("replay-honka-v2.json")
    replay = prior["replay"]
    behavior = proof["functional"]
    if (audit["job"] != "mushroom-honka-release" or audit["original_v1_eligible"] is not False
            or replay["recovery_eligible"] is not False or proof["protocol"] != "v2"
            or audit["proof"] != EVIDENCE["replay-honka-v2.json"] or proof["archive"] != audit["archive"]
            or proof["dispatch"] != prior["dispatch"]
            or [x["sha256"] for x in proof["static"]["exports"]] != [replay["source"], replay["rebuild"]]
            or "identical_depth_and_ids" not in behavior or "views" not in behavior):
        raise ValueError("Wrong Honka supplemental evidence")
    return audit, proof
