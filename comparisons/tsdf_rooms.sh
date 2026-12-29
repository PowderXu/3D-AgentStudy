#!/bin/bash
# Run as an idle-priority CPU service in an isolated directory on the project disk.
set -euo pipefail
umask 077
: "${DATA:?}" "${METHOD:?}" "${O3D_PYTHON:?}" "${LEDGER:?}"
test -z "${CUDA_VISIBLE_DEVICES:-}"
exec 9>tsdf.lock
flock -n 9
"$O3D_PYTHON" -B - "$METHOD" "$DATA" > rooms.tsv <<'PY'
import hashlib,json,sys
from pathlib import Path
cohort = Path(sys.argv[1]) / "benchmark/candidate-inputs.json"
if hashlib.sha256(cohort.read_bytes()).hexdigest() != "46765bc1f2b1d91a0ec0efc26518d90f6c1a35bfbcc7ecbd5f61b62858c17140":
    raise ValueError("Wrong cohort")
rooms = json.loads(cohort.read_text())["rooms"]
for key, row in sorted(rooms.items()):
    print(key, Path(sys.argv[2]) / "converted" / row["location"], row["manifest"], sep="\t")
PY
while IFS=$'\t' read -r key scan sha;do
    "$O3D_PYTHON" -B - "$LEDGER" <<'PY'
from datetime import datetime,timezone
import sys,json
from pathlib import Path
d=json.loads(Path(sys.argv[1]).read_text())
now=datetime.now(timezone.utc)
costs=[d[k] for k in ("incurred","in_flight","reserved")]
if (d["utc_day"]!=now.date().isoformat() or d["subscription_only"] is not True or
    not all(0<=x<=500 for x in costs) or sum(costs)>500 or d["reserved"]<2.24208*(24-now.hour)):
    raise ValueError("Review current UTC ledger")
PY
    test "$(df -BG --output=avail . |tail -1|tr -cd '0-9')" -gt 220
    test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -gt 30000000
    echo "$key start $(date +%s.%N)"
    "$O3D_PYTHON" -B tsdf.py "$scan" "$sha" "rooms/$key" > "$key-$(date +%s%N).log"
    echo "$key done $(date +%s.%N)"
done < rooms.tsv
