#!/bin/bash
set -euo pipefail
[[ "$1" == freeze || "$1" == acceptance ]]
test ! -e /account/auth.json
native=/home/ubuntu/3dhome-native-office
repo=$native/LiteReality-Agent
tools=/home/ubuntu/3dhome-native-tools
source "$tools/headless-libs.sh"
export LR_REPO_ROOT="$repo" PYTHONPATH="$repo/src" LR_SCANS_DIR=/inputs
export LR_SCENE=/work/runs/sample LR_AUTHORING=/work/runs/sample/realism_authoring
export LITEREALITY_SCAN=sample LITEREALITY_OUTPUT=/work/runs LITEREALITY_FINAL=/work/runs
export LITEREALITY_BLENDER="$tools/blender-5.1.2" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LITEREALITY_TEXCACHE=/work/cache/textures
cd /work
if [[ "$1" == acceptance ]];then
    "$repo/.venv/bin/python" -Bu - <<'PY'
import os
from pathlib import Path
from litereality_agent.pipeline.realism_authoring.acceptance import is_accepted
root = Path(os.environ["LR_AUTHORING"])
if not is_accepted(root / "room", root / "room_preview", "acceptance.json"):
    raise RuntimeError("Published Room.glb is missing current native acceptance")
PY
    exit
fi
"$repo/.venv/bin/python" -Bu - <<'PY'
import os
from pathlib import Path
from litereality_agent.room_ops import api
root = Path(os.environ["LR_AUTHORING"])
out = root / "frozen_preview"
out.mkdir()
glb = api.compile_room(root / "room", out_dir=out, regenerate=True, bake=False)
if not glb or not (out / "Room.blend").is_file():
    raise RuntimeError("No complete rebuild")
if (root / "room/Room.py").read_bytes() != (out / "build_room.py").read_bytes():
    raise RuntimeError("Compiled file differs from final Room.py")
if api.bake_room(out / "Room.blend", glb):
    raise RuntimeError("Material bake failed")
print("Frozen export", glb, glb.stat().st_size)
PY
