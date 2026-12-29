#!/bin/bash
set -euo pipefail
native=/home/ubuntu/3dhome-native-office
repo=$native/LiteReality-Agent
tools=/home/ubuntu/3dhome-native-tools
source "$tools/headless-libs.sh"
export PATH=/application:"$PATH" CODEX_HOME=/account HOME=/work/home LR_REPO_ROOT="$repo" PYTHONPATH="$repo/src"
export LR_SCANS_DIR=/inputs LR_SCENE=/work/runs/sample LR_AUTHORING=/work/runs/sample/realism_authoring
export LR_CODEX_REFERENCE_ROOT=/work/runs LR_CODEX_OFFICE_OUTPUT="$LR_SCENE" LR_CODEX_PUBLIC_SCAN=/inputs/sample
export LITEREALITY_SCAN=sample LITEREALITY_OUTPUT=/work/runs LITEREALITY_FINAL=/work/runs
export LITEREALITY_BLENDER="$tools/blender-5.1.2/blender" BLENDER_PATH="$tools/blender-5.1.2"
export LITEREALITY_TRELLIS_PYTHON="$native/trellis-env/bin/python" LITEREALITY_PROCEDURAL_PYTHON="$repo/.venv/bin/python"
export HF_HOME="$native/weights" HF_HUB_OFFLINE=1 LITEREALITY_TEXCACHE=/work/cache/textures
export TRITON_CACHE_DIR=/work/cache/triton CUDA_CACHE_PATH=/work/cache/cuda FLEX_GEMM_AUTOTUNE_CACHE_PATH=/work/cache/flex.json
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LR_AGENT_PROVIDER=codex LR_AUTHOR_PROVIDER=codex LR_MATERIALS_PROVIDER=codex LR_QUALITY_PROVIDER=codex
export LR_REFINE_PROVIDER=codex LR_PROCEDURAL_PROVIDER=codex LR_CLASSIFY_PROVIDER=codex HARNESS_VLM=codex
export LR_CODEX_MODEL=gpt-6.3-astra LR_CODEX_EFFORT=high HARNESS_MODEL=gpt-6.3-astra HARNESS_CRITIC_MODEL=gpt-6.3-astra
export LR_CHAIR_JUDGE_MODEL=gpt-6.3-astra LR_PROCEDURAL_MODEL=gpt-6.3-astra LR_COMPLETENESS_MODEL=gpt-6.3-astra
export LR_IMAGE_PROVIDER=codex
if env | grep -qE '^(OPENAI_API_KEY|OPENAI_BASE_URL|ANTHROPIC_API_KEY|GEMINI_API_KEY|ATLAS_KEY|AWS_SECRET_ACCESS_KEY)='; then exit 72; fi
codex login status 2>&1 | grep -Fx 'Logged in using ChatGPT'
weights=/work/cache/weights
mkdir -p "$weights/trellis2_4b_local" "$weights/.flex_gemm" /work/runs
for folder in hub dinov3; do
  if [[ ! -e "$weights/$folder" ]]; then ln -s "$native/weights/$folder" "$weights/$folder"; fi
done
checkpoint="$weights/trellis2_4b_local"
if [[ ! -e "$checkpoint/ckpts" ]]; then ln -s "$native/weights/trellis2_4b_local/ckpts" "$checkpoint/ckpts"; fi
if [[ ! -f "$checkpoint/pipeline.json" ]]; then cp "$native/weights/trellis2_4b_local/pipeline.json" "$checkpoint/pipeline.json"; fi
export LITEREALITY_WEIGHTS="$weights" TORCH_HOME=/work/cache/torch
cd /work
py="$repo/.venv/bin/python"
if [[ "$1" == preflight ]];then
 cmp /inputs/sample/roomplan/room.usdz /inputs/sample/room.usdz
 "$py" -c 'from pathlib import Path;from litereality_agent.codex_reference import verify_public_scan; verify_public_scan(Path("/inputs/sample"));import cv2,open3d;import litereality_agent.pipeline.scene_init.flow;print("scan checks passed")'
 "$native/trellis-env/bin/python" -c 'from litereality_agent.models.trellis.inference import DEFAULT_MODEL,prepare_local_model;from pathlib import Path; p=Path(prepare_local_model(DEFAULT_MODEL)); assert (p/"ckpts").is_dir();import trellis2;print(p)'
 "$LITEREALITY_BLENDER" -b -t 2 --factory-startup --offline-mode --python-expr 'import bpy;print(bpy.app.version_string)'
 exit
fi
exec "$py" -u -m litereality_agent run /inputs/sample --output-root /work/runs --through publish --strict
