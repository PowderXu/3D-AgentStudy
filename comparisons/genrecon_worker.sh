#!/bin/bash
# Use the Office pilot installation. Mount one calibrated capture and no evaluation data.
set -euo pipefail
umask 077
mode=$1
m3=$2
room=$3
out=$4
checked_files=$5
venv="$HOME/3dhome-native-office/trellis-env"
python="$HOME/.local/share/uv/python/cpython-3.10.22-linux-x86_64-gnu"
weights=/opt/dlami/nvme/3dhome-native-office-ubuntu/weights
stages="$m3/gr_tmp"

options=(--quiet --wait --pipe --collect --service-type=exec --uid=ubuntu --gid=ubuntu
  -p WorkingDirectory=/app -p UMask=0077 -p MemoryMax=30G -p RuntimeMaxSec=1500
  -p PrivateNetwork=yes -p ProtectSystem=strict -p ProtectHome=tmpfs -p PrivateTmp=yes
  -p NoNewPrivileges=yes -p ProtectProc=invisible -p 'CapabilityBoundingSet='
  -p 'TemporaryFileSystem=/opt/dlami/nvme:ro /run:ro /var/lib:ro /var/log:ro /work:ro'
  -p "BindReadOnlyPaths=$venv $python $m3/GenRecon:/app $m3/gr_lib:/python"
  -p "BindReadOnlyPaths=$weights:/weights $m3/gen-weights:/gen $room:/work/input"
  -p "BindReadOnlyPaths=$stages/pipeline.json:/work/pipeline.json")
for stage in sparse_structure shape_slat texture_slat; do
    options+=(-p "BindReadOnlyPaths=$stages/$stage:/work/$stage")
done

if [[ $mode == check ]]; then
    options+=(-p PrivateDevices=yes -p CPUQuota=40% -p CPUSchedulingPolicy=idle -p IOSchedulingClass=idle)
    command=(-c '
from pathlib import Path
import json
assert not Path("/dev/nvidia0").exists()
assert not Path("/work/office").exists()
assert Path("/work/input/colmap/cameras.txt").is_file()
assert Path("/work/input/rgb/00001.png").is_file()
for stage in ("sparse_structure", "shape_slat", "texture_slat"):
    assert Path(f"/work/{stage}/ckpts/{stage}.pt").resolve(strict=True) == Path(f"/gen/{stage}.pt")
    assert Path(f"/work/{stage}/config.json").is_file()
cfg=json.loads(Path("/work/pipeline.json").read_text())
for name, path in cfg["args"]["models"].items():
    if "decoder" in name:
        assert Path(path + ".json").is_file() and Path(path + ".safetensors").is_file()
assert Path("/weights/dinov3/config.json").is_file()
print("Offline mounts available without GPU access")
')
elif [[ $mode == infer ]]; then
    options+=(--unit=home-genrecon-inference -p "BindPaths=$out:/output")
    command=(reconstruct_scene.py --mode Iphone --path /work/input --output_path /output
      --pipeline 512 --num_imgs_per_scene 32 --seed 0 --pipeline_config /work/pipeline.json
      --ss_ckpt /work/sparse_structure/ckpts/sparse_structure.pt
      --shape_ckpt /work/shape_slat/ckpts/shape_slat.pt
      --tex_ckpt /work/texture_slat/ckpts/texture_slat.pt)
else
    exit 2
fi

exec sudo -n systemd-run "${options[@]}" /usr/bin/env -i HOME=/tmp PATH="$venv/bin:/usr/bin:/bin" \
  PYTHONPATH="/python:/app:$venv/lib/python3.10/site-packages" XDG_CACHE_HOME=/tmp \
  HF_HOME=/weights HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers \
  PYTHONDONTWRITEBYTECODE=1 "$python/bin/python3.10" -c '
# --pipe preserves both read-only lock descriptors even if the dispatcher exits.
import fcntl, json, os, stat, sys
os.dup2(0, 3, inheritable=True)
os.dup2(1, 4, inheritable=True)
os.dup2(2, 1)
os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
for fd in (3, 4):
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        raise RuntimeError("Missing queue or measurement lock")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
for path, expected in json.loads(sys.argv[1]).items():
    s = os.stat(path)
    if [s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns] != expected:
        raise RuntimeError(f"Mount differs from the hashed file at {path}")
os.execv(sys.executable, [sys.executable, *sys.argv[2:]])
' "$checked_files" "${command[@]}"
