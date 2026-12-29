#!/bin/bash
set -euo pipefail
arm=$1
mode=$2
[[ "$arm" =~ ^[a-z][a-z0-9-]+$ && "$mode" =~ ^(run|preflight|freeze|acceptance)$ ]]
root=$PWD
base=$root/$arm
native=/home/ubuntu/3dhome-native-office
runtime=$native/LiteReality-Agent
tools=/home/ubuntu/3dhome-native-tools
opts=(--quiet --wait --pipe --collect --service-type=exec --unit="research-lr-$arm-$mode"
 -p User=ubuntu -p Group=ubuntu -p WorkingDirectory=/work -p UMask=0077
 -p PrivateTmp=yes -p PrivateMounts=yes -p PrivateIPC=yes -p ProtectSystem=strict
 -p ProtectHome=tmpfs -p 'TemporaryFileSystem=/opt/dlami/nvme:ro /var/lib:ro /var/log:ro /run:ro'
 -p ProtectProc=invisible -p NoNewPrivileges=yes -p 'CapabilityBoundingSet='
 -p ProtectKernelTunables=yes -p ProtectKernelModules=yes -p ProtectControlGroups=yes
 -p 'InaccessiblePaths=-/usr/local/lib/3dhome-run-ops -/usr/local/lib/3dhome-product-search'
 -p 'IPAddressDeny=169.254.169.254/32 fd00:ec2::254/128'
 -p "BindPaths=$base/work:/work" -p 'ReadWritePaths=/work'
 -p MemoryMax=48G -p OOMPolicy=continue -p RuntimeMaxSec=7500)
ro() { opts+=(-p "BindReadOnlyPaths=$1"); }
ro "$base/application:/application $base/inputs:/inputs"
entry=/application/native.sh
if [[ "$mode" == freeze || "$mode" == acceptance ]]; then
  # The official compiler resolves public Poly Haven material IDs on each build.
  ro /run/systemd/resolve/stub-resolv.conf
  entry=/application/export.sh
else
  opts+=(-p "BindPaths=$base/account:/account" -p 'ReadWritePaths=/account')
  ro "/home/ubuntu/.codex/auth.json:/account/auth.json /run/systemd/resolve/stub-resolv.conf"
fi
# The scene validator and local reconstruction share the same host memory.
ro "$root/trellis.lock:/var/lib/3dhome-validation/whole-room.lock"
ro "$root/trellis.lock:/application/trellis.lock"
for name in src models.env uv.lock pyproject.toml; do ro "$root/repo/$name:$runtime/$name"; done
ro "$runtime/.venv"
ro "$native/trellis-env"
for name in trellis2 o-voxel configs; do ro "$runtime/TRELLIS.2/$name"; done
for name in trellis2_4b_local dinov3 hub; do ro "${LR_WEIGHT_PATH:?}/$name:$native/weights/$name"; done
for name in bin blender-5.1.2 cuda-12.4.1 node-24.23.0 ubuntu-libs uv-0.13.10 headless-libs.sh; do ro "$tools/$name"; done
ro /home/ubuntu/.local/share/uv/python
ro /var/lib/dpkg
ro "/home/ubuntu/.codex/packages/standalone/releases/0.174.0-x86_64-unknown-linux-musl:/home/ubuntu/.codex/packages/standalone/current"
exec sudo -n /usr/bin/systemd-run "${opts[@]}" /usr/bin/env -i HOME=/work/home CODEX_HOME=/account USER=ubuntu LANG=C.UTF-8 XDG_CACHE_HOME=/work/cache PYTHONDONTWRITEBYTECODE=1 \
 LD_LIBRARY_PATH="$tools/ubuntu-libs/usr/lib/x86_64-linux-gnu" BLENDER_PATH="$tools/blender-5.1.2" CUDA_HOME="$tools/cuda-12.4.1" \
 PATH="$tools/bin:$tools/node-24.23.0/bin:$tools/cuda-12.4.1/bin:$tools/blender-5.1.2:/usr/local/bin:/usr/bin:/bin" /bin/bash "$entry" "$mode"
