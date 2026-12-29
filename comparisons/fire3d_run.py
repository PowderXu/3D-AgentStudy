"""Run the registered Fire3D video adaptation under the existing study locks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

STUDY = Path("/opt/dlami/nvme/3dhome-research-1220/study-store/rev2")
INSTALL = STUDY / "comparisons/external-models/fire3d-84d4246b"
CLIPS = STUDY / "comparisons/fire-trio-01"
RECEIPTS = {
    "arkit-42444953": "ddbf2d428522c7c3e7fd39f961777bdb717376595cc02ede184f5ea3ebc3171d",
    "mushroom-honka": "6141bca9a38a79b098f80e05fa62212589f1efb4af7d8af1e4a3f9d4840eac6b",
    "replica-room1": "07acda34485f209382ce99521681e592e233c46a8958cecb16e884276733798d",
}


def inside(room, run):
    """Keep both inherited descriptors locked throughout model execution."""
    if run:
        import fcntl
        import stat
        for fd in (0, 1):
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise RuntimeError("Missing study lock")
            os.dup2(fd, fd + 3, inheritable=True)
            fcntl.flock(fd + 3, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.dup2(2, 1)
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        os.execv(sys.executable, [
            sys.executable, "-Bu", "eval/unified_percept_recon.py", "--dataset", "imaginarium",
            "--scene-id", room, "--output-root", "/output", "--gpu", "0",
            "--protocol", "/input/protocol.json", "--fire3d-test-root", "/input",
            "--no-evaluate", "--skip-render",
        ])

    from types import SimpleNamespace
    import numpy as np
    from utils import data_imaginarium as loader
    from eval import unified_percept_recon as driver
    from models.dino_anyup import load_anyup_upsampler

    if any(Path(p).exists() for p in ("/dev/nvidia0", "/home/ubuntu/.codex", STUDY / "inputs")):
        raise RuntimeError("Unexpected device, account or reference data")
    if not Path("/app/third_party/dinov3/hubconf.py").is_file():
        raise ValueError("Missing local DINOv3")
    net = load_anyup_upsampler({}, "cpu")
    print("Offline AnyUp", type(net.cross_decode).__name__, flush=True)
    data = Path("/input/Imaginarium")
    manifest = json.loads(Path("/input/manifest.json").read_text())
    records = loader.load_imaginarium_data(data)
    scene, = manifest["scenes"]
    if scene["scene_id"] != room or driver.DATASETS["imaginarium"].base_manifest.read_bytes() != Path("/input/manifest.json").read_bytes():
        raise ValueError("Different scene manifest")
    pose = loader.get_inference_data(records, 0, 16)
    args = SimpleNamespace(dino_upsample=4, perception_result_dir="/tmp")
    geometry = loader.reconstruction(args, manifest, scene, data)
    n = scene["num_frames"]
    for points, size in ((pose["points"], n * 24 * 32), (geometry["all_points"], n * 48 * 64)):
        if points.shape != (size, 3) or not np.isfinite(points).all() or points.max() > 24:
            raise ValueError("Point grid outside the calibrated model domain")
        print(room, points.shape, points.max(axis=0), flush=True)


def launch(room, output=None):
    source = INSTALL / "src"
    package = CLIPS / room / "bundle"
    tools = CLIPS / "code/comparisons"
    venv = INSTALL / "env"
    cuda = Path("/opt/dlami/nvme/office-worldmirror-1215-01/cuda")
    python = Path("/home/ubuntu/.local/share/uv/python/cpython-3.10.22-linux-x86_64-gnu")
    short = python.with_name("cpython-3.10-linux-x86_64-gnu")
    mounts = [str(venv), str(python), f"{python}:{short}", str(cuda), str(INSTALL / "dinov3"),
              f"{source}:/app", f"{INSTALL}/checkpoints:/app/checkpoints", f"{package}:/input",
              f"{INSTALL}/runtime:/torch",
              f"{Path(__file__).resolve()}:/check.py",
              f"{tools}/fire3d_loader.py:/app/utils/data_imaginarium.py",
              f"{package}/manifest.json:/app/benchmarks/scene_reconstruction/manifests/imaginarium_v1.json",
              f"{package}/run_lc64_geometry.py:/app/benchmarks/scene_reconstruction/run_lc64_geometry.py"]
    options = [
        "WorkingDirectory=/app", "UMask=0077", "PrivateNetwork=yes", "PrivateIPC=yes",
        "PrivateTmp=yes", "ProtectHome=tmpfs", "ProtectProc=invisible", "NoNewPrivileges=yes",
        "CapabilityBoundingSet=", "ProtectSystem=strict",
        "TemporaryFileSystem=/opt/dlami/nvme:ro /var/lib:ro /var/log:ro /run:ro",
        "BindReadOnlyPaths=" + " ".join(mounts),
    ]
    if output is None:
        options.extend(["PrivateDevices=yes", "CPUQuota=45%", "Nice=17", "MemoryMax=6G", "RuntimeMaxSec=600"])
    else:
        options.extend([f"BindPaths={output}:/output", "MemoryMax=48G", "RuntimeMaxSec=7500"])
    return [
        "sudo", "-n", "/usr/bin/systemd-run", "--quiet", "--wait", "--pipe", "--collect",
        "--service-type=exec", "--uid=ubuntu", "--gid=ubuntu", "--unit=home-fire-video-" + room,
        *("--property=" + opt for opt in options), "/usr/bin/env", "-i", "HOME=/tmp",
        f"PATH={venv}/bin:{cuda}/bin:/usr/bin:/bin", "PYTHONPATH=/app", "LANG=C.UTF-8",
        f"CUDA_HOME={cuda}", f"LD_LIBRARY_PATH={venv}/lib/python3.10/site-packages/torch/lib:{cuda}/lib64",
        "TORCH_HOME=/torch", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "OMP_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=1",
        "PYTHONDONTWRITEBYTECODE=1", "PYTHONNOUSERSITE=1", "TORCH_CUDA_ARCH_LIST=8.9",
        str(venv / "bin/python"), "-B", "/check.py", room, *(["--run"] if output else []),
    ]


def weights():
    from checkpoint import digest

    root = INSTALL / "checkpoints/Fire3D"
    manifest = root / "manifest.json"
    if digest(manifest) != "49ff39f2017ae754b9276d4a09e87016a47a11df9de10bccdd5567a73e510bea":
        raise ValueError("Wrong model version")
    # The downloader verified SHA-256 on arrival. Check every downloaded file again at dispatch.
    for row in json.loads(manifest.read_text())["files"]:
        path = root / row["path"]
        if path.is_symlink() or path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError(f"Different Fire3D weights {path}")
    return digest(manifest)


def outside(room, run):
    from checkpoint import digest, valid_index

    if digest(INSTALL / "runtime/hub/checkpoints/anyup_multi_backbone.pth") != (
        "b6cc407da8986c7e5c9098e61f7531767a9aca8fff20a1bc6c99d488e61aac59"
    ):
        raise ValueError("Different AnyUp weights")
    root = CLIPS / room
    receipt = json.loads((root / "receipt.json").read_text())
    files = root / "bundle"
    if (digest(root / "receipt.json") != RECEIPTS[room] or receipt["room"] != room
            or digest(CLIPS / "code/comparisons/fire3d_loader.py") != receipt["loader"]
            or not valid_index(files, receipt["files"])
            or {str(p.relative_to(files)) for p in files.rglob("*") if p.is_file()} != receipt["files"].keys()):
        raise ValueError("Unverified input bundle")
    if not run:
        subprocess.run(launch(room), check=True)
        return
    import room_worker

    job = STUDY / "comparisons/trio-fire" / room
    if job.exists():
        raise FileExistsError("Preserve the original Fire3D dispatch")
    identity = dict(room=room, inputs=RECEIPTS[room], weights=weights(), launcher=digest(__file__))
    out = job / "output"
    with room_worker.measured(STUDY, job, identity) as locks:
        out.mkdir()
        with (job / "worker.log").open("x") as worker:
            result = subprocess.run(launch(room, out), stdin=locks[0], stdout=locks[1], stderr=worker)
    meshes = list(out.rglob("predicted_textured_world_scene.glb"))
    room_worker.finish(job, result.returncode, meshes={str(p.relative_to(out)): digest(p) for p in meshes})
    result.check_returncode()
    if len(meshes) != 1:
        raise ValueError("Missing or ambiguous world-space mesh")
    print(room, digest(job / "exit.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("room", choices=RECEIPTS)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if Path(__file__) == Path("/check.py"):
        inside(args.room, args.run)
    else:
        outside(args.room, args.run)
