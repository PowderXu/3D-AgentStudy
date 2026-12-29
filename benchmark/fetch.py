"""Integrity-checked local staging of the preselected public research inputs. No model access."""

import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from zipfile import ZipFile

APPLE = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw"
VISITS = (
    "41069021",
    "42444953",
    "42897521",
    "42899611",
    "45260854",
    "45663149",
    "47331651",
    "47333934",
    "47430023",
    "47895771",
)
REPLICA = "https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip"


def download(url, dst, size=None, md5=None):
    dst.parent.mkdir(parents=True, exist_ok=True)
    receipt = dst.with_name(dst.name + ".verified")
    if receipt.exists() and dst.is_file():
        info = json.loads(receipt.read_text())
        with dst.open("rb") as stream:
            if (
                info["source"] == url
                and info["sha256"] == hashlib.file_digest(stream, "sha256").hexdigest()
            ):
                return
        raise ValueError(f"Unexpected existing file {dst}")
    pending = dst.with_name(dst.name + ".partial")
    offset = pending.stat().st_size if pending.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with urlopen(Request(url, headers=headers), timeout=100) as response:
        if response.status == 206 and offset:
            span = response.headers.get("Content-Range", "")
            if not span.startswith(f"bytes {offset}-"):
                raise ValueError(f"Noncontiguous response {span}")
            n = int(span.split("/")[1])
            mode = "ab"
        elif response.status == 200:
            n = int(response.headers.get("Content-Length", 0))
            mode = "wb"
        else:
            raise ValueError(f"Unexpected response {response.status}")
        with pending.open(mode) as stream:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                stream.write(chunk)
    sha = hashlib.sha256()
    checksum = hashlib.md5(usedforsecurity=False)
    with pending.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
            checksum.update(chunk)
    length = pending.stat().st_size
    if (
        not length
        or (n and n != length)
        or (size and size != length)
        or (md5 and checksum.hexdigest() != md5)
    ):
        raise ValueError(f"Integrity check failed on {dst}")
    if dst.suffix == ".zip":
        with ZipFile(pending) as archive:
            bad_member = archive.testzip()
            if bad_member:
                raise ValueError(f"ZIP mismatch {bad_member}")
    pending.replace(dst)
    info = {"source": url, "bytes": length, "sha256": sha.hexdigest(), "provider_md5": md5}
    receipt.write_text(json.dumps(info, indent=2))
    print(dst, length, flush=True)


def mushroom(root, *, kinect=False):
    records = ("10209072",) if kinect else ("10230733", "10808829", "13986996")
    for record in records:
        url = "https://zenodo.org/api/records/" + record
        path = root / f"{record}.json"
        download(url, path)
        data = json.loads(path.read_text())
        if data["metadata"]["license"]["id"] != "cc-by-4.0":
            raise ValueError(f"Review license for {record}")
        for item in data["files"]:
            name = item["key"]
            if kinect and name not in ("activity_kinect.tar.gz", "koivu_kinect.tar.gz"):
                continue
            if Path(name).name != name or not item["checksum"].startswith("md5:"):
                raise ValueError(name)
            yield (
                f"https://zenodo.org/records/{record}/files/{name}",
                root / name,
                item["size"],
                item["checksum"][4:],
            )


def apple(root, videos=VISITS):
    download(APPLE + "/metadata.csv", root / "metadata.csv")
    with (root / "metadata.csv").open() as stream:
        metadata = {r["video_id"]: r for r in csv.DictReader(stream)}
    visits = {metadata[i]["visit_id"] for i in videos}
    if len(visits) != len(videos) or visits & {"", "NA"}:
        raise ValueError("Duplicate or missing visit")
    for video in videos:
        if metadata[video]["fold"] != "Validation" or metadata[video]["is_in_threedod"] != "True":
            raise ValueError("Expected a validation video with 3D labels")
        for name in (
            "lowres_wide.traj",
            "lowres_wide_intrinsics.zip",
            "lowres_depth.zip",
            "lowres_wide.zip",
            f"{video}_3dod_annotation.json",
        ):
            yield f"{APPLE}/Validation/{video}/{name}", root / video / name


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("source", choices=["mushroom", "kinect", "arkit", "replica"])
    args = parser.parse_args()
    directory = args.root / args.source
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / "fetch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.source in ("mushroom", "kinect"):
            requests = mushroom(directory, kinect=args.source == "kinect")
        elif args.source == "arkit":
            requests = apple(directory)
        else:
            requests = [(REPLICA, directory / "Replica.zip")]
        failed = []
        for request in requests:
            try:
                download(*request)
            except (HTTPError, URLError, OSError, ValueError) as error:
                failed.append([str(request[1]), str(error)])
                print(failed[-1], flush=True)
                if getattr(error, "code", None) in (403, 429):
                    break
            time.sleep(1)
        if failed:
            raise RuntimeError(failed)
