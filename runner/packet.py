"""Prepare a fresh editor workspace using measured coordinates and an anonymous scan inventory."""

import ast
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from lift import load_masks, support
from scan import split, digest, inputs, root, train, write
from tools.evidence import catalog, choose_frames
from finish import check_job, read, transfer


def xyz(points):
    return points[..., [0, 2, 1]] * [1, -1, 1]


def roomplan(path):
    result = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.startswith("assets/Parametric/") or not name.endswith(".usda"):
                continue
            doc = archive.read(name).decode()

            def field(key):
                return np.asarray(ast.literal_eval(re.search(key + " = (.*)", doc)[1]))

            mat = field("xformOp:transform")
            item = dict(
                center=xyz(mat[3, :3]).round(5).tolist(),
                yaw=round(float(np.arctan2(-mat[0, 2], mat[0, 0])), 6),
            )
            if "/Floors/" in name:
                item["points"] = xyz(field("points") @ mat[:3, :3] + mat[3, :3]).round(5).tolist()
                item["triangles"] = field("faceVertexIndices").reshape(-1, 3).tolist()
            else:
                item["size"] = field("xformOp:scale")[[0, 2, 1]].round(5).tolist()
            result[Path(name).stem] = item
    return result


def estimates(work):
    file = Path("run/scan/inventory.json")
    assert digest(file) == Path("run/survey.lock").read_text()
    inventory = json.loads(file.read_text())
    observations = {key: [] for key in inventory}
    for f in train:
        keys = [k for k, item in inventory.items() if item["masks"].get(str(f), {}).get("usable")]
        if not keys:
            continue
        for k, points in zip(keys, load_masks(f, keys)[0]):
            if len(points):
                observations[k].append(xyz(points))
    rows = ["id|name|kind|centerXYZ mm|spanXYZ mm|multi-view points/total|source frames"]
    clouds = {}
    for k, item in inventory.items():
        groups = observations[k]
        raw = np.vstack(groups) if groups else np.zeros((0, 3))
        keep, count = support(raw, groups)
        pts = raw[keep] if count >= max(5, 0.10 * len(raw)) else raw
        clouds[k] = raw.astype("f")
        center = span = "-"
        if len(pts):
            lo, hi = np.percentile(pts, [2, 98], axis=0)
            center = " ".join(map(str, np.rint(500 * (lo + hi)).astype(int)))
            span = " ".join(map(str, np.rint(1000 * (hi - lo)).astype(int)))
        rows.append(
            "|".join(
                [
                    k,
                    item["name"],
                    item["kind"],
                    center,
                    span,
                    f"{count}/{len(raw)}",
                    ",".join(item["boxes"]),
                ]
            )
        )
    (work / "objects.txt").write_text("\n".join(rows))
    np.savez_compressed(work / "points.npz", **clouds)
    write(work / "observations.json", inventory)
    print("objects", len(inventory), "with depth", sum(bool(len(x)) for x in clouds.values()))


def handoff(work):
    """Carry the build and its local dependencies to a new editor, without the first session's history."""
    source = Path("jobs/builder/work")
    check_job(source)
    locked = read(source.parent / "input.json")
    artifacts = read(source.parent / "receipt.json")["artifacts"]
    for name in ("scene.glb", "build.py", "groups.json"):
        if name not in artifacts:
            raise ValueError(f"Builder missing {name}")
    files = {}
    for path in sorted(source.rglob("*")):
        key = str(path.relative_to(source))
        if (
            key in locked
            or path.match("page*.jpg")
            or path.suffix.lower()
            not in {
                ".py",
                ".json",
                ".png",
                ".jpg",
                ".jpeg",
                ".webp",
                ".exr",
                ".npy",
                ".npz",
                ".glb",
                ".blend",
            }
        ):
            continue
        if (work / key).exists() or path.is_symlink() or not path.is_file():
            raise ValueError(f"Unsafe or conflicting handoff file: {key}")
        transfer(path, work / key)
        files[key] = digest(path)
    write(
        work.parent / "handoff.json",
        dict(
            builder=digest(source.parent / "receipt.json"),
            editable=files,
        ),
    )


def stage(job):
    work = Path("jobs", job, "work")
    work.mkdir(parents=True, exist_ok=False)
    poses, ks, photos = inputs()
    workflow = read("run/workflow.json")
    inventory = work
    if workflow == "private-survey":
        inventory = Path("run/private-survey")
        inventory.mkdir(exist_ok=True)
    estimates(inventory)
    if split["layout"]:
        write(work / "room.json", roomplan(root / "room.usdz"))
    cameras = {}
    for i, pose, k in zip(train, poses, ks):
        row = dict(c2w=pose.tolist(), K=k.tolist())
        source = json.loads((root / f"frame_{i:05}.json").read_text())
        if "valid_rect_depth" in source:
            row["valid_rect_depth"] = source["valid_rect_depth"]
        cameras[str(i)] = row
    write(work / "cameras.json", cameras)
    for i in train:
        for name in [f"frame_{i:05}.jpg", f"conf_{i:05}.png", f"depth_{i:05}.png"]:
            shutil.copyfile(root / name, work / name)
    mode = json.loads(Path("run/editor-packet.json").read_text())
    attached = train
    if mode == "selected":
        records = catalog(inventory)
        anchors = [train[i] for i in np.linspace(0, len(train) - 1, min(5, len(train)), dtype=int)]
        picks, _ = choose_frames(records, records, train, 20, anchors)
        attached = [f for f in train if f in picks]
    write(work.parent / "overview.json", dict(mode=mode, frames=attached))
    # Only the initial overview changes. All original photographs remain accessible.
    indices = [i for i, f in enumerate(train) if f in attached]
    for j, group in enumerate(np.array_split(indices, (len(indices) + 19) // 20)):
        page = Image.new("RGB", (5 * 300, 4 * 400))
        for n, index in enumerate(group):
            tile = Image.open(photos[index]).transpose(Image.Transpose.ROTATE_270).resize((300, 400))
            draw = ImageDraw.Draw(tile)
            draw.rectangle((0, 0, 38, 23), fill="black")
            draw.text((2, 1), str(train[index]), fill="white", font_size=17)
            page.paste(tile, (n % 5 * 300, n // 5 * 400))
        page.save(work / f"page{j}.jpg", quality=92)
    task = (Path(__file__).resolve().parents[1] / "prompts/room.txt").read_text()
    if not split["layout"]:
        lines = task.splitlines()
        index = next(i for i, line in enumerate(lines) if line.startswith("- room.json"))
        lines[index] = (
            "- No RoomPlan is available. Infer the layout, floor height, vertical surfaces and openings from the supplied depth, camera poses and photographs. Use the Blender metric frame (x,-z,y from ARKit). Save your measured layout and uncertainties to layout.json alongside the export."
        )
        task = "\n".join(lines)
    if workflow == "private-survey":
        line = next(s for s in task.splitlines() if s.startswith("- objects.txt"))
        task = task.replace(
            line,
            "- Discover and measure the objects yourself from raw inputs. "
            + line[line.index("Tiles give frame IDs") :],
        )
        task = task.replace("matching inventory ID", "using your own IDs")
    if workflow == "handoff":
        if job == "builder":
            task = task.replace("the only 3D reconstruction editor", "the initial room builder")
            task = task.replace(
                "Time limit 1200 s.", "Aim to finish the first complete build in 480 s."
            )
            task += "\nA fresh editor will take over your scene and source for further refinement. Deliver the initial complete build before deadline.txt. All dependencies must be local.\n"
        else:
            task = task.replace("the only 3D reconstruction editor", "the final room editor")
            task = task.replace(
                "Time limit 1200 s.", "The build has consumed part of the shared 1200 s."
            )
            task = task.replace("Aim for the first detailed complete export by 8 minutes.", "")
            task += "\nContinue the supplied initial build. Inspect the current scene.glb from measured cameras, then revise any source, geometry, detail or material as needed. Re-export the complete scene and check it before deadline.txt.\n"
    if mode in ("tools", "selected"):
        guide = (Path(__file__).resolve().parents[1] / "prompts/check-tools.txt").read_text()
        if workflow == "private-survey":
            guide = guide[guide.index("Once scene.glb") :]
        (work / "check-tools.txt").write_text(guide)
        task += "\n" + guide
    if workflow == "routed":
        from routing import ASSEMBLY, route

        route(work)
        task += ASSEMBLY
    (work / "task.txt").write_text(task)
    immutable = {p.name: digest(p) for p in work.iterdir()}
    if workflow == "handoff" and job == "room":
        handoff(work)
    write(work.parent / "input.json", immutable)


if __name__ == "__main__":
    stage(sys.argv[1] if len(sys.argv) > 1 else "room")
