"""Run one registered stage of the three-room extension under the existing study locks."""

import argparse
from contextlib import chdir, ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

import ablation_meter as meter
from checkpoint import atomic_json, digest, valid_index
import final_metrics
from finish import read, transfer
import run
import v9_assets


def build(root, name, row, vanilla):
    target = root / "runs" / (name + ("-vanilla" if vanilla else "-routed"))
    raw = root.parent / "inputs/converted" / row["location"]
    manifest = raw / "input-split.json"
    if digest(manifest) != row["manifest"]:
        raise ValueError("Changed raw input")
    if target.exists():
        raise FileExistsError("Inspect previous attempt before any resumption")
    flags = (["--workflow", "vanilla", "--no-fit"] if vanilla else
             ["--workflow", "routed", "--editor-packet", "tools"])
    subprocess.run([sys.executable, "-B", "-u", run.CODE / "run.py", raw, manifest, target,
                    *flags], check=True)
    if digest(target / "split.json") != row["split"]:
        raise ValueError("Different split")
    if vanilla and (target / "jobs/survey").exists():
        raise ValueError("Unexpected perception")
    if not vanilla:
        import replay_audit
        with chdir(target):
            replay_audit.audit("jobs/room/work/scene.glb", "jobs/rebuild/work/scene.glb")
    measured = final_metrics.evaluate(target, data=root.parent / "inputs", name=name)
    if set(map(int, measured["frames"])) != set(read(manifest)["review_frames"]):
        raise ValueError("Different scoring cameras")
    atomic_json(target / "measurement.json", measured)


def screen(source, room):
    """Keep the human check of masked objects separate from model dispatch."""
    import atlas_views

    graph = read(source / "jobs/room/work/graph.json")
    decisions = {}
    for key in sorted(atlas_views.eligible_objects(source)):
        row = dict(name=graph[key]["name"], route=graph[key]["route"])
        decisions[key] = row
        packet = room / (key + ".npz")
        try:
            atlas_views.pack(source, key, packet)
        except ValueError as exc:
            if str(exc) not in ("Need at least two supported modeling views",
                                "No measured object extent", "Degenerate object extent"):
                raise
            row["excluded"] = str(exc)
            continue
        with np.load(packet) as data:
            support = atlas_views.support_fraction(json.loads(str(data["meta"]))["views"], data)
        row.update(packet=digest(packet), support=support)
        if sum(v >= 0.5 for v in support.values()) < 2:
            row["excluded"] = "Insufficient multi-view support"
    atomic_json(room / "screen.json", decisions)
    if all("excluded" in entry for entry in decisions.values()):
        reasons = {key: entry["excluded"] for key, entry in decisions.items()}
        atomic_json(room / "no-atlas.json", dict(room=room.name, split=digest(source / "split.json"),
                                                 reasons=reasons))


def mesh_candidates(source, room, budget):
    """Run local TRELLIS.2 only for reviewed crops bound to this room's measurements."""
    graph = source / "jobs/room/work/graph.json"
    if digest(graph) != read(source / "jobs/room/input.json")["graph.json"]:
        raise ValueError("Changed graph")
    screened = read(room / "screen.json")
    binding = room / "binding.json"
    for key, packet in read(binding)["packets"].items():
        row = screened[key]
        if "excluded" in row or row["packet"] != packet["packet"]:
            raise ValueError("Unscreened object")
    pin = digest(binding)
    proposals = v9_assets.prepare(room, pin, source)
    dispatch = room / "dispatch.json"
    if dispatch.exists() or (room / "meshes").exists():
        raise FileExistsError("Previous mesh generation")
    atomic_json(dispatch, dict(budget=budget, packet=pin, graph=digest(graph), start=time.time()))
    v9_assets.generate(room)
    meshes, failures = v9_assets.mesh_results(room, proposals)
    atomic_json(room / "outputs.json", dict(generation=digest(room / "generation.json"),
                                            dispatch=digest(dispatch), meshes=meshes, failures=failures))


def materials(source, room):
    import single_review
    import v9_arm

    asset = source / "jobs/aligned/work/scene.glb"
    if digest(asset) != read(source / "delivery.json")["sha256"]:
        raise ValueError("Different draft")
    work = room / "appearance"
    work.mkdir()
    with chdir(work):
        single_review.materials(source, asset)
        v9_arm.verify_materials(source, asset, work)
        transfer(work / "materials.json", room / "materials.json")


def revise(source, room, guided):
    """Only the feedback arm sees findings. Both editors receive the same frozen assets."""
    import refine_room
    import replay_audit
    import self_refinement
    import v9_arm

    arm = room / "arm.json"
    config = v9_arm.registration(source, room)
    if guided:
        atomic_json(arm, config)
    elif read(arm) != config:
        raise ValueError("Changed inputs between repairs")
    repair = room / ("guided" if guided else "repair")
    repair.mkdir()
    with chdir(repair):
        if guided:
            v9_arm.edit(source, room)
        else:
            asset = refine_room.freeze(source)
            Path("raw").symlink_to((source / "raw").resolve(strict=True))
            for name in ("split.json", "jobs/room/work/groups.json"):
                transfer(source / name, Path(name))
            review = v9_arm.common_review(source, asset)
            if review["verdict"]["issues"]:
                self_refinement.neutral_packet(source, room / "guided", review)
                refine_room.run_arm(source, asset, review, "targeted")
            else:
                refine_room.record_no_repair(review)
            refine_room.account(source, ["review", "targeted", "targeted-review"])
        if Path("jobs/targeted/rebuild.json").exists():
            replay_audit.audit("jobs/targeted/work/candidate.glb",
                               "jobs/targeted-replay/work/candidate.glb")
        measured = final_metrics.evaluate(source, repair, "targeted", room.parents[1] / "inputs",
                                          room.name)
        decision = read("targeted.json" if Path("targeted.json").exists() else "no-repair.json")
        if (measured["sha256"] != decision["sha256"]
                or set(map(int, measured["frames"])) != set(read("split.json")["review_frames"])):
            raise ValueError("Different selection or scoring cameras")
        atomic_json("measurement.json", measured)


def check_predecessors(root, name, pin):
    for prior in meter.SECOND_ROOMS[:meter.SECOND_ROOMS.index(name)]:
        receipt = read(root / prior / "accepted.json")
        if (receipt["room"] != prior or receipt["registration"] != pin
                or len(receipt["endpoints"]) != 6 or not valid_index(root, receipt["files"])):
            raise ValueError("Preceding room failed acceptance")


def main():
    root = Path(os.environ["CONTROL_ROOT"])
    repeat = root.name == meter.REPLICATION
    roster = meter.SECOND_ROOMS if repeat else meter.EXPANSIONS[root.name]
    parser = argparse.ArgumentParser()
    parser.add_argument("room", choices=roster)
    stages = ["vanilla", "planned", "review", "prepare", "draft", "screen", "meshes",
              "materials", "guided", "self"]
    if repeat:
        stages.remove("vanilla")
    if root.name == "expand-02" or repeat:
        stages.append("autonomous")
    parser.add_argument("stage", choices=stages)
    parser.add_argument("pin")
    args = parser.parse_args()
    room = root / args.room
    source = root / "runs" / (args.room + "-routed")
    manifest = source.parent / "registration.json"
    if root != Path.cwd() or digest(manifest) != args.pin:
        raise ValueError("Unregistered expansion")
    registration = read(manifest)
    if tuple(registration["rooms"]) != roster or not valid_index(root, registration["controls"]):
        raise ValueError("Changed roster or metering")
    code = {"vanilla": "vanilla", "planned": "planned",
            "draft": args.room + "/build"}.get(args.stage, "revise")
    if run.CODE != root / code / "runner":
        raise ValueError("Wrong stage controller")
    if args.stage != "draft" and not valid_index(root, registration["controllers"][code]):
        raise ValueError("Controller changed")
    with ExitStack() as stack:
        budget = v9_assets.exclusive(root.parent, stack)
        meter.check_idle(root)
        if repeat:
            from replicate import verify_pilot
            verify_pilot()
            for previous in roster[:roster.index(args.room)]:
                sealed = read(root / previous / "fresh.json")
                if (sealed["room"] != previous or len(sealed["scores"]) != 6
                        or not valid_index(root, sealed["files"])):
                    raise ValueError("Unverified previous replication")
        if root.name == "expand-02":
            check_predecessors(root, args.room, args.pin)
        job = room / (args.stage + "-dispatch.json")
        if job.exists():
            raise FileExistsError(job)
        state = dict(start=time.time(), controller=digest(__file__), budget=budget, pin=args.pin)
        atomic_json(job, state)
        try:
            if args.stage in ("vanilla", "planned"):
                build(root, args.room, registration["rooms"][args.room], args.stage == "vanilla")
            elif args.stage == "review":
                subprocess.run([sys.executable, "-B", "-u", run.CODE / "refine_room.py", source,
                                source.with_name(source.name + "-targeted"), "--through", "review"],
                               check=True)
            elif args.stage == "screen":
                screen(source, room)
            elif args.stage == "meshes":
                mesh_candidates(source, room, budget)
            elif args.stage == "materials":
                materials(source, room)
            elif args.stage in ("guided", "self"):
                revise(source, room, args.stage == "guided")
            elif args.stage == "autonomous":
                import unplanned_repair
                draft = unplanned_repair.source_for(args.room)
                output = room / "autonomous"
                output.mkdir()
                with chdir(output):
                    unplanned_repair.run_room(args.room, draft)
            else:
                import no_explicit_planner
                if args.stage == "prepare":
                    no_explicit_planner.prepare(room, source)
                else:
                    no_explicit_planner.execute(room, source)
                    draft = room / "draft"
                    state["draft"] = [digest(draft / f) for f in (
                        "jobs/aligned/work/scene.glb", "split.json", "measurement.json")]
            state["complete"] = True
        finally:
            state["end"] = time.time()
            atomic_json(job, state)


if __name__ == "__main__":
    main()
