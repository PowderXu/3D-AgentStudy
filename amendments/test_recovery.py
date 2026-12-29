"""Regression cases for numerical replay and training-only layout diagnostics."""

from contextlib import chdir
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

import batch
import equivalence
import lr_layout_preview
import lr_resume
import lr_limit
import lr_scene
import preview_score
import layout_recovery
import lr_assets
import lr_sofa
import recovery
import room1_fit
import recovery_window


def triangle(path, *, dx=0.0, uv=0.0, textured=False, scale=1.0, alias=False, base=0.4):
    """Two dense attributes on one triangle, plus a controllable parent transform."""
    points = np.array([[dx, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4")
    coords = np.array([[uv, 0], [1, 0], [0, 1]], dtype="<f4")
    data = points.tobytes() + coords.tobytes()
    material = {"pbrMetallicRoughness": {"baseColorFactor": [base, 0.4, 0.4, 1]}}
    if textured:
        material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    doc = dict(
        asset={"version": "2.0"},
        scenes=[dict(nodes=[0])],
        nodes=[dict(scale=[scale] * 3, children=[1]), dict(name="triangle", mesh=0)],
        meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, TEXCOORD_0=1), material=0)])],
        materials=[material],
        buffers=[dict(byteLength=len(data))],
        bufferViews=[
            dict(buffer=0, byteLength=36),
            dict(buffer=0, byteOffset=32 if alias else 36, byteLength=24),
        ],
        accessors=[
            dict(bufferView=i, count=3, type=t, componentType=5126)
            for i, t in enumerate(("VEC3", "VEC2"))
        ],
    )
    if textured:
        png = BytesIO()
        Image.new("RGB", (2, 2), "blue").save(png, format="PNG")
        payload = png.getvalue()
        doc["textures"] = [dict(source=0)]
        doc["images"] = [dict(bufferView=2, mimeType="image/png")]
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(data), byteLength=len(payload)))
        data += payload
        doc["buffers"][0]["byteLength"] = len(data)
        data += b"\0" * (-len(data) % 4)
    header = json.dumps(doc).encode()
    header += b" " * (-len(header) % 4)
    prefix = struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(data), len(header), b"JSON")
    path.write_bytes(prefix + header + struct.pack("<I4s", len(data), b"BIN\0") + data)


class MissingAsset(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.assets = self.root / "reconstructed_objs"
        self.output = self.root / "new"
        self.output.mkdir()
        init = self.root / "object_init"
        for name in lr_assets.PROCEDURAL | lr_assets.OPENINGS:
            if name in lr_assets.OPENINGS:
                (init / "opening_refs/sample" / name).mkdir(parents=True)
            obj = self.assets / name
            obj.mkdir(parents=True)
            triangle(obj / f"{name}.glb")
            for filename in ("object.py", "object.md"):
                (obj / filename).write_text(name)
        triangle(self.assets / "Sofa0.glb", textured=True)
        ref = init / "object_refs/sample/Sofa1/reference_1024.png"
        ref.parent.mkdir(parents=True)
        Image.new("RGB", (2, 2)).save(ref)
        (self.assets / "_refs").mkdir()
        shutil.copyfile(ref, self.assets / "_refs/Sofa1.png")
        routing = init / "routing/routing_manifest.json"
        routing.parent.mkdir()
        rows = [dict(name=k, route="procedural") for k in lr_assets.PROCEDURAL]
        rows += [dict(name=k, route="trellis") for k in ("Sofa0", "Sofa1")]
        routing.write_text(json.dumps(dict(scans=dict(sample=rows))))
        self.evidence = dict(
            reference_1024_and_staged_sofa1=lr_assets.digest(ref),
            sofa0=lr_assets.digest(self.assets / "Sofa0.glb"),
        )
        self.before = lr_assets.inventory(self.root, self.evidence)

    def test_subscription_meter_ignores_incomplete_line_then_counts_the_response_once(self):
        path = self.root / "sessions/rollout-abc.jsonl"
        path.parent.mkdir()
        event = dict(type="token_usage_record", payload=dict(response_id="first", model="gpt-6.3-astra",
                     usage=dict(cached_input_tokens=200, input_tokens=300, output_tokens=20)))
        path.write_text(json.dumps(event))
        positions, costs = {}, {}
        self.assertEqual(lr_limit.update(self.root, positions, costs), 0)
        with path.open("a") as stream:
            stream.write("\n" + json.dumps(event) + "\n")
        self.assertAlmostEqual(lr_limit.update(self.root, positions, costs), .00168)
        event["payload"]["model"] = "unapproved"
        with path.open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        with self.assertRaisesRegex(ValueError, "subscription"):
            lr_limit.update(self.root, positions, costs)

    def test_adapted_readback_uses_first_frozen_preview_without_a_second_native_run(self):
        name = "lr-replica-room2"
        first, elapsed, _ = lr_sofa.original_usage(name)
        original = self.root / "formal" / name
        original.mkdir(parents=True)
        (original / "split.json").write_text("{}")
        primary = {name: first["failed"]}
        base = self.root / "recovery" / name / "scene"

        def build(src, target, asset, limit, deadline, record):
            account = target / "account"
            (account / "sessions").mkdir(parents=True)
            (account / "starts").write_text("exec\n")
            (target / "run.log").write_text("Logged in using ChatGPT\n")
            tokens = dict(input_tokens=100, cached_input_tokens=50, output_tokens=10)
            stream = [
                ("session_meta", dict(id="t", cwd="/work/runs/sample/realism_authoring")),
                ("event_msg", dict(type="task_started")),
                ("turn_context", dict(model="gpt-6.3-astra", effort="high")),
                ("token_usage_record", dict(model="gpt-6.3-astra", response_id="r1", usage=tokens)),
                ("event_msg", dict(type="token_count", info=dict(total_token_usage=tokens))),
            ]
            (account / "sessions/rollout-test.jsonl").write_text("".join(
                json.dumps(dict(type=t, payload=v)) + "\n" for t, v in stream))
            record["run"] = dict(exit=75)
            scene = target / lr_assets.SCENE
            preview = scene / "realism_authoring/room_preview/Room.glb"
            seed = scene / "scene_init/scene_stage/room_init/room_preview/Room.glb"
            for dx, model in enumerate((preview, seed)):
                model.parent.mkdir(parents=True)
                triangle(model, dx=dx)
            self.assertGreater(limit, 0)
            self.assertLess(limit, 80)
            return lr_scene.select(target, record, 400)

        def inspect(src, data, sha, room, role):
            self.assertEqual(role, "author")
            self.assertEqual(room, "replica-room2")
            frozen = recovery.read("frozen.json")
            self.assertEqual(sha, frozen["sha256"])
            self.assertEqual(sha, recovery.digest(Path("jobs/author/work/scene.glb")))
            self.assertEqual(frozen["candidate"], "preview")
            self.assertFalse(frozen["native_published"])
            self.assertFalse((src / "outcome.json").exists())
            return dict(measurement="measurement", checks={"motion": False},
                        missing={"group_tests": "undeclared"})

        with patch.object(lr_scene, "generate", side_effect=build) as launch, patch.object(
            lr_scene, "units_idle", return_value=True
        ), patch.object(lr_scene.time, "time", return_value=1400):
            with self.assertRaisesRegex(OSError, "readback"):
                lr_scene.recover(self.root, name, "ledger", None, None, primary,
                                 unittest.mock.Mock(side_effect=OSError("readback")))
            row = recovery.read(base / "recovery.json")
            self.assertEqual(row["phase"], "measure")
            self.assertFalse(row["scored"])
            self.assertFalse(row["usage"]["worker_meter_complete"])
            starts = base / ("supplement-" + name) / "account/starts"
            starts.write_text("exec\nexec\n")
            with self.assertRaisesRegex(ValueError, "cutoff"):
                lr_scene.recover(self.root, name, "ledger", recovery.digest(base / "recovery.json"),
                                 "unresolved usage", primary, inspect)
            starts.write_text("exec\n")
            lr_scene.recover(self.root, name, "ledger", recovery.digest(base / "recovery.json"),
                             "repair missing renderer", primary, inspect)
            last = base.with_name("scene.round-0002") / "recovery.json"
            final = recovery.read(last)
            self.assertTrue(final["scored"])
            self.assertTrue(final["cutoff_audits"][0]["readback_only"])
            self.assertFalse(final["usage"]["cumulative_meter_complete"])
            self.assertFalse(final["checks"]["motion"])
            self.assertGreater(final["usage"]["cumulative_seconds"], first["seconds"] + elapsed)
            with self.assertRaises(FileExistsError):
                lr_scene.recover(self.root, name, "ledger", recovery.digest(last), "extra run", primary, inspect)
            launch.assert_called_once()

    def test_author_readback_selects_real_mesh_endpoint_for_instance_scoring(self):
        from instance_boxes import endpoint

        with chdir(self.root):
            preview_score.bind_author(dict(endpoint="author", frames={"1": {"valid": 10}},
                                           sha256="external", evidence="verified"))
            self.assertEqual(endpoint(self.root), (self.root, "author", "external"))
            self.assertFalse(recovery.read("outcome.json")["published"])

    def test_lr_launcher_exception_waits_for_service_before_unlocking(self):
        for action in ("run", "freeze", "acceptance"):
            job = self.root / ("supplement-" + action)
            job.mkdir()
            record = {}
            with patch.object(lr_scene.subprocess, "run", side_effect=OSError("launcher failed")), patch.object(
                lr_scene, "units_idle", side_effect=[False, OSError(), True]
            ) as idle, patch.object(lr_scene.time, "sleep"):
                with self.assertRaisesRegex(OSError, "launcher failed"):
                    lr_scene.scoped(job, action, 60, record)
                self.assertEqual(idle.call_count, 3)
                self.assertTrue(record[action]["drained"])

    def test_never_select_a_rebuild_from_another_script(self):
        author = self.root / lr_assets.SCENE / "realism_authoring"
        for directory, source in (("room/Room.py", "original"), ("frozen_preview/build_room.py", "other")):
            path = author / directory
            path.parent.mkdir(parents=True)
            path.write_text(source)
        with patch.object(lr_scene, "scoped", return_value=0), self.assertRaisesRegex(ValueError, "different"):
            lr_scene.select(self.root, {}, 60)

    def test_asset_has_no_network_or_subscription_mount(self):
        scope, launch = lr_sofa.scripts(420)
        self.assertNotIn("auth.json", scope)
        self.assertIn("PrivateNetwork=yes", scope)
        self.assertIn("RuntimeMaxSec=420", scope)
        self.assertNotIn("codex login", launch)
        self.assertIn("-i /inputs/Sofa1.png", launch)
        self.assertIn("--parallel 1", launch)

    def asset_trial(self):
        root = self.root / "study"
        formal = root / "formal"
        job = formal / lr_sofa.JOB
        parent = job / lr_assets.SCENE / "scene_init/obj_stage"
        shutil.copytree(self.assets, parent / "reconstructed_objs")
        shutil.copytree(self.root / "object_init", parent / "object_init")
        backend = formal / "repo/src/litereality_agent/models/trellis"
        backend.mkdir(parents=True)
        for name in ("service", "inference"):
            path = backend / f"{name}.py"
            path.write_text("fixture")
            self.evidence[name] = recovery.digest(path)
        index = formal / "external-source.json"
        preview_score.atomic_json(index, dict(files=preview_score.file_index(formal / "repo", backend.iterdir())))
        inputs = job / "inputs/sample"
        (inputs / "roomplan").mkdir(parents=True)
        app = job / "application"
        app.mkdir()
        shutil.copyfile(lr_sofa.EXTERNAL / "native.sh", app / "native.sh")
        cache = parent / lr_resume.RGBD / "sample"
        for file in ("image/frame_0.jpg", "extrinsic/extrinsic_0.npy", "depth/frame_99.jpg"):
            (cache / file).parent.mkdir(parents=True, exist_ok=True)
            (cache / file).write_bytes(b"untrusted derived input")
        for name in ("room.usdz", "roomplan/room.usdz", "frame_00001.jpg", "frame_00002.jpg"):
            (inputs / name).write_text("proxy" if name.endswith(".usdz") else name)
        allow = preview_score.file_index(inputs, inputs.rglob("*"))
        allow.pop("frame_00002.jpg")
        preview_score.atomic_json(app / "allowed.json", allow)
        preview_score.atomic_json(job / "split.json", dict(model_frames=[1], review_frames=[2],
            frame_files={"1": {"frame_00001.jpg": allow["frame_00001.jpg"]}}))
        preview_score.atomic_json(job / "staged.json", dict(source=recovery.digest(index),
            split=recovery.digest(job / "split.json"), layout="inferred",
            files=preview_score.file_index(app, app.iterdir())))
        for name in ("failure.json", "dispatch.json"):
            (job / name).write_text("{}")
        return root, formal, job, parent, backend

    def test_recover_missing_then_truncated_asset_and_stage_without_held_input(self):
        root, formal, job, parent, backend = self.asset_trial()
        first, _, _ = lr_sofa.original_usage()
        primary = {lr_sofa.JOB: first["failed"]}
        dest = root / "recovery" / lr_sofa.JOB / "sofa"
        calls = []

        def mock_inference(cmd, cwd, **kwargs):
            calls.append(cwd)
            self.assertEqual([p.name for p in (cwd / lr_sofa.ARM / "inputs").iterdir()], ["Sofa1.png"])
            if len(calls) == 2:
                (cwd / lr_sofa.OUTPUT / "Sofa1.glb").write_bytes(b"glTF")
            if len(calls) == 3:
                triangle(cwd / lr_sofa.OUTPUT / "Sofa1.glb", dx=.3, textured=True)
            return SimpleNamespace(returncode=0)

        with patch.object(lr_sofa, "unit_idle", return_value=True), patch.object(
            lr_assets, "parent", return_value=self.evidence
        ), patch.object(batch, "check_budget", return_value="ledger"), patch.object(
            lr_sofa.subprocess, "run", side_effect=mock_inference
        ), patch.object(lr_sofa.time, "time", return_value=1234.0):
            with self.assertRaisesRegex(ValueError, "Expected only"):
                lr_sofa.recover(root, "ledger", None, None, primary)
            failed = dest / "recovery.json"
            self.assertEqual(recovery.read(failed)["phase"], "readback")
            with self.assertRaises((ValueError, struct.error)):
                lr_sofa.recover(root, "ledger", recovery.digest(failed), "correct write path", primary)
            corrupt = dest.with_name("sofa.round-0002") / "recovery.json"
            self.assertIn("raw_output_sha256", recovery.read(corrupt))
            self.assertNotIn("sha256", recovery.read(corrupt))
            lr_sofa.recover(root, "ledger", recovery.digest(corrupt), "fix truncated write", primary)
            success = dest.with_name("sofa.round-0003") / "recovery.json"
            result = recovery.read(success)
            self.assertEqual(result["phase"], "asset_ready")
            self.assertFalse(result["scored"])
            self.assertGreater(result["usage"]["cumulative_seconds"], first["seconds"])
            with self.assertRaises(FileExistsError):
                lr_sofa.recover(root, "ledger", recovery.digest(success), "repeat", primary)
            self.assertEqual(len(calls), 3)
            copy = root / "assembly"
            identities = {job / "dispatch.json": first["dispatch"], job / "failure.json": first["failed"]}
            with patch.object(lr_resume, "digest", side_effect=lambda path:
                              identities.get(path) or recovery.digest(path)):
                run = lr_resume.prepare(job, copy, sofa_receipt=success, model_limit=61)
                (success.parent / lr_sofa.ARM / "inputs/Sofa1.png").write_bytes(b"another image")
                with self.assertRaisesRegex(ValueError, "single-asset"):
                    lr_resume.add_sofa(job, parent, success)
                failed.write_text(failed.read_text() + " ")
                with self.assertRaisesRegex(ValueError, "history"):
                    lr_resume.add_sofa(job, parent, success)
            self.assertEqual(run["stage"], "seed")
            self.assertFalse((copy / lr_resume.OBJECTS / lr_resume.RGBD).exists())
            entry = (copy / "application/native.sh").read_text()
            self.assertLess(entry.index("extract_rgbd(str(scan)"), entry.index('exec "$py"'))
            self.assertTrue(entry.rstrip().endswith("--from seed"))
            self.assertFalse((copy / "inputs/sample/frame_00002.jpg").exists())
            self.assertFalse((copy / "account").exists())
            self.assertFalse((parent / "reconstructed_objs/Sofa1.glb").exists())
            restored = copy / lr_resume.OBJECTS / "reconstructed_objs/Sofa1.glb"
            self.assertEqual(recovery.digest(restored), result["sha256"])
            (backend / "service.py").write_text("modified")
            with self.assertRaisesRegex(ValueError, "source tree"):
                lr_sofa.stage(formal, root / "unsafe", 300, self.evidence)

    def test_checkpoint_links_cannot_redirect_writes_or_copy_an_extra_file(self):
        src = self.root / "source"
        dest = self.root / "dest"
        src.mkdir()
        dest.mkdir()
        (src / "frame").write_text("train")
        (src / "held").write_text("held")
        index = {"frame": recovery.digest(src / "frame")}
        (dest / "frame").symlink_to(src / "held")
        with self.assertRaisesRegex(ValueError, "Unsafe checkpoint"):
            lr_resume.copy_verified(src, dest, index)
        self.assertEqual((src / "held").read_text(), "held")

    def test_asset_launcher_interruption_waits_for_independent_unit(self):
        with patch.object(lr_sofa, "unit_idle", side_effect=[OSError(), False, True]), patch.object(
            lr_sofa.time, "sleep"
        ) as pause:
            self.assertTrue(lr_sofa.wait_for_exit(lr_sofa.time.monotonic() + 10))
            self.assertEqual(pause.call_count, 2)

    def test_only_new_valid_result_can_join_unchanged_checkpoint(self):
        check = lr_assets.check_result
        with self.assertRaisesRegex(ValueError, "Expected only"):
            check(self.before, self.before, self.output)
        path = self.output / "Sofa1.glb"
        shutil.copyfile(self.assets / "Sofa0.glb", path)
        self.assertIn("Sofa0", check(self.before, self.before, self.output)["same_bytes_as"])
        triangle(path, dx=0.3)
        self.assertFalse(check(self.before, self.before, self.output)["has_color_texture"])
        triangle(path, textured=True, dx=0.3)
        current = lr_assets.inventory(self.root, self.evidence)
        self.assertEqual(check(self.before, current, self.output)["triangles"], 1)
        (self.assets / "Radiator0/object.py").write_text("changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            check(self.before, lr_assets.inventory(self.root, self.evidence), self.output)

    def test_missing_source_or_changed_reference_blocks_generation(self):
        source = self.assets / "Fireplace0/object.md"
        source.unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            lr_assets.inventory(self.root, self.evidence)
        source.write_text("Fireplace0")
        (self.assets / "_refs/Sofa1.png").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "reference"):
            lr_assets.inventory(self.root, self.evidence)

    def test_corruption_inside_valid_glb_envelope(self):
        path = self.output / "Sofa1.glb"
        triangle(path, textured=True)
        path.write_bytes(path.read_bytes().replace(b"\x89PNG", b"abcd"))
        with self.assertRaises(OSError):
            lr_assets.inspect_glb(path)
        triangle(path, dx=float("nan"))
        with self.assertRaisesRegex(ValueError, "Invalid triangles"):
            lr_assets.inspect_glb(path)
        triangle(path, textured=True, uv=float("nan"))
        with self.assertRaisesRegex(ValueError, "Non-finite UV"):
            lr_assets.inspect_glb(path)

    def test_only_bound_and_reachable_mesh_textures_count(self):
        path = self.output / "Sofa1.glb"
        triangle(path, textured=True)
        scene = lr_assets.Scene(path)
        doc = scene.doc
        uv = doc["accessors"][1]
        for change in (dict(count=2), dict(byteOffset=4), dict(bufferView=-1)):
            with patch.dict(uv, change), self.assertRaisesRegex(ValueError, "UV"):
                lr_assets.inspect_textures(scene)
        doc["meshes"].append(deepcopy(doc["meshes"][0]))
        doc["nodes"].append(dict(name="triangle", mesh=1))
        del doc["meshes"][0]["primitives"][0]["material"]
        self.assertEqual(lr_assets.inspect_textures(scene)["color_textured_primitives"], 0)


class SupplementalFit(unittest.TestCase):
    def test_static_only_honka_record_is_rejected_even_if_the_nested_hash_matches(self):
        source = room1_fit.HERE
        prior = recovery.read(source / "observed-2146.json")["honka"]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            proof = recovery.read(source / "replay-honka-v2.json")
            del proof["functional"]
            report = root / "replay-honka-v2.json"
            report.write_text(json.dumps(proof))
            audit = recovery.read(source / "honka-continuation.json")
            audit["proof"] = recovery.digest(report)
            (root / "honka-continuation.json").write_text(json.dumps(audit))
            with self.assertRaisesRegex(ValueError, "Changed replay evidence"):
                room1_fit.honka_records(root, prior)

    def test_honka_uses_the_editor_export_and_charges_both_diagnostics_only_once(self):
        room = room1_fit.HONKA
        ledger = recovery.read(room1_fit.HERE / "observed-2146.json")
        prior = ledger["honka"]
        self.assertFalse(prior["replay"]["recovery_eligible"])
        first, proof, files, index = room1_fit.checkpoint(room)
        self.assertEqual(first["dispatch"], proof["dispatch"])
        self.assertEqual(proof["static"]["exports"][0]["sha256"], prior["replay"]["source"])
        self.assertNotEqual(files["jobs/room/receipt.json"], files["replay.json"])
        self.assertNotEqual(index, room1_fit.SOURCES)
        elapsed, host = room1_fit.prior_usage(room)
        self.assertGreater(elapsed, 260)
        self.assertLess(elapsed + room1_fit.TIMEOUT[room] + room1_fit.DRAIN, 7500)
        with TemporaryDirectory() as folder, patch.object(
            room1_fit, "verify_source"
        ) as verify, patch.object(room1_fit, "fit", return_value="fit_sha") as fit, patch.object(
            room1_fit, "measure", return_value={"measurement": "low", "checks": {"depth": False}}
        ) as measure:
            root = Path(folder)
            job = root / "formal/mushroom-honka-release"
            job.mkdir(parents=True)
            (job / "dispatch.json").write_text("{}")
            verify.return_value = {"dispatch.json": recovery.digest(job / "dispatch.json")}
            room1_fit.recover(root, "ledger", room)
            fit.assert_called_once_with(job, proof)
            measure.assert_called_once_with(job, root / "inputs", "fit_sha", room)
            saved = recovery.read(root / "recovery" / job.name / "recovery.json")
            self.assertTrue(saved["scored"])
            self.assertFalse(saved["native_published"])
            usage = saved["usage"]
            seconds = usage["fit_and_evaluation_seconds"]
            self.assertAlmostEqual(usage["cumulative_seconds"], first["seconds"] + elapsed + seconds)
            self.assertAlmostEqual(usage["cumulative_observed_usd"],
                                   prior["charged"]["cost"] + (host + seconds) * room1_fit.HOURLY / 3600)
            self.assertFalse(usage["cumulative_meter_complete"])
            with self.assertRaises(FileExistsError):
                room1_fit.recover(root, "ledger", room)

    def test_gap_allows_undispatched_tasks_but_requires_actual_closure(self):
        with TemporaryDirectory() as folder, chdir(folder):
            tasks = [dict(key="build"), dict(key="next"), dict(key="repair", source="build")]
            job = Path("build")
            job.mkdir()
            state = dict(task=tasks[0], registration="sealed")
            path = job / "dispatch.json"
            path.write_text(json.dumps(state))
            with self.assertRaisesRegex(RuntimeError, "Unclosed"):
                recovery_window.handoff(tasks, "sealed")
            path.write_text(json.dumps(dict(state, exit=1, end=2)))
            with self.assertRaisesRegex(RuntimeError, "terminal"):
                recovery_window.handoff(tasks, "sealed")
            meter = job / "failed-usage.json"
            meter.write_text("{}")
            failed = dict(dispatch=recovery.digest(path), usage=recovery.digest(meter),
                          reason="failed layout", terminal_method_failure=True)
            (job / "failure.json").write_text(json.dumps(failed))
            self.assertEqual(list(recovery_window.handoff(tasks, "sealed")), ["build"])
            self.assertFalse(Path("next").exists())
            meter.write_text("changed")
            with self.assertRaisesRegex(ValueError, "Unreviewed"):
                recovery_window.handoff(tasks, "sealed")

    def test_primary_skips_closed_dispatch_after_supplement_and_continues_pending(self):
        tasks = [dict(key="first"), dict(key="second")]
        with TemporaryDirectory() as folder, chdir(folder):
            Path("registration.json").write_text('{"software":{}}')
            Path("budget").write_text("{}")
            registration = recovery.digest("registration.json")
            with patch.object(batch, "versions", return_value={}), patch.object(
                batch, "resources"
            ), patch.object(batch, "check_budget", return_value=recovery.digest("budget")), patch.object(
                batch, "command", return_value=["no-model.py"]
            ) as command, patch.object(batch.subprocess, "Popen"), patch.object(
                batch.subprocess, "run", return_value=SimpleNamespace(returncode=0)
            ), patch.object(batch, "verified_endpoint", return_value={"sha256": "fixed", "role": "aligned"}):
                batch.run_one(tasks[0], ".", registration, "budget", 0)
                original = recovery_window.handoff(tasks, registration)
                self.assertEqual(set(original), {"first"})
                for task in tasks:
                    batch.run_one(task, ".", registration, "budget", 0)
                closed = recovery_window.handoff(tasks, registration)
                self.assertEqual(command.call_count, 2)
                self.assertEqual(closed["first"], original["first"])
                self.assertEqual(set(closed), {"first", "second"})

    def test_partial_views_preserve_measured_depth_and_distinguish_missing_groups(self):
        with TemporaryDirectory() as folder, chdir(folder):
            Path("raw").mkdir()
            shape = (2, 3)
            for i in (1, 2):
                Image.fromarray(np.full(shape, 500, np.uint16)).save(f"raw/depth_{i:05}.png")
                Image.fromarray(np.full(shape, 2, np.uint8)).save(f"raw/conf_{i:05}.png")
            np.savez("rays.npz", frames=[1, 2], sha256="fixed",
                     depth=[np.full(shape[::-1], 500), np.zeros(shape[::-1])])
            missing = {}
            with patch.object(preview_score, "compare", side_effect=[dict(ssim_y=0.1), OSError("lost")]):
                preview_score.partial_views(Path("."), {"review_frames": [1, 2]}, "fixed", missing)
            held = recovery.read(Path("metrics.json"))["held"]
            self.assertEqual(held["within_50mm"], dict(mean=0.5, scored=2, total=2))
            self.assertEqual(held["ssim_y"], dict(mean=0.1, scored=1, total=2))
            self.assertEqual(missing, {"rgb-2": "lost"})
        stats = preview_score.motion([dict(moved=True, reset=True),
                                      dict(moved=False, missing=["part"], reset=None)])
        self.assertEqual(stats, dict(total=2, tested=1, moved=1, resets=1, restored=1))

    def test_patch_only_missing_measurements_from_a_verified_sibling(self):
        with TemporaryDirectory() as folder, chdir(folder):
            results = Path("run/results/aligned")
            source = Path("first") / results
            source.mkdir(parents=True)
            parent = Path("first")
            inputs = dict(model="mesh", split="frames", groups="roots", scoring={"score": "v1"})
            image = source / "frame-1.png"
            image.write_bytes(b"valid")
            index = dict(inputs=inputs, files={image.name: recovery.digest(image)})
            preview_score.atomic_json(source / "evidence.json", index)
            prior = dict(sha256="mesh", evidence=recovery.digest(source / "evidence.json"),
                         frames={"1": dict(ssim_y=.3), "2": dict(within_50mm=.1)},
                         missing={"rgb-2": "lost"}, contacts={"overlap": True})
            preview_score.atomic_json(parent / "measurement.json", prior)
            preview_score.atomic_json(parent / "recovery.json", dict(
                dispatch="job", scored=True, measurement=recovery.digest(parent / "measurement.json")))
            frozen = dict(dispatch="job", resume_scores=dict(
                directory="first", receipt=recovery.digest(parent / "recovery.json")))
            Path("second").mkdir()
            with chdir("second"):
                restored = preview_score.reuse(frozen, inputs, results)
                with patch.object(preview_score, "compare", return_value=dict(ssim_y=.5)) as compare:
                    self.assertEqual(preview_score.extend_views(results, restored), {})
                    compare.assert_called_once_with(results, 2)
                self.assertEqual(restored["frames"]["1"], prior["frames"]["1"])
                self.assertEqual(restored["frames"]["2"]["within_50mm"], .1)
                preview_score.optional(restored, "contacts", lambda: self.fail("Repeated measurement"))
                (Path("..") / image).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Changed readback"):
                    preview_score.reuse(frozen, inputs, results)

    def test_layout_can_keep_native_defects_but_not_a_changed_checkpoint(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            measured = dict(passed=False, violations=["clash"])
            for name, obj in (("layout_shell.json", {}), ("layout_report.json", {"after": 1}),
                              ("layout_validation.json", dict(measured, stage_error="clash"))):
                (root / name).write_text(json.dumps(obj))
            (root / "objects.pkl").write_bytes(b"evidence geometry")
            files = {p.name: recovery.digest(p) for p in root.iterdir()}
            manifest = root / "layout.json"
            job, app = root / "lr-room", root / "application"
            job.mkdir()
            app.mkdir()
            for name in ("dispatch.json", "failure.json", "split.json"):
                (job / name).write_text(name)
            allowed = app / "allowed.json"
            allowed.write_text("{}")
            staged = dict(split=recovery.digest(job / "split.json"), layout="inferred",
                          files={"allowed.json": recovery.digest(allowed)})
            (job / "staged.json").write_text(json.dumps(staged))
            original = {p.name: recovery.digest(p) for p in job.iterdir()}
            manifest.write_text(json.dumps(dict(job=job.name, files=files, original_job=original,
                                                dispatch=original.pop("dispatch.json"))))
            with patch.object(lr_layout_preview, "__file__", str(root / "preview.py")), patch.object(
                lr_layout_preview, "CHECKPOINTS", {manifest.name: recovery.digest(manifest)}
            ):
                lr_layout_preview.bind_job(job, app)
                report = lr_layout_preview.resume_layout(root, lambda scene: measured, app)
                self.assertFalse(report["native_passed"])
                self.assertEqual(report["validation"], measured)
                self.assertTrue(report["diagnostic_matches"])
                rerun = lr_layout_preview.resume_layout(root, lambda scene: dict(passed=True), app)
                self.assertFalse(rerun["diagnostic_matches"])
                self.assertFalse(rerun["native_passed"])
                self.assertEqual(rerun["original_validation"], measured)
                allowed.write_text("another scene")
                with self.assertRaisesRegex(ValueError, "modeling packet"):
                    lr_layout_preview.resume_layout(root, lambda scene: measured, app)
                allowed.write_text("{}")
                (root / "objects.pkl").write_bytes(b"unrelated crop")
                with self.assertRaisesRegex(ValueError, "Changed"):
                    lr_layout_preview.resume_layout(root, lambda scene: measured, app)

    def test_retry_consumes_previous_time_and_never_fits_a_frozen_candidate_again(self):
        room = room1_fit.HONKA
        first, proof, _, _ = room1_fit.checkpoint(room)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            job = root / "formal/mushroom-honka-release"
            work = job / "jobs/room/work"
            work.mkdir(parents=True)
            (job / "dispatch.json").write_text("{}")
            (work / "groups.json").write_text("[]")
            proof["groups_sha256"] = recovery.digest(work / "groups.json")
            def freeze(source, inputs):
                glb = Path("jobs/aligned/work/scene.glb")
                glb.parent.mkdir(parents=True)
                triangle(glb)
                return recovery.digest(glb)
            evidence = {"dispatch.json": recovery.digest(job / "dispatch.json")}
            with patch.object(room1_fit, "checkpoint", return_value=(first, proof, {}, "")), patch.object(
                room1_fit, "verify_source", return_value=evidence
            ), patch.object(room1_fit, "fit", side_effect=freeze) as fit, patch.object(
                room1_fit, "measure", side_effect=[ValueError("dependency"), dict(measurement="ok")]
            ):
                with self.assertRaisesRegex(ValueError, "dependency"):
                    room1_fit.recover(root, "ledger", room)
                base = root / "recovery" / job.name
                previous = base / "recovery.json"
                parent = recovery.digest(previous)
                with self.assertRaisesRegex(ValueError, "distinct correction"):
                    room1_fit.recover(root, "ledger", room, after="wrong", reason="reinstalled scorer")
                room1_fit.recover(root, "ledger", room, after=parent, reason="reinstalled scorer")
                fit.assert_called_once()
                latest = base.with_name(job.name + ".round-0002") / "recovery.json"
                row = recovery.read(latest)
                self.assertEqual(row["sha256"], recovery.read(previous)["sha256"])
                self.assertEqual(row["previous"], parent)
                self.assertGreater(row["usage"]["previous_worker_s"], 0)
                with self.assertRaises(FileExistsError):
                    room1_fit.recover(root, "ledger", room, after=recovery.digest(latest), reason="repeat")
                with self.assertRaisesRegex(RuntimeError, "budget"):
                    room1_fit.allowance(room, 7440, True)

    def test_changed_frame_or_held_camera_blocks_fit(self):
        files = {"frame_00002.jpg": "rgb", "conf_00002.png": "c", "depth_00002.png": "d"}
        split = dict(model_frames=[2], review_frames=[3], layout=False, frame_files={"2": files})
        inputs = dict(files, **{"cameras.json": "cameras"})
        for extra in ({"depth_00003.png": "held"}, {"frame_00002.jpg": "changed"}):
            with self.assertRaisesRegex(ValueError, "frame"):
                room1_fit.training_index(split, {**inputs, **extra}, {"2": {}})
        with self.assertRaisesRegex(ValueError, "cameras"):
            room1_fit.training_index(split, inputs, {"2": {}, "3": {}})

    def test_aligner_sees_only_the_training_packet_and_editor_export(self):
        with TemporaryDirectory() as folder, chdir(folder):
            job = Path("first")
            work = job / "jobs/room/work"
            work.mkdir(parents=True)
            triangle(work / "scene.glb")
            (work / "groups.json").write_text("[]")
            (work / "cameras.json").write_text('{"2": {}}')
            (work / "extra.py").write_text("# must stay behind")
            files = {}
            for name in ("frame_00002.jpg", "conf_00002.png", "depth_00002.png"):
                (work / name).write_bytes(name.encode())
                files[name] = recovery.digest(work / name)
            split = dict(
                model_frames=[2], review_frames=[3], layout=False, frame_files={"2": files}
            )
            (job / "split.json").write_text(json.dumps(split))
            inputs = dict(files, **{"cameras.json": recovery.digest(work / "cameras.json")})
            (work.parent / "input.json").write_text(json.dumps(inputs))
            original = recovery.digest(work / "scene.glb")
            proof = dict(
                groups_sha256=recovery.digest(work / "groups.json"),
                static=dict(exports=[{"sha256": original}]),
            )

            def offline(role, script, src, dst):
                staged = Path("jobs") / role / "work"
                self.assertFalse(Path("raw").exists())
                self.assertFalse((staged / "extra.py").exists())
                self.assertEqual(recovery.digest(staged / src), original)
                shutil.copyfile(staged / src, staged / dst)
                checks = dict(input_sha256=original, output_sha256=original)
                (staged / "refine.json").write_text(json.dumps(dict(checks=checks)))

            with patch.object(room1_fit.finish, "offline", side_effect=offline):
                self.assertEqual(room1_fit.fit(job, proof), original)
            self.assertEqual(recovery.digest(work / "scene.glb"), original)

    def test_failed_score_keeps_the_candidate_and_cannot_start_a_second_fit(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(room1_fit, "verify_source", return_value={}), patch.object(
                room1_fit, "fit", return_value="candidate"
            ) as align, patch.object(room1_fit, "measure", side_effect=ValueError("lost score")):
                with self.assertRaisesRegex(ValueError, "lost score"):
                    room1_fit.recover(root, "ledger")
                out = root / "recovery" / room1_fit.JOB / "recovery.json"
                row = json.loads(out.read_text())
                self.assertFalse(row["scored"])
                self.assertFalse(row["native_published"])
                self.assertEqual(row["sha256"], "candidate")
                self.assertFalse(row["usage"]["cumulative_meter_complete"])
                self.assertGreater(row["usage"]["recovery_seconds"], 137)
                self.assertGreater(row["usage"]["cumulative_observed_usd"], 4.61)
                with self.assertRaises(FileExistsError):
                    room1_fit.recover(root, "ledger")
                align.assert_called_once()

    def test_successful_close_preserves_the_frozen_endpoint_selection(self):
        from instance_boxes import endpoint

        def measured(job, data, sha, room):
            Path("delivery.json").write_text(json.dumps(dict(sha256=sha, supplemental=True)))
            return dict(measurement="measurement")

        with TemporaryDirectory() as folder, patch.object(
            room1_fit, "verify_source"
        ) as verify, patch.object(room1_fit, "fit", return_value="candidate"), patch.object(
            room1_fit, "measure", side_effect=measured
        ):
            root = Path(folder)
            original = root / "formal" / room1_fit.JOB / "dispatch.json"
            original.parent.mkdir(parents=True)
            original.write_text("{}")
            verify.return_value = {original.name: recovery.digest(original)}
            room1_fit.recover(root, "ledger")
            output = root / "recovery" / room1_fit.JOB
            self.assertEqual(endpoint(output), (output, "aligned", "candidate"))
            self.assertTrue(json.loads((output / "recovery.json").read_text())["scored"])

    def test_paused_recoveries_cannot_reach_resource_checks_or_generation(self):
        with patch.object(batch, "resources") as resources, patch.object(lr_sofa, "recover") as asset:
            for name in (lr_sofa.JOB, "lr-replica-room2", "lr-mushroom-kokko"):
                with self.assertRaisesRegex(ValueError, "offline 3DHome"):
                    room1_fit.run_once(name, None, None)
            resources.assert_not_called()
            asset.assert_not_called()

    def test_fitter_drain_rechecks_unknown_state_until_exit(self):
        with patch.object(
            room1_fit, "fitter_active", side_effect=[OSError(), True, False]
        ), patch.object(room1_fit.time, "sleep") as pause:
            self.assertTrue(room1_fit.wait_for_fitter())
            self.assertEqual(pause.call_count, 2)

    def test_unconfirmed_stop_marks_worker_usage_partial(self):
        with TemporaryDirectory() as folder, patch.object(
            room1_fit, "verify_source", return_value={}
        ), patch.object(room1_fit, "fit", side_effect=TimeoutError()), patch.object(
            room1_fit, "wait_for_fitter", return_value=False
        ):
            root = Path(folder)
            with self.assertRaises(TimeoutError):
                room1_fit.recover(root, "ledger")
            path = root / "recovery" / room1_fit.JOB / "recovery.json"
            self.assertFalse(json.loads(path.read_text())["usage"]["worker_meter_complete"])


class RecoveryTests(unittest.TestCase):
    def test_same_motion_failure_can_reproduce_without_passing_editability(self):
        frames = list(range(5))
        with TemporaryDirectory() as folder:
            first, second = Path(folder, "room"), Path(folder, "rebuild")
            for scratch in (first, second):
                job = scratch / "jobs/room/work"
                job.mkdir(parents=True)
                triangle(job / "scene.glb")
                sha = equivalence.digest(job / "scene.glb")
                (job / "groups.json").write_text('[{"root":"missing","members":[]}]')
                (scratch / "split.json").write_text(
                    json.dumps(dict(model_frames=frames, review_frames=[]))
                )
                (scratch / "raw").mkdir()
                for frame in frames:
                    (scratch / f"raw/frame_{frame:05}.json").write_text("{}")
                result = scratch / "run/results/room"
                result.mkdir(parents=True)
                np.savez(result / "rays.npz", sha256=sha)
                report = dict(
                    sha=sha,
                    objects={"1": dict(name="triangle", carried=["other"], center=[], bounds=[])},
                    families=[dict(root="missing", missing=["missing"], moved=False)],
                )
                (result / "verified.json").write_text(json.dumps(report))
            with patch.object(equivalence, "compare_views", return_value=[]):
                measured = equivalence.functional(first, second, frames)
                self.assertEqual((measured["independent"], measured["moved"]), (0, 0))
            report["objects"]["1"]["carried"] = []
            (result / "verified.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "independent movement"):
                equivalence.functional(first, second, frames)
            np.savez(result / "rays.npz", sha256="unrelated")
            with self.assertRaisesRegex(ValueError, "different scene"):
                equivalence.functional(first, second, frames)

    def test_untextured_uv_and_small_world_delta_are_tolerated(self):
        with TemporaryDirectory() as folder:
            a, b = Path(folder, "first"), Path(folder, "second")
            triangle(a)
            triangle(b, dx=5e-7, uv=1e-8, scale=1.0000002)
            result = equivalence.compare_exports(a, b)
            self.assertEqual(len(result["changes"]), 2)
            self.assertAlmostEqual(result["max_world_m"], 5e-7)

    def test_local_tolerance_cannot_hide_world_motion_or_appearance_changes(self):
        examples = [
            (dict(scale=50), dict(dx=5e-7), "World vertex"),
            ({}, dict(dx=2e-6), "POSITION"),
            ({}, dict(scale=1.000002), "scale"),
            (dict(alias=True), dict(uv=1e-9), "Overlapping"),
            ({}, dict(base=0.401), "material"),
            ({}, dict(uv=float("nan")), "Non-finite"),
        ]
        with TemporaryDirectory() as folder:
            a, b = Path(folder, "first"), Path(folder, "second")
            for common, change, error in examples:
                with self.subTest(change=change, error=error):
                    triangle(a, **common)
                    triangle(b, **common, **change)
                    with self.assertRaisesRegex(ValueError, error):
                        equivalence.compare_exports(a, b)

    def test_v2_records_finite_uv_drift_but_keeps_texture_bytes_and_v1_failure(self):
        with TemporaryDirectory() as folder:
            a, b = Path(folder, "first"), Path(folder, "second")
            for textured in (True, False):
                triangle(a, textured=textured)
                triangle(b, textured=textured, uv=2.384185791015625e-7)
                with self.assertRaisesRegex(ValueError, "textured material|TEXCOORD"):
                    equivalence.compare_exports(a, b, protocol="v1")
                record = equivalence.compare_exports(a, b)
                self.assertIs(record["changes"][0]["textured"], textured)
                self.assertGreater(record["changes"][0]["max_abs"], 1e-7)
            triangle(a, textured=True)
            triangle(b, textured=True, uv=1e-8)
            b.write_bytes(b.read_bytes().replace(b"IDAT", b"JDAT"))
            with self.assertRaisesRegex(ValueError, "Changed image"):
                equivalence.compare_exports(a, b)
            for path in (a, b):
                triangle(path, uv=float("nan"))
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                equivalence.compare_exports(a, b)

    def test_equal_pixels_cannot_mask_different_instance_ids(self):
        with TemporaryDirectory() as folder:
            a, b = Path(folder, "room"), Path(folder, "rebuild")
            depth = np.full((1, 256, 192), 734, dtype="u2")
            for key, path in enumerate((a, b), start=1):
                path.mkdir()
                np.savez(path / "rays.npz", frames=[88], depth=depth, ids=np.full_like(depth, key))
            with self.assertRaisesRegex(ValueError, "projected ids"):
                recovery.compare_views(a, b, [88])

    def test_tolerance_is_per_channel_not_pooled(self):
        with TemporaryDirectory() as folder:
            a, b = Path(folder, "room"), Path(folder, "rebuild")
            depth = np.full((1, 256, 192), 734, dtype="u2")
            rgb = np.full((864, 1152, 3), [25, 100, 190], dtype="u1")
            for path in (a, b):
                path.mkdir()
                np.savez(path / "rays.npz", frames=[88], depth=depth, ids=np.ones_like(depth))
                Image.fromarray(rgb).save(path / "frame-88.png")
            recovery.compare_views(a, b, [88])
            rgb[:10, :, 0] += 1
            Image.fromarray(rgb).save(b / "frame-88.png")
            with self.assertRaisesRegex(ValueError, "Visible differences"):
                recovery.compare_views(a, b, [88])

    def test_leveling_keeps_corner_height_differences(self):
        table = dict(center=[0, 0, 0.4], size=[2, 1, 0.8])
        native = SimpleNamespace(
            FLOAT_TOL=0.08,
            SUNK_TOL=0.05,
            object_footprint=lambda _: [[-1, -0.5], [1, -0.5], [1, 0.5], [-1, 0.5]],
        )
        tilt = Rotation.from_euler("y", 9, degrees=True).as_matrix()
        row = layout_recovery.probe_support(table, tilt, np.zeros(3), 0, native)
        self.assertEqual(row["center_m"], 0)
        self.assertEqual(row["beyond_tolerance"], 4)
        self.assertLess(min(row["corners_m"]), -0.15)
        self.assertGreater(max(row["corners_m"]), 0.15)

    def test_common_rigid_transform_preserves_training_pixels(self):
        xyz = np.array([[0.5, 0.25, -2], [-0.5, -0.25, -2]])
        k = np.array([[700, 0, 960], [0, 720, 720], [0, 0, 1]])
        pixels = np.array([[1135, 630], [785, 810]])
        axes = Rotation.from_euler("x", 22, degrees=True).as_matrix()
        eye = np.array([1.0, -2.0, 3.0])
        view = (xyz @ axes.T + eye, axes, eye, k, pixels)
        tilt = Rotation.from_euler("y", 8.7, degrees=True).as_matrix()
        error = layout_recovery.project_error(view, tilt, np.array([0.0, 0.0, 2.0]))
        self.assertLess(error, 1e-8)
