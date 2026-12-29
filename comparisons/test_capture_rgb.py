"""Calibrated image tests for the supplemental controls, independent of any model."""

from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import aha_inputs
import fire3d_inputs
import batch
import capture_rgb
import games_views
import genrecon_inputs
import pi3x_run
import pi3x_scene
import pi3x_score
from checkpoint import atomic_json, digest
from pi3x_scene import alignment
from prepare_arkit import save_frame


class ExternalProducts(unittest.TestCase):
    def test_resume_aha_only_from_verified_authoring_without_the_account(self):
        import aha_run
        from checkpoint import file_index

        study = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        room = "arkit-42444953"
        first = study / "comparisons/trio-aha" / room
        second = study / "comparisons/trio-aha-review" / room
        for job in (first, second):
            (job / "work").mkdir(parents=True)
            atomic_json(job / "dispatch.json", dict(start=50, room=room, inputs=aha_run.RECEIPTS[room]))
            for name in ("run.json", "runtime.json"):
                atomic_json(job / "work" / name, {})
        atomic_json(first / "elapsed.json", dict(seconds=2795.4))
        atomic_json(first / "usage.json", dict(responses=229))
        records = {}
        for part in ("geometry", "appearance"):
            folder = first / "work/run" / part
            folder.mkdir(parents=True)
            blend = folder / "scene.blend"
            blend.write_bytes(b"first")
            records[f"run/{part}/scene.blend"] = digest(blend)
            name = "geometry_result.json" if part == "geometry" else "author.json"
            atomic_json(folder / name, dict(scene=f"/work/run/{part}/scene.blend",
                                            review_complete=True, status="completed_G"))
        atomic_json(first / "exit.json", dict(exit=1, dispatch=digest(first / "dispatch.json"), records=records))
        index = file_index(first, first.rglob("*"))
        pin = hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()
        (first / "account").mkdir()
        (first / "account/marker").touch()
        with patch.object(aha_run, "STUDY", study), patch.object(aha_run.time, "time", return_value=53):
            self.assertEqual(aha_run.restore_review(second, room, pin), 4701)
            self.assertFalse((second / "account").exists())
            blend.write_bytes(b"other")
            self.assertEqual((second / "work/run/appearance/scene.blend").read_bytes(), b"first")
            with self.assertRaisesRegex(ValueError, "snapshot changed"):
                aha_run.restore_review(second, room, pin)

    def test_aha_pins_selected_scene_even_if_size_is_unchanged(self):
        from external_room import aha_checkpoint

        work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        scene = work / "run/geometry/final/room.blend"
        scene.parent.mkdir(parents=True)
        scene.write_bytes(b"original")
        record = work / "run/geometry/geometry_result.json"
        atomic_json(record, dict(scene="/work/run/geometry/final/room.blend", scene_file=dict(size=8),
                                 handoff=dict(integrity="valid"), status="completed_G"))
        records = {str(p.relative_to(work)): digest(p) for p in (scene, record)}
        self.assertEqual(aha_checkpoint(work, records), ("geometry", scene, "geometry"))
        scene.write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError, "Changed"):
            aha_checkpoint(work, records)
        partial = record.with_name("geometry_partial.json")
        record.rename(partial)
        atomic_json(partial, dict(status="partial_G", handoff=dict(integrity="valid")))
        appearance = work / "run/appearance/materials_result.json"
        appearance.parent.mkdir()
        atomic_json(appearance, dict(scene="/work/run/geometry/final/room.blend", scene_file=dict(size=8)))
        records = {str(p.relative_to(work)): digest(p) for p in (partial, scene, appearance)}
        self.assertEqual(aha_checkpoint(work, records), ("appearance", scene, "partial"))
        atomic_json(partial, dict(status="partial_G", handoff=dict(integrity="invalid")))
        records["run/geometry/geometry_partial.json"] = digest(partial)
        with self.assertRaisesRegex(ValueError, "handoff"):
            aha_checkpoint(work, records)

    @unittest.skipUnless(find_spec("test_recovery"), "Include amendments for the textured GLB fixture")
    def test_fire_preserves_world_coordinates_and_binary_texture(self):
        from external_room import orient_fire
        from fit.scene_io import Scene
        from test_recovery import triangle

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source, target = folder / "raw.glb", folder / "upright.glb"
        triangle(source, textured=True, scale=2)
        orient_fire(source, target)
        scene = Scene(target)
        self.assertEqual(Scene(source).tail, scene.tail)
        np.testing.assert_allclose(scene.meshes["triangle"].v, [[0, 0, 0], [2, 0, 0], [0, 2, 0]])


class PhotoCalibration(unittest.TestCase):
    def setUp(self):
        self.raw = dict(
            valid_rect_depth=[0, 0, 256, 192],
            cameraPoseARFrame=np.eye(4).ravel().tolist(),
            intrinsics=[1200, 0, 956.25, 0, 1100, 716.25, 0, 0, 1],
        )

    def test_center_conventions(self):
        # The optical axis is the center of the full image. The two APIs index it differently.
        self.assertEqual(capture_rgb.upright_intrinsics(self.raw), (1100, 1200, 720, 960))
        camera, pose = games_views.camera(self.raw, "view.png")
        self.assertEqual((camera["cx"], camera["cy"]), (719.5, 959.5))
        self.assertLess(games_views.check_projection(self.raw, camera, pose), 1e-8)
        self.assertEqual(capture_rgb.photo_samples(self.raw, 0, 0), (1436.25, 3.75))

    def test_odd_crop_matches_pasted_extent(self):
        # The 249 x 181 depth rectangle starts at (3, 5). Its RGB copy occupies
        # [22, 1890) x [38, 1396) before clockwise rotation.
        self.raw["valid_rect_depth"] = [3, 5, 249, 181]
        self.assertEqual(capture_rgb.photo_samples(self.raw, 2.5, 4.5), (1402, 22))
        self.assertEqual(capture_rgb.photo_samples(self.raw, 251.5, 185.5), (44, 1890))
        record, pose = games_views.camera(self.raw, "view.png")
        self.assertLess(games_views.check_projection(self.raw, record, pose), 1e-8)
        record["cx"] = 1439 - self.raw["intrinsics"][5]
        with self.assertRaises(ValueError):
            games_views.check_projection(self.raw, record, pose)

    def test_pose_and_principal_point_cannot_cancel(self):
        _, pose = games_views.camera(self.raw, "view.png")
        k = np.array([[1100, 0, 720], [0, 1200, 960], [0, 0, 1]], float)
        self.assertLess(genrecon_inputs.projection_error(self.raw, k, pose), 1e-8)
        # A 1 cm displacement and 11 px shift are indistinguishable at exactly one metre.
        pose[:3, 3] += 0.01 * pose[:3, 0]
        k[0, 2] += 11
        with self.assertRaises(ValueError):
            genrecon_inputs.projection_error(self.raw, k, pose)

    def test_fire3d_integer_center_and_temporal_sampling(self):
        k, pose = fire3d_inputs.camera(self.raw)
        np.testing.assert_allclose(k[:2, 2], [191.5, 255.5])
        np.testing.assert_allclose(pose, games_views.camera(self.raw, "frame.png")[1][:3])
        meta = dict(model_frames=list(range(180)), review_frames=list(range(180, 200)))
        frames = fire3d_inputs.select(meta)
        self.assertEqual((frames[0], frames[-1], len(set(frames))), (0, 179, 60))
        meta["model_frames"].append(180)
        with self.assertRaises(ValueError):
            fire3d_inputs.select(meta)

    def test_cloud_z_buffer_preserves_holes_and_frontmost_depth_across_batches(self):
        z = np.full((192, 256), np.inf, np.float32)
        p = np.eye(3, 4)
        pi3x_score.splat(np.array([[4, 6, 2], [5, 4, -1], [-1, 0, 1]]), p, z)
        self.assertEqual(z[3, 2], 2)
        pi3x_score.splat(np.array([[2.2, 3.4, 1], [257, 5, 1], [5, 4, 0]]), p, z)
        self.assertEqual(z[3, 2], 1)
        self.assertEqual(np.isfinite(z).sum(), 1)

    def test_aha_depth_ray_meets_rotated_rgb_pixel(self):
        raw = np.array([[160, 0, 111], [0, 140, 85], [0, 0, 1]])
        k = aha_inputs.depth_camera(raw)
        ray = np.linalg.solve(k, [191 - 57 + 0.5, 74 + 0.5, 1])
        np.testing.assert_allclose(ray, [(85 - 57) / 140, (74 - 111) / 160, 1])

    def test_aha_interior_respects_missing_depth_and_metric_steps(self):
        z = np.array([[0, 2, 2, 2.05, 2.101, 2.101]], dtype=np.float32)
        expected = np.array([[False, False, True, False, False, True]])
        np.testing.assert_array_equal(aha_inputs.interior(z), expected)
        np.testing.assert_array_equal(aha_inputs.interior(z.T), expected.T)


@unittest.skipUnless(find_spec("aha3d"), "Requires the pinned AHa-3D readers on PYTHONPATH")
class ReferenceReadback(unittest.TestCase):
    def test_wrong_photo_and_corrupt_local_depth(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            meta = dict(model_frames=[0, 3], review_frames=list(range(10, 30)), frame_files={})
            k = np.array([[150., 0, 118], [0, 155., 95], [0, 0, 1.]])
            depth = np.zeros((192, 256), np.uint16)
            depth[10:172, 12:226] = 1333
            for i in meta["model_frames"]:
                photo = Image.new("RGB", (1920, 1440), (i * 50, 80, 60))
                meta["frame_files"][str(i)] = save_frame(
                    root, i, i, photo, depth, k, np.eye(4), [3, 5, 249, 181]
                )
            aha_inputs.write_bundle(root, meta, bundle)
            self.assertEqual(aha_inputs.verify(root, meta, bundle)["frames"], 2)

            first = bundle / "photos/00000.png"
            original = first.read_bytes()
            first.write_bytes((bundle / "photos/00001.png").read_bytes())
            with self.assertRaisesRegex(ValueError, "Wrong photograph"):
                aha_inputs.verify(root, meta, bundle)
            first.write_bytes(original)

            path = bundle / "predictions.npz"
            with np.load(path, allow_pickle=False) as saved:
                arrays = dict(saved)
            arrays["local_points"][..., 2] *= 2
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, "Wrong local points"):
                aha_inputs.verify(root, meta, bundle)


@unittest.skipUnless(find_spec("games_boxer") and find_spec("plyfile"), "Needs GAMES and plyfile")
class GamesDelivery(unittest.TestCase):
    """Use upstream checkpoint writes and synthetic products. No reconstruction calls."""

    def setUp(self):
        import games_delivery
        from scene_refinement.room import save_refinement_checkpoint as native

        self.delivery = games_delivery
        self.native = native
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "capture-00"
        self.checks = native.RefinementCheckpoints(self.root)
        parse = self.root / "scene_parsing"
        sources = {}
        for name in ("observations/manifest.json", "evidence/instances/manifest.json", "graph.json"):
            (parse / name).parent.mkdir(parents=True, exist_ok=True)
            atomic_json(parse / name, {})
            sources[name] = digest(parse / name)
        settings = dict(model="gpt-6.3-astra", reasoning_effort="high", provided_layout=None)
        atomic_json(parse / "manifest.json", dict(scene_id=self.root.name, status="complete",
                    sources=sources, products={"graph.json": sources["graph.json"]}, settings=settings))
        seed = self.root / "scene_initialization"
        self.seed = seed / "manifest.json"
        atomic_json(self.seed, dict(scene_id=self.root.name, status="partial", failed_asset_ids=["x"],
                    source_sha256=digest(parse / "manifest.json"), products_sha256=self.files(seed, "seed")))

    def files(self, folder, label):
        hashes = {}
        for name in self.native.ROOM_FILES:
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            # The upstream writer hard-links binary products. Replace each file atomically.
            atomic_json(path, [label, name])
            hashes[name] = digest(path)
        return hashes

    def save_steps(self, last="appearance", preview=False):
        stage = self.checks.stage
        state = dict(scene_id=self.root.name, status="needs_review", completed=[], source_sha256=digest(self.seed))
        for step in self.native.STEPS:
            state["completed"].append(step)
            files = self.files(stage, step)
            if step == "appearance":
                report = stage / self.delivery.REPORT
                report.parent.mkdir(parents=True)
                check = dict(meshes=2, reopened_pixels_verified=[0, 1], editable_room_pixels_verified=[0, 1])
                atomic_json(report, dict(status="complete", preview=preview, visual_acceptance="needs_review",
                            source_sha256=digest(self.checks.root / "contacts/room.blend"),
                            usage_incomplete=True, verified_files=files, frames=[0, 1], readback=check))
                files[self.delivery.REPORT] = digest(report)
                state["appearance"] = dict(report=self.delivery.REPORT, visual_acceptance="needs_review")
            atomic_json(stage / "manifest.json", dict(state, products_sha256=files))
            self.checks.save(step)
            if step == last:
                break

    def test_native_publication_keeps_review_status_and_usage_gap(self):
        self.save_steps()
        result = self.delivery.endpoint(self.root, 0)
        self.assertTrue(result["published"])
        self.assertEqual(result["appearance"]["visual_acceptance"], "needs_review")
        self.assertTrue(result["appearance"]["usage_incomplete"])
        self.assertEqual(result["failed_asset_ids"], ["x"])
        self.assertFalse(self.delivery.endpoint(self.root, 1)["published"])
        atomic_json(self.checks.stage / "room.glb", ["wrong room"])
        with self.assertRaisesRegex(ValueError, "Changed room artifact"):
            self.delivery.endpoint(self.root, 0)

    def test_interruption_only_preserves_adopted_stage(self):
        self.assertEqual(self.delivery.endpoint(self.root, 124)["candidate"], "seed")
        self.save_steps("contacts")
        self.files(self.root / ".appearance-preview", "preview")
        self.assertEqual(self.delivery.endpoint(self.root, 124)["candidate"], "contacts")
        with self.assertRaisesRegex(ValueError, "without an adopted appearance"):
            self.delivery.endpoint(self.root, 0)
        (self.checks.stage / "manifest.json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing refinement manifest"):
            self.delivery.endpoint(self.root, 124)
        atomic_json(self.root / "scene_parsing/observations/manifest.json", ["changed"])
        with self.assertRaisesRegex(ValueError, "Changed parsing input"):
            self.delivery.endpoint(self.root, 124)

    def test_preview_report_fails_even_inside_adopted_checkpoint(self):
        self.save_steps(preview=True)
        with self.assertRaisesRegex(ValueError, "Unverified appearance"):
            self.delivery.endpoint(self.root, 0)

    def assessment_inputs(self):
        base = self.root.parent
        raw = base / "converted/mock"
        raw.mkdir(parents=True)
        split = raw / "input-split.json"
        atomic_json(split, dict(layout=False))
        room = dict(manifest=digest(split), split=digest(split), location="mock")
        self.enterContext(patch.object(self.delivery, "registered_rooms", return_value={"rooms": {"fixture": room}}))
        self.enterContext(patch.object(self.delivery, "camera_screen"))
        return base, base / "evaluation"

    def test_frozen_selector_accepts_low_scoring_unpublished_checkpoint(self):
        import final_metrics
        import games_score
        import instance_boxes

        base, job = self.assessment_inputs()
        report = dict(self.delivery.endpoint(self.root, 124), inputs=dict(room="fixture"))

        def reopened(role):
            folder = Path("run/results") / role
            folder.mkdir(parents=True)
            atomic_json(folder / "metrics.json", dict(held=dict(within_50mm=dict(mean=0.13))))
            atomic_json(folder / "evidence.json", {})
            return dict(sha=report["sha256"], objects={"1": dict(carried=["child"])})

        with patch.object(self.delivery, "readback", side_effect=reopened):
            self.delivery.assess(base, self.root, job, report)
        run, role, sha = instance_boxes.endpoint(job)
        self.assertEqual((run, role, sha), (job, "author", report["sha256"]))
        selected = final_metrics.selection(run, role, None)
        self.assertEqual(selected["candidate"], "seed")
        self.assertFalse(selected["published"])
        self.assertFalse(selected["meter_complete"])
        outcome = self.delivery.read(job / "outcome.json")
        self.assertEqual(outcome["readback"], digest(job / "readback.json"))
        pin = selected["outcome"]
        self.assertEqual(games_score.verify(job, pin), "fixture")
        for change in (dict(candidate="published", published=True), dict(meter_complete=True)):
            with self.subTest(change=change):
                atomic_json(job / "outcome.json", dict(outcome, **change))
                with self.assertRaisesRegex(ValueError, "Changed GAMES"):
                    games_score.score(job, pin, base)
                with self.assertRaisesRegex(ValueError, "Inconsistent external"):
                    games_score.verify(job, digest(job / "outcome.json"))
        atomic_json(job / "outcome.json", outcome)
        atomic_json(job / "native.json", dict(report, inputs=dict(room="another")))
        with self.assertRaisesRegex(ValueError, "Changed GAMES"):
            games_score.score(job, pin, base)
        self.assertFalse((job / "measurement.json").exists())

    def test_failed_readback_preserves_native_receipt_and_never_scores(self):
        self.save_steps()
        report = self.delivery.endpoint(self.root, 0)
        report["inputs"] = dict(room="fixture")
        base, job = self.assessment_inputs()
        with patch.object(self.delivery, "readback", side_effect=RuntimeError("Blender stopped")):
            with self.assertRaisesRegex(RuntimeError, "Blender stopped"):
                self.delivery.assess(base, self.root, job, report)
            with self.assertRaises(FileExistsError):
                self.delivery.assess(base, self.root, job, report)
        self.assertEqual(self.delivery.read(job / "native.json"), report)
        self.assertEqual(digest(job / "jobs/author/work/scene.glb"), report["sha256"])
        self.assertFalse((job / "readback.json").exists())
        self.assertFalse((job / "outcome.json").exists())
        self.assertFalse((self.root / "raw").exists())


class CloudDispatch(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.formal = self.root / "formal"
        self.formal.mkdir()
        for name in ("queue.lock", "measurement.lock"):
            (self.formal / name).touch()
        self.ledger = self.root / "today.json"
        self.budget = dict(utc_day=datetime.now(timezone.utc).date().isoformat(),
                           subscription_only=True, incurred=1, in_flight=5, reserved=60)
        atomic_json(self.ledger, self.budget)
        self.job = self.root / "comparisons/pi3x-bb1deea4/inference/capture-05"
        self.job.parent.parent.mkdir(parents=True)
        self.enterContext(patch.object(pi3x_run, "STUDY", self.root))
        self.enterContext(patch.object(pi3x_run, "camera_receipt", return_value="fixture"))
        self.resources = self.enterContext(patch.object(batch, "resources"))
        self.service = self.enterContext(patch.object(pi3x_run.subprocess, "run"))
        self.sampler = self.enterContext(patch.object(pi3x_run.subprocess, "Popen"))

    def test_offline_check_uses_one_capture_and_never_takes_gpu(self):
        pi3x_run.run("capture-00", self.ledger, False)
        args = self.service.call_args.args[0]
        self.assertIn("--property=PrivateDevices=yes", args)
        self.assertIn("--property=PrivateNetwork=yes", args)
        self.assertIn("/input/capture-00", " ".join(args))
        self.assertNotIn("--run", args)
        self.assertNotIn("capture-01", " ".join(args))
        self.assertFalse(self.job.exists())
        self.resources.assert_not_called()
        self.sampler.assert_not_called()
        (self.formal / "held.jpg").touch()
        with self.assertRaisesRegex(ValueError, "Unexpected files"):
            pi3x_run.exact_files(self.formal, {"measurement.lock", "queue.lock"})

    def test_pi3x_defers_other_captures_before_any_work(self):
        for name in ("capture-00", "capture-02", "capture-04"):
            with self.assertRaisesRegex(ValueError, "deferred"):
                pi3x_run.run(name, self.ledger, True)
        self.resources.assert_not_called()
        self.service.assert_not_called()
        self.sampler.assert_not_called()

    def test_locks_and_ledger_handoff_prevent_dispatch(self):
        for name in ("queue.lock", "measurement.lock"):
            with (self.formal / name).open() as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                with self.assertRaises(BlockingIOError):
                    pi3x_run.run("capture-05", self.ledger, True)
        self.resources.assert_not_called()
        self.resources.side_effect = lambda: atomic_json(self.ledger, dict(self.budget, reserved=62))
        with self.assertRaisesRegex(ValueError, "Ledger changed"):
            pi3x_run.run("capture-05", self.ledger, True)
        self.assertFalse(self.job.exists())
        self.service.assert_not_called()
        self.sampler.assert_not_called()

    def simulate(self, code, *, early=None, tail=""):
        def sample(args, stdout):
            stdout.write("start, 109, 0\npeak, 7102, 45\n" + tail)
            return Mock(**{"poll.return_value": early})

        def prediction(args, **options):
            output = self.job / "output/cloud"
            output.mkdir()
            atomic_json(output / "geometry.json", {"points": 100})
            return Mock(returncode=code)

        self.sampler.side_effect = sample
        self.service.side_effect = prediction
        pi3x_run.run("capture-05", self.ledger, True)

    def test_prediction_binds_cost_camera_and_telemetry(self):
        self.simulate(0)
        output = self.job / "output/cloud"
        sha = digest(self.job / "inference.json")
        record = pi3x_run.verify_inference(self.job, "fixture", output, sha)
        self.assertEqual(record["sampled_peak_mib"], 7102)
        with self.assertRaisesRegex(ValueError, "inputs"):
            pi3x_run.verify_inference(self.job, "different", output, sha)
        (self.job / "gpu.csv").write_text("changed, 7102, 12\n")
        with self.assertRaisesRegex(ValueError, "metering"):
            pi3x_run.verify_inference(self.job, "fixture", output, sha)

    def test_early_sampler_exit_cannot_certify_partial_peak(self):
        with self.assertRaisesRegex(RuntimeError, "Do not resubmit"):
            self.simulate(0, early=1)
        record = json.loads((self.job / "inference.json").read_text())
        self.assertEqual(record["sampler_early_exit"], 1)
        self.assertIsNone(record["sampled_peak_mib"])

    def test_truncated_sample_does_not_erase_cost(self):
        with self.assertRaisesRegex(RuntimeError, "Do not resubmit"):
            self.simulate(0, tail="last, 12")
        record = json.loads((self.job / "inference.json").read_text())
        self.assertIsNone(record["sampled_peak_mib"])
        self.assertGreater(record["instance_estimate_usd"], 0)

    def test_failed_prediction_preserves_sampling_and_prevents_retry(self):
        with self.assertRaisesRegex(RuntimeError, "Do not resubmit"):
            self.simulate(7)
        with self.assertRaises(FileExistsError):
            pi3x_run.run("capture-05", self.ledger, True)
        self.service.assert_called_once()
        self.assertEqual(Path(self.service.call_args.kwargs["stdin"].name), self.formal / "queue.lock")
        self.assertEqual(Path(self.service.call_args.kwargs["stdout"].name), self.formal / "measurement.lock")
        record = json.loads((self.job / "inference.json").read_text())
        self.assertEqual(record["sampled_peak_mib"], 7102)
        self.assertEqual(record["exit"], 7)
        self.assertTrue(record["instance_estimate_usd"] > 0)
        self.assertIsNotNone(record["geometry"])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            pi3x_run.verify_inference(self.job, "fixture", self.job / "output/cloud",
                                       digest(self.job / "inference.json"))
        self.assertEqual(digest(self.ledger), digest(self.job / "reservation.json"))


class CloudAlignment(unittest.TestCase):
    @unittest.skipUnless(find_spec("games_boxer") and find_spec("plyfile"), "Needs GAMES and plyfile")
    def test_full_camera_handoff_and_corrupt_exports(self):
        import games_readback

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = root / "capture-00"
            job = root / "jobs/capture-00"
            output = job / "output/cloud"
            split = dict(model_frames=[0, 1], review_frames=list(range(2, 22)), frame_files={})
            k = np.array([[150., 0, 118], [0, 155., 95], [0, 0, 1.]])
            for i in split["model_frames"]:
                pose = np.eye(4)
                pose[0, 3] = i
                split["frame_files"][str(i)] = save_frame(
                    root, i, i, Image.new("RGB", (1920, 1440), (0, 0, 120 * i)),
                    np.ones((192, 256), np.uint16), k, pose, [0, 0, 256, 192]
                )
            atomic_json(root / "input-split.json", split)
            info = games_views.stage(root, dict(manifest=digest(root / "input-split.json")), scene)
            room = "mushroom-kokko"
            atomic_json(scene.with_suffix(".json"), dict(room=room, code=digest(games_views.__file__), **info))
            receipt = digest(scene.with_suffix(".json"))
            _, names, poses, _ = pi3x_scene.inputs(scene, receipt)
            bundle = root / "bundle"
            (bundle / "source").mkdir(parents=True)
            index = bundle / "source-index.json"
            atomic_json(index, dict(files={"stub": digest(scene / "conditioning.npz")}))
            (bundle / "source/stub").write_bytes((scene / "conditioning.npz").read_bytes())

            def predict(weights, images, conditions, folder):
                points = (poses[:, :3, 3] + 2 * poses[:, :3, 2]).astype("f4")
                pi3x_scene.write_cloud(folder / "result.ply", points, np.full_like(points, 0.5))
                return poses, len(points), 0

            with (patch.object(games_readback, "registered_rooms", return_value={"rooms": {room: info}}),
                  patch.object(pi3x_scene, "SOURCE", digest(index)),
                  patch.object(pi3x_run, "camera_receipt", return_value=receipt),
                  patch.object(pi3x_scene, "load_views", return_value=(np.empty((2,)), None)),
                  patch.object(pi3x_scene, "predict", predict),
                  patch.object(pi3x_scene.sys, "path", list(pi3x_scene.sys.path))):
                pi3x_scene.run(scene, receipt, bundle, output)
                summary = output / "geometry.json"
                atomic_json(job / "reservation.json", {"fixture": True})
                atomic_json(job / "dispatch.json", dict(
                    capture=scene.name, inputs=receipt, producer=pi3x_run.PRODUCER,
                    worker=digest(pi3x_run.__file__), source=digest(index), weights=pi3x_scene.WEIGHT,
                    budget=digest(job / "reservation.json"),
                ))
                (job / "gpu.csv").write_text("sample, 10500, 45\n")
                atomic_json(job / "inference.json", dict(
                    dispatch=digest(job / "dispatch.json"), exit=0, geometry=digest(summary),
                    gpu=digest(job / "gpu.csv"), sampled_peak_mib=10500, sampler_early_exit=None,
                    instance_estimate_usd=2.24208/60, api_paid_usd=0, seconds=60, model_responses=0,
                ))
                verified = games_readback.verify(scene, receipt, output, digest(job / "inference.json"))
                self.assertEqual((verified["seconds"], verified["sampled_peak_mib"]), (60, 10500))
                self.assertEqual((verified["views"], verified["points"]), (2, 2))
                self.assertEqual((verified["room"], verified["manifest"]), (room, info["manifest"]))
                loaded = games_readback.prepare_observations.ScanNetPPScene.load(output / scene.name)
                fit, stats = pi3x_scene.alignment(poses, poses)
                stats["p95_mm"] += 0.0002
                with patch.object(pi3x_scene, "alignment", return_value=(fit, stats)):
                    games_readback.verify_package(scene, receipt, output, digest(summary))
                    stats["p95_mm"] += 0.01
                    with self.assertRaisesRegex(ValueError, "p95_mm"):
                        games_readback.verify_package(scene, receipt, output, digest(summary))
                projector = games_readback.prepare_observations.SceneDepthProjector(loaded)
                self.check_projection_receipt(loaded, projector.export(root / "projected"))
                with self.assertRaisesRegex(ValueError, "another room"):
                    games_readback.check_room("capture-03", verified)
                with self.assertRaisesRegex(ValueError, "split"):
                    games_readback.check_room(scene.name, dict(verified, manifest="unregistered"))
                with patch.object(games_readback, "READER", "wrong"), self.assertRaisesRegex(ValueError, "reader"):
                    games_readback.verify_package(scene, receipt, output, digest(summary))
                rgb = output / scene.name / "dslr/resized_undistorted_images"
                original = (rgb / names[0]).read_bytes()
                (rgb / names[0]).write_bytes((rgb / names[1]).read_bytes())
                with self.assertRaisesRegex(ValueError, "photograph"):
                    games_readback.verify_package(scene, receipt, output, digest(summary))
                (rgb / names[0]).write_bytes(original)

                # Re-seal a faulty export so a hash check alone would not detect the error.
                folder = output / scene.name / "pi3"
                manifest = folder / "manifest.json"
                cameras = folder / "cameras.npz"
                meta = json.loads(manifest.read_text())
                report = json.loads(summary.read_text())
                for count, shift, error in ((1, 0, "conditioning"), (2, 1, "transform")):
                    matrix = np.eye(4)
                    matrix[0, 3] = shift
                    np.savez(cameras, image_names=names[:count], input_c2w=poses[:count],
                             prediction_to_dataset=matrix)
                    meta["cameras"]["sha256"] = digest(cameras)
                    atomic_json(manifest, meta)
                    report["manifest"] = digest(manifest)
                    atomic_json(summary, report)
                    with self.assertRaisesRegex(ValueError, error):
                        games_readback.verify_package(scene, receipt, output, digest(summary))

    def check_projection_receipt(self, loaded, path):
        from games_readback import verify_observations

        verify_observations(loaded, path.parent)
        original = path.read_text()

        def rejects(record, error):
            atomic_json(path, record)
            with self.assertRaisesRegex(ValueError, error):
                verify_observations(loaded, path.parent)

        shifted = json.loads(original)
        shifted["frames"][1]["K"][0][2] += 1
        rejects(shifted, "projection camera")
        test_split = json.loads(original)
        test_split["inputs"]["observation_split"] = "test"
        rejects(test_split, "observation inputs")
        translated = json.loads(original)
        translated["configuration"]["source_to_world"][0][3] += 0.1
        rejects(translated, "cloud")
        record = json.loads(original)
        (path.parent / record["frames"][0]["depth"]).write_bytes(b"replaced")
        rejects(record, "projected depth")

    def test_prediction_to_dataset_on_a_straight_path(self):
        model = np.repeat(np.eye(4)[None], 4, axis=0)
        model[:, 0, 3] = np.arange(4)
        target = model.copy()
        r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        target[:, :3, :3] = r
        target[:, :3, 3] = 2 * model[:, :3, 3] @ r.T + [1, 2, 3]
        transform, stats = alignment(target, model)
        np.testing.assert_allclose(transform[:3, :3], 2 * r, atol=1e-8)
        np.testing.assert_allclose(transform[:3, 3], [1, 2, 3], atol=1e-8)
        self.assertLess(stats["p95_mm"], 1e-6)
        self.assertLess(stats["p95_degrees"], 1e-6)
        with self.assertRaisesRegex(ValueError, "baseline"):
            alignment(target, np.repeat(model[:1], 4, axis=0))


if __name__ == "__main__":
    unittest.main()
