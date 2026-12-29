"""Exercise the 24-room analysis without invoking either editor."""

from contextlib import chdir
import fcntl
import json
from pathlib import Path
import tarfile
import tempfile
from threading import Barrier
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from checkpoint import build_sources, digest
import atlas_views
import candidates
import routing
import replay_audit
import three_rooms
import v9_assets
import edit_pair
import initial_rows
import paired
import vanilla_pairs
import vanilla_preview
import vanilla_six


class DevelopmentConcurrency(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.control = self.root / "comparisons/vanilla-7beff4ab/paired-six"
        for base in (self.root / "formal", self.control):
            base.mkdir(parents=True)
            for name in ("queue.lock", "measurement.lock"):
                (base / name).touch()

    def test_no_probe_beside_a_reserved_gpu_or_a_scoring_job(self):
        with patch("batch.check_budget") as budget, patch.object(edit_pair, "prepare") as prepare:
            for base in (self.root / "formal", self.control):
                for name in ("queue.lock", "measurement.lock"):
                    with (base / name).open() as busy, self.assertRaises(BlockingIOError):
                        fcntl.flock(busy, fcntl.LOCK_EX)
                        edit_pair.experiment(self.root, self.root)
            budget.assert_not_called()
            prepare.assert_not_called()

    def test_real_overlap_distinct_work_and_single_instance_charge(self):
        barrier = Barrier(2, timeout=3)

        def fixture(root, mode, room):
            key = mode + "-" + room
            work = root / mode / room / "jobs/room/work"
            work.mkdir(parents=True)
            (work / "last.txt").write_text(room)
            start = time.time()
            if mode == "parallel":
                barrier.wait()
            time.sleep(0.02)
            end = time.time()
            return dict(
                thread=key,
                responses=[key],
                start=start,
                end=end,
                seconds=end - start,
                cpu_s=0.01,
                peak_bytes=10,
                tools=["command_execution"],
                edit=dict(name=(work / "last.txt").read_text(), meshes=10),
            )

        with patch.object(edit_pair, "edit_one", side_effect=fixture):
            runs = {mode: edit_pair.run_mode(self.root, mode) for mode in ("serial", "parallel")}
        edit_pair.check_sessions(runs)
        self.assertEqual(runs["serial"]["overlap_s"], 0)
        pair = runs["parallel"]
        self.assertGreater(pair["overlap_s"], 0)
        allocated = sum(r["allocated_instance_usd"] for r in pair["rooms"].values())
        self.assertAlmostEqual(allocated + pair["overhead_usd"], pair["instance_estimate_usd"])
        for key in ("thread", "responses"):
            with patch.dict(pair["rooms"]["office"], {key: runs["serial"]["rooms"]["tea"][key]}):
                with self.assertRaisesRegex(ValueError, "collision"):
                    edit_pair.check_sessions(runs)

    def test_interrupted_attempt_cannot_be_dispatched_again(self):
        job = self.root / "serial/office"
        job.mkdir(parents=True)
        with patch("subprocess.run", side_effect=RuntimeError("interrupted")) as call:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                edit_pair.run_mode(self.root, "serial")
            with self.assertRaises(FileExistsError):
                edit_pair.run_mode(self.root, "serial")
            call.assert_called_once()
        self.assertFalse((self.root / "serial/tea/claimed").exists())

    def test_incomplete_reset_or_sampling_rejects_the_trial(self):
        with self.assertRaisesRegex(ValueError, "reset"):
            edit_pair.validate(
                dict(name="mesh", meshes=3, before=[0, 0, 0], moved=[0.01, 0, 0], restored=[0.01, 0, 0]),
                dict(before=[0, 0, 0]),
            )

        def busy(stop, samples):
            samples.append(dict(mib=2, utilization=0))

        with patch.object(edit_pair, "sample_gpu", busy), patch.object(
            edit_pair, "run_mode", return_value={}
        ):
            with self.assertRaisesRegex(RuntimeError, "whole-card"):
                edit_pair.monitored(self.root, "parallel")

    def test_recover_verification_without_another_call(self):
        job = self.root / "serial/office"
        job.mkdir(parents=True)
        (job / "exit.json").write_text('{"code": 0}')
        with patch("subprocess.run") as launch, patch.object(edit_pair, "inspect") as inspect:
            inspect.return_value = {"thread": "original"}
            edit_pair.readback(job, "office")
            self.assertEqual(edit_pair.readback(job, "office"), inspect.return_value)
            inspect.return_value = {"thread": "replaced"}
            with self.assertRaisesRegex(ValueError, "Changed"):
                edit_pair.readback(job, "office")
            launch.assert_not_called()

    def test_retain_token_receipts_from_an_unsuccessful_worker(self):
        job = self.root / "serial/office"
        logs = job / "jobs/room/account/sessions"
        logs.mkdir(parents=True)
        usage = dict(input_tokens=110, cached_input_tokens=80, output_tokens=9)
        meta = dict(type="session_meta", payload=dict(id="thread"))
        row = dict(
            type="token_usage_record", payload=dict(response_id="part", usage=usage, model="gpt-6.3-astra")
        )
        (logs / "rollout-test.jsonl").write_text(json.dumps(meta) + "\n" + json.dumps(row))
        with patch("subprocess.run", side_effect=RuntimeError("interrupted")):
            with self.assertRaises(RuntimeError):
                edit_pair.run_mode(self.root, "serial")
        partial = json.loads((job / "incomplete.json").read_text())
        self.assertEqual(partial["observed"]["part"]["usage"], usage)
        self.assertIn("unterminated_line", partial["audit"]["issues"])
        self.assertNotIn("instance_estimate_usd", partial)

    def test_disallowed_outside_service_and_wrong_target(self):
        with patch.dict("os.environ", {}, clear=True), patch.object(Path, "read_text", return_value="0::/"):
            with self.assertRaisesRegex(RuntimeError, "dedicated"):
                edit_pair.check_owner()
        edit = dict(name="mesh", meshes=3, before=[0, 0, 0], moved=[0.01, 0, 0], restored=[0, 0, 0])
        edit_pair.validate(edit, edit)
        with self.assertRaisesRegex(ValueError, "target"):
            edit_pair.validate(edit, dict(edit, name="other"))
        log = self.root / "events.jsonl"
        log.write_text(
            json.dumps(
                dict(
                    type="item.completed",
                    item=dict(
                        type="command_execution",
                        exit_code=0,
                        command="touch result.json",
                        aggregated_output="",
                    ),
                )
            )
        )
        with self.assertRaisesRegex(ValueError, "Blender"):
            edit_pair.verify_command(log)


class UnfittedSupplement(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        control = vanilla_preview.control_path(self.root)
        self.room = "mushroom-kokko"
        self.job = control / (self.room + "-vanilla")
        self.work = self.job / "jobs/room/work"
        rebuild = self.job / "jobs/rebuild/work"
        for folder in (self.work, rebuild, self.job / "run"):
            folder.mkdir(parents=True)
        first = self.work / "scene.glb"
        first.write_bytes(b"first")
        (self.work / "groups.json").write_text("[]")
        second = rebuild / "scene.glb"
        second.write_bytes(b"second")
        (self.job / "run/workflow.json").write_text('"vanilla"')
        (self.job / "run/fit.json").write_text("false")
        (self.job / "split.json").write_text("{}")
        (self.job / "controller.log").write_text("Source did not replay the original GLB")
        self.task = dict(
            key=self.job.name,
            split=digest(self.job / "split.json"),
            condition="clean",
            config=vanilla_preview.CONFIG,
        )
        (control / "registration.json").write_text(json.dumps(dict(plan=dict(jobs=[self.task]))))
        replay = self.job / "replay.json"
        replay.write_text(json.dumps(dict(source=digest(first), rebuilt=digest(second))))
        self.failure = dict(dispatch="test", replay=digest(replay))
        (self.job / "failure.json").write_text(json.dumps(self.failure))

    def test_frozen_first_export_no_fit_and_cumulative_failed_attempt(self):
        def measure(job, inputs, sha, room):
            self.assertEqual(Path("jobs/aligned/work/scene.glb").read_bytes(), b"first")
            self.assertEqual(json.loads(Path("frozen.json").read_text())["sha256"], sha)
            return dict(measurement="measured")

        first = dict(seconds=22, cost=0.4, meter_complete=False)
        with patch("finish.check_job"), patch("finish.align") as fitter, patch(
            "vanilla_preview.charged", return_value=first
        ), patch("vanilla_preview.measure", measure):
            vanilla_preview.score(self.root, self.room, "today")
            with self.assertRaises(FileExistsError):
                vanilla_preview.score(self.root, self.room, "today")
            fitter.assert_not_called()
        record = json.loads((self.root / "recovery" / self.job.name / "recovery.json").read_text())
        self.assertFalse(record["native_published"] or record["cumulative_meter_complete"])
        self.assertAlmostEqual(record["cumulative_observed_usd"], 0.4 + record["instance_estimate_usd"])

    def test_changed_glb_or_calibration_invalidates_control_identity(self):
        (self.work / "scene.glb").write_bytes(b"replacement")
        with patch("finish.check_job"), self.assertRaisesRegex(ValueError, "Different editor"):
            vanilla_preview.source(self.job, self.task, self.failure)
        (self.job / "run/fit.json").write_text("true")
        with self.assertRaisesRegex(ValueError, "Calibration"):
            vanilla_preview.source(self.job, self.task, self.failure)


class ThreeRoomControl(unittest.TestCase):
    def test_drop_findings_and_reselect_views_from_the_common_packet(self):
        from self_refinement import neutral_packet
        from refine_room import verify_initial_packet
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            archive = Path("prior/jobs/targeted")
            draft = Path("draft/jobs/room/work")
            pages = Path("jobs/review/work")
            for folder in (archive / "work", draft, pages):
                folder.mkdir(parents=True)
            (pages.parent / "review.json").write_text("private review")
            (draft / "build.py").write_text("draft")
            files = {"findings.json": "secret", "task.txt": "Read findings.json.", "start.glb": "glb"}
            for i in range(10):
                name = ("page" if i < 4 else "optional") + f"{i:05}.jpg"
                files[name] = str(i)
                (pages / f"page{i:05}.jpg").write_text(str(i))
            inputs = {}
            for name, text in files.items():
                path = archive / "work" / name
                path.write_text(text)
                inputs[name] = digest(path)
            (archive / "input.json").write_text(json.dumps(inputs))
            (archive / "assignment.json").write_text(json.dumps(dict(
                review=digest(pages.parent / "review.json"), attached=[0, 1, 2, 3],
                editable={"build.py": digest(draft / "build.py")})))
            neutral_packet(Path("draft"), Path("prior"), dict(model=inputs["start.glb"], frames=list(range(10))))
            job = Path("jobs/targeted")
            verify_initial_packet(job)
            self.assertFalse((job / "work/findings.json").exists())
            self.assertNotIn("findings", (job / "work/task.txt").read_text())
            self.assertEqual(sorted(int(p.read_text()) for p in (job / "work").glob("page*.jpg")), [0, 3, 6, 9])
            self.assertEqual(len(list((job / "work").glob("optional*.jpg"))), 6)

    def test_unplanned_tools_use_only_requested_inventory_and_never_add_edges(self):
        from no_explicit_planner import tool_request
        inventory = {"1", "2", "3", "4"}
        result = tool_request({"trellis": [1, 2], "transparent": [4]}, inventory)
        self.assertEqual(result["supports"], [])
        for invalid in ({"trellis": [1, 2, 3, 4]}, {"paper": [5]}, {"supports": [[1, 2]]},
                        {"trellis": [2], "paper": [2]}, {"paper": ["../1"]}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                tool_request(invalid, inventory)

    def test_ablations_share_meter_including_failed_work_excluding_survey(self):
        from ablation_meter import sample
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for room, role, response in (("arkit-42444953", "repair/jobs/targeted", "a"),
                                     ("mushroom-honka", "draft/jobs/survey", "old"),
                                     ("replica-room1", "draft/jobs/room", "b")):
            log = root / room / role / "account/sessions/rollout-test.jsonl"
            log.parent.mkdir(parents=True)
            usage = dict(input_tokens=500, cached_input_tokens=200, output_tokens=10)
            row = dict(response_id=response, model="gpt-6.3-astra", usage=usage)
            log.write_text(json.dumps(dict(type="token_usage_record", payload=row)) + "\n")
        seen, offsets = {}, {}
        self.assertEqual(sample(root, seen, offsets), 0.144)
        self.assertEqual(sample(root, seen, offsets), 0.144)
        self.assertEqual(set(seen), {"a", "b"})

    def test_expansion_meters_new_survey_once_and_rejects_unregistered_arms(self):
        from ablation_meter import allowance, sample
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "expand-01"
        name = "arkit-47430023"
        for branch, role, response in (("runs/" + name + "-vanilla", "room", "a"),
                                       ("runs/" + name + "-routed", "survey", "b"),
                                       (name + "/draft", "survey", "b"),
                                       (name + "/guided", "targeted", "c"),
                                       (name + "/repair", "targeted", "d")):
            log = root / branch / "jobs" / role / "account/sessions/rollout-x.jsonl"
            log.parent.mkdir(parents=True)
            usage = dict(input_tokens=500, cached_input_tokens=200, output_tokens=10)
            row = dict(response_id=response, model="gpt-6.3-astra", usage=usage)
            log.write_text(json.dumps(dict(type="token_usage_record", payload=row)) + "\n")
        self.assertEqual(sample(root, {}, {}), 0.288)
        self.assertEqual(allowance(root, root / name / "draft", "room")[1], 1650)
        for branch, role in (("runs/arkit-48018375-vanilla", "room"),
                             (name + "/draft", "planner"), (name + "/draft", "targeted"),
                             ("runs/" + name + "-routed-targeted", "targeted")):
            with self.assertRaises(ValueError):
                allowance(root, root / branch, role)

    def test_expansion_requires_screening_even_for_one_supported_object(self):
        from expand_rooms import screen
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        work = root / "jobs/room/work"
        work.mkdir(parents=True)
        (work / "graph.json").write_text('{"3":{"name":"seat","route":"occluded"}}')
        graph = digest(work / "graph.json")
        (work.parent / "input.json").write_text(json.dumps({"graph.json": graph}))
        (root / "split.json").write_text("{}")

        def pack(source, key, path):
            np.savez(path, meta=json.dumps({"views": {}}))

        with patch.object(atlas_views, "eligible_objects", return_value={"3"}), \
                patch.object(atlas_views, "pack", side_effect=pack), \
                patch.object(atlas_views, "support_fraction") as support:
            for folder, second, skipped in (("weak", 0.49, True), ("eligible", 0.50, False)):
                room = root / folder
                room.mkdir()
                support.return_value = {"1": 0.8, "2": second}
                screen(root, room)
                self.assertEqual((room / "no-atlas.json").is_file(), skipped)

        from expand_rooms import mesh_candidates
        room = root / "weak"
        packet = digest(room / "3.npz")
        (room / "binding.json").write_text(json.dumps({"packets": {"3": {"packet": packet}}}))
        with patch.object(v9_assets, "generate") as generate:
            with self.assertRaisesRegex(ValueError, "Unscreened"):
                mesh_candidates(root, room, "budget")
            generate.assert_not_called()

    def test_orphaned_editor_blocks_new_model_dispatch(self):
        from ablation_meter import check_idle
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        job = root / "arkit-42444953/repair/jobs/targeted"
        job.mkdir(parents=True)
        (job / "meter.json").write_text('{"unit": "home-ablation-previous"}')
        with patch("subprocess.check_output", return_value="home-ablation-previous.service active") as query:
            with self.assertRaisesRegex(RuntimeError, "not finished"):
                check_idle(root)
            self.assertIn("home-ablation-previous.service", query.call_args.args[0])
            query.return_value = ""
            check_idle(root)

    def test_single_agent_reconciles_continuations_and_never_duplicates_budget(self):
        from single_session import continue_thread, observe, stage_usage
        import uuid
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        prior = root / "draft/jobs/planner"
        job = root / "draft/jobs/room"
        log = Path("account/sessions/rollout-first.jsonl")
        thread = str(uuid.uuid4())
        first = dict(input_tokens=100, cached_input_tokens=60, output_tokens=9)
        second = dict(input_tokens=200, cached_input_tokens=120, output_tokens=18)

        def append(stage, kind, **data):
            path = stage / log
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("a") as stream:
                stream.write(json.dumps(dict(type=kind, payload=data)) + "\n")
        append(prior, "session_meta", id=thread)
        append(prior, "token_usage_record", model="gpt-6.3-astra", response_id="a", usage=first)
        (prior / "receipt.json").write_text(json.dumps(dict(
            verified=True, inputs_unchanged=True, receipts=dict(a=first))))
        continue_thread(job, prior)
        append(job, "token_usage_record", model="gpt-6.3-astra", response_id="b", usage=second)
        seen, offsets = {}, {}
        for _ in range(2):
            self.assertAlmostEqual(observe(root, seen, offsets), 0.0528)
        events = [dict(type="thread.started", thread_id=thread)]
        for total in [second, {k: first[k] + second[k] for k in first}]:
            fresh, usage = stage_usage(job, events, dict(a=first, b=second), [total])
            self.assertEqual(fresh, {"b": second})
            self.assertEqual(usage[0]["output_tokens"], 18)
        with self.assertRaises(ValueError):
            stage_usage(job, [], dict(a=first, b=second), [second])
        with self.assertRaises(ValueError):
            stage_usage(job, events, dict(a=second, b=second), [second])

    def test_single_agent_copies_perception_but_excludes_planning_and_scores(self):
        import single_agent
        old = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (old / "run/scan").mkdir(parents=True)
        inventory = old / "run/scan/inventory.json"
        inventory.write_text("{}")
        (old / "run/survey.lock").write_text(digest(inventory))
        (old / "run/discovery.json").write_text('{"status":"complete"}')
        for role in ("survey", "planner", "room", "review"):
            work = old / "jobs" / role / "work"
            work.mkdir(parents=True)
            (work / "last.txt").write_text(role)
        with patch.object(single_agent, "check_job"):
            approved = single_agent.perception_files(old)
        self.assertIn(old / "jobs/survey/work/last.txt", approved)
        self.assertTrue(all(f.relative_to(old).parts[:2] == ("jobs","survey")
                            for f in approved if "jobs" in f.relative_to(old).parts))

    def test_object_fit_uses_visible_support_and_rejects_reflections(self):
        import sys
        with patch.object(sys, "path", [str(Path(routing.__file__).parent / "fit"), *sys.path]):
            from asset_fit import initial_axes, measure, Mesh, trace_mesh
        v = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype=float)
        axes = list(initial_axes(v, np.array([3, 1, 2])))
        self.assertTrue(axes)
        self.assertTrue(all(np.isclose(np.linalg.det(r), 1) for r in axes))
        triangles = np.array([[0, 1, 2], [1, 2, 3]])
        matrix = np.eye(4)
        matrix[:3, 3] = [1., 2., 3.]
        before = Mesh(v, triangles)
        placed = Mesh(v + [1., 2., 3.], triangles[::-1, ::-1])
        self.assertTrue(trace_mesh(before, placed, matrix)["verified"])
        placed.v[-1, 0] += .005
        self.assertFalse(trace_mesh(before, placed, matrix)["verified"])
        # The second pixel is behind another object. The third is visible but has no depth.
        bg = np.array([[[3, .9, 3]]])
        masks = np.array([[[True, False, True]]])
        result = measure(np.ones_like(bg), bg, masks, np.array([[[1, 1, 0]]]), [1])
        self.assertAlmostEqual(result["iou"], 1)
        self.assertAlmostEqual(result["depth"], .5)
        self.assertAlmostEqual(result["score"], 1.24)

    def test_light_solver_recovers_power_in_standard_display_space(self):
        from v9_materials import solve_powers
        basis = np.zeros((100, 3, 2))
        basis[:, :, 1] = np.linspace(.01, .3, 100)[:, None]
        linear = 1.4 * basis[:, 0, 1] * 2**(-.82)
        target = 255 * (1.055 * linear ** (1/2.4) - .055)
        self.assertAlmostEqual(solve_powers(basis, target)[0], 1.4, places=2)

    def test_atlas_packet_rejects_wrong_route_or_extra_input(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            crop = folder / "source.png"
            Image.new("RGBA", (16, 16), "blue").save(crop)
            asset = dict(operation="fixture", view=0, sha256=digest(crop))
            record = folder / "provenance.json"
            record.write_text(json.dumps({"candidates": {"71-a0": asset}}))
            path = folder / "atlas-input.tar.gz"
            with tarfile.open(path, "w:gz") as archive:
                archive.add(crop, "crops/71-a0.png")
                archive.add(record, record.name)
            source = folder / (folder.name + "-routed")
            job = source / "jobs/planner"
            (job / "work").mkdir(parents=True)
            split = source / "split.json"
            split.write_text('{"model_frames":[1,2]}')
            response = job / "work/last.txt"
            receipt = job / "receipt.json"
            def route(keys):
                response.write_text(json.dumps(dict(occluded=keys, trellis=[])))
                receipt.write_text(json.dumps(dict(verified=True, inputs_unchanged=True, tools=[],
                                                    sha={"work/last.txt":digest(response)})))
            route([71])
            meta = dict(object_id="71", split=digest(split), views={"1":{}, "2":{}})
            np.savez(folder / "71.npz", meta=json.dumps(meta))
            packet = dict(packet=digest(folder / "71.npz"), split=digest(split), frames=["1","2"],
                          request="a"*64, operation="fixture")
            binding = folder / "binding.json"
            binding.write_text(json.dumps(dict(room=folder.name, archive=digest(path), packets={"71":packet})))
            v9_assets.prepare(folder, digest(binding), source)
            split.write_text('{"model_frames":[2,3]}')
            with self.assertRaisesRegex(ValueError, "split"):
                v9_assets.prepare(folder, digest(binding), source)
            split.write_text('{"model_frames":[1,2]}')
            route([])
            with self.assertRaisesRegex(ValueError, "Unverified"):
                v9_assets.prepare(folder, digest(binding), source)
            route([71])
            (folder / "crops/other.png").touch()
            with self.assertRaisesRegex(ValueError, "Different Atlas"):
                v9_assets.prepare(folder, digest(binding), source)

    def test_incomplete_batch_classifies_every_view(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "meshes").mkdir()
            (folder / "meshes/71-a1.glb").write_bytes(b"glTF")
            meshes, failures = v9_assets.mesh_results(folder, ["71-a1", "71-a2"])
            self.assertFalse(meshes)
            self.assertEqual(set(failures), {"71-a1", "71-a2"})

    def test_object_views_reject_shifted_depth_and_keep_metric_rays(self):
        eyes = {"1": [0, 0, -1], "2": [.01, 0, -1], "3": [2, 0, -1]}
        views = {key: dict(eye=eye, rotation=np.eye(3), K=np.diag([500, 500, 1]))
                 for key, eye in eyes.items()}
        data = {key + "depth": np.full((8, 16), 1000, dtype="uint16") for key in views}
        self.assertEqual(atlas_views.support_fraction(views, data), {"1": 1, "2": 1, "3": 0})
        eye = np.array([.2, -.5, .7])
        _, axes, k = atlas_views.camera(eye, 0.6)
        self.assertAlmostEqual(np.linalg.det(axes), 1.0)
        xy = k @ axes.T @ -eye
        np.testing.assert_allclose(xy / xy[2], [480, 360, 1])

    def test_held_camera_never_enters_object_packet(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            work = folder / "jobs/room/work"
            work.mkdir(parents=True)
            path = work / "cameras.json"
            path.write_text('{"1": {}, "2": {}}')
            (work.parent / "input.json").write_text(json.dumps({"cameras.json": digest(path)}))
            (folder / "split.json").write_text('{"model_frames": [1], "review_frames": [2]}')
            packet = folder / "out.npz"
            with self.assertRaisesRegex(ValueError, "modeling cameras"):
                atlas_views.pack(folder, "71", packet)
            self.assertFalse(packet.exists())

    def test_only_selected_cases_each_with_own_feedback(self):
        rooms = ("arkit-42444953", "mushroom-honka", "replica-room1")
        jobs = [dict(room=r, key=r + "-release", condition="clean", split=r)
                for r in reversed(vanilla_six.ROOMS)]
        plan = three_rooms.tasks(dict(jobs=jobs))
        self.assertEqual([j["split"] for j in plan[::2]], list(rooms))
        for build, feedback in zip(plan[::2], plan[1::2]):
            self.assertEqual(build["config"]["workflow"], "routed")
            self.assertEqual(feedback["source"], build["key"])
            self.assertEqual(feedback["mode"], "targeted")
        with self.assertRaises(ValueError):
            three_rooms.tasks(dict(jobs=jobs + [jobs[0]]))
        with self.assertRaises(ValueError):
            three_rooms.tasks(dict(jobs=jobs[1:]))

    def test_graph_rejects_cycles_and_conflicting_tool_assignments(self):
        objects = {str(i): dict(name=str(i)) for i in range(1, 5)}
        plan = dict(trellis=[1], draped=[], transparent=[3], occluded=[], supports=[[1, 2]])
        nodes = routing.graph(plan, objects)
        self.assertEqual(nodes["1"]["support"], "2")
        self.assertEqual(nodes["2"]["route"], "parametric")
        shelf = dict(plan, supports=[[1, 2], [1, 3], [1, 4], [1, 4]])
        self.assertEqual(routing.graph(shelf, objects)["1"]["supports"], ["2", "3", "4"])
        shelf["supports"].append([4, 1])
        with self.assertRaisesRegex(ValueError, "cycle"):
            routing.graph(shelf, objects)
        for change in (dict(supports=[[1, 2], [2, 1]]), dict(draped=[1]),
                       dict(trellis=[1, 2, 3, 4]), dict(supports=[[1, 5]])):
            with self.assertRaises(ValueError):
                routing.graph(dict(plan, **change), objects)

    def test_asset_uses_training_mask_and_survives_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            Path("raw").mkdir()
            Path("run/scan").mkdir(parents=True)
            Image.new("RGB", (8, 6), "red").save("raw/frame_00001.jpg")
            Image.new("L", (6, 8), 255).save("run/scan/7-1.png")
            item = dict(masks={"1": dict(usable=True, area=48, fit=0.5),
                               "2": dict(usable=True, area=90, fit=1)})
            evidence = routing.crop("7", item, {1}, Path("crop.png"))
            self.assertEqual(evidence["frame"], 1)
            self.assertEqual(routing.crop("7", item, {1}, Path("crop.png")), evidence)
            Path("crop.png").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                routing.crop("7", item, {1}, Path("crop.png"))
            self.assertIsNone(routing.crop("7", item, {3}, Path("none.png")))
            work = Path("editor")
            work.mkdir()
            for name in ("scene.glb", "routed-7.glb", "candidate.glb"):
                (work / name).touch()
            self.assertEqual(list(build_sources(work)), [work / "routed-7.glb"])

    def test_interrupted_mesh_is_reported_as_fallback(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            mesh = Path("incomplete.glb")
            mesh.write_bytes(b"glTF" + bytes(60))
            node = dict(route="trellis")
            routing.attach_mesh(Path("."), mesh, "7", node)
            self.assertEqual(node["route"], "parametric")
            self.assertEqual(node["rejected_sha256"], digest(mesh))
            self.assertNotIn("asset", node)

    def test_solver_timeout_and_repaired_asset_declaration(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            with Path("log").open("w") as log:
                self.assertIsNone(candidates.run_bounded(["/bin/sleep", "5"], tmp, {}, log, 0.05))
            original = Path("routing-used.json")
            asset = Path("routed-7-1.glb")
            asset.write_bytes(b"revised")
            candidate = dict(asset=asset.name, sha256=digest(asset))
            Path("graph.json").write_text(json.dumps({"7": dict(route="trellis", candidates={"7-1": candidate})}))
            original.write_text(json.dumps({"7": dict(candidate, meshes=["chair"])}))
            revised = Path("candidate.glb")
            self.assertIn("unverified", replay_audit.adoption(revised))
            original.rename("routing-final.json")
            with patch("replay_audit.glb_parts", return_value=(dict(nodes=[dict(name="chair", mesh=0)]), b"")):
                self.assertEqual(replay_audit.adoption(revised)["objects"]["7"]["declared"], asset.name)
                import sys
                from types import SimpleNamespace
                with patch.object(sys, "path", [str(Path(routing.__file__).parent / "fit"), *sys.path]):
                    import v9_arm
                original.write_text('{"7": {"asset": null}}')
                route = dict(candidate, meshes=["chair"], source_to_world=np.eye(4).tolist())
                Path("routing-final.json").write_text(json.dumps({"7": route}))
                quality = Path("scene.glb")
                quality.write_bytes(b"selected")
                mesh = SimpleNamespace(v=np.eye(3), f=np.array([[0, 1, 2]]))
                with patch.object(v9_arm, "Scene", return_value=SimpleNamespace(meshes={"chair": mesh})):
                    trace = v9_arm.trace_adoption(quality, revised, {})
                self.assertTrue(trace["objects"]["7"]["geometry"]["verified"])
                asset.write_bytes(b"changed")
                self.assertEqual(replay_audit.adoption(revised)["objects"]["7"], "unverified asset")
                Path("routing-final.json").write_text("[]")
                trace = v9_arm.trace_adoption(quality, revised, {})
                self.assertIn("unverified", trace)
                self.assertEqual(trace["selected"], digest(quality))
                Path("routing-final.json").write_text('{"7":{"meshes":[[]]}}')
                self.assertEqual(replay_audit.adoption(revised)["objects"]["7"], "unverified node names")

    def test_candidate_alignment_uses_depth_and_landscape_camera(self):
        mask = np.zeros((192, 256), dtype=bool)
        mask[86:107, 118:139] = True
        matrix = np.array([[100, 0, -128, 0], [0, -100, -96, 0], [0, 0, -1, 0]])
        observations = [(4, matrix, mask, np.ones_like(mask, dtype=float))]
        # The calibrated camera looks along +Y in the Blender frame.
        points = np.array([[x, 1, z] for x in (-0.1, 0.1) for z in (-0.1, 0.1)])
        match = candidates.score(points, observations)
        self.assertAlmostEqual(match, 1.48)
        self.assertLess(candidates.score(points + [0, 0.3, 0], observations), match)
        self.assertEqual(candidates.score(points - [0, 2, 0], observations), 0)

    def test_two_candidates_from_separate_views_reach_editor(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            Path("run/scan").mkdir(parents=True)
            Path("raw").mkdir()
            Path("split.json").write_text('{"model_frames":[1,2]}')
            work = Path("editor")
            work.mkdir()
            np.savez(work / "points.npz", **{"7": np.zeros((5, 3))})
            obj = dict(name="item", masks={str(i): dict(area=48, usable=True, fit=1) for i in (1, 2)})
            for i in (1, 2):
                Image.new("RGB", (8, 6), "red").save(f"raw/frame_{i:05}.jpg")
                Image.new("L", (6, 8), 255).save(f"run/scan/7-{i}.png")
            data = (dict(trellis=[7]), {"7": obj}, {"7": dict(route="trellis")})
            with patch("routing.plan_room", return_value=data), patch("routing.generate"), \
                    patch("candidates.observations", return_value=[]), \
                    patch("routing.attach_mesh", side_effect=lambda w, m, k, n: n.update(asset=k)), \
                    patch("candidates.rank_mesh", side_effect=[dict(score=0.3), dict(score=0.7)]):
                routing.route(work)
            node = json.loads((work / "graph.json").read_text())["7"]
            self.assertEqual(node["asset"], "7-1")
            self.assertEqual({c["frame"] for c in node["candidates"].values()}, {1, 2})

    def test_audit_isolated_from_sealed_receipts_and_uses_rebuilt_groups(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            Path("raw").mkdir()
            Path("split.json").write_text("{}")
            original = Path("jobs/room")
            original.mkdir(parents=True)
            (original / "receipt.json").write_text("{}")
            mesh = Path("jobs/rebuild/work/scene.glb")
            mesh.parent.mkdir(parents=True)
            mesh.write_bytes(b"rebuilt")
            mesh.with_name("groups.json").write_text('[{"root":"chair"}]')
            with patch("replay_audit.readback") as readback:
                readback.side_effect = lambda role: json.loads(Path("jobs/room/work/groups.json").read_text())
                report, _ = replay_audit.reopen(mesh, "rebuilt")
            self.assertEqual(report, [dict(root="chair")])
            self.assertEqual(list(Path("jobs").glob("*/receipt.json")), [original / "receipt.json"])
            source = original / "candidate.glb"
            source.write_bytes(b"candidate")
            replay_audit.audit(source, mesh)
            report = json.loads(Path("replay-audit.json").read_text())
            self.assertIn("groups.json", report["unverified"])
            self.assertNotIn("same_movement", report)


class SixRoomControl(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        guard = json.loads((root / "amendments/lr6/lr6.guard").read_text())
        self.rooms = [job.removeprefix("lr-") for job in guard["allowed"]]
        rooms = self.rooms.copy()
        rooms.insert(5, "replica-office3")
        jobs = [dict(room=room, key=room + "-vanilla") for room in rooms]
        self.original = dict(plan=dict(jobs=jobs, pairs={room: {} for room in rooms}))

    def test_selects_honka_after_office3_and_never_dispatches_the_seventh(self):
        record = vanilla_six.restrict(self.original)
        self.assertEqual(list(record["plan"]["pairs"]), self.rooms)
        self.assertEqual(len(self.original["plan"]["jobs"]), 7)
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            formal = Path("formal")
            formal.mkdir()
            for name in ("queue.lock", "measurement.lock"):
                (formal / name).touch()
            path = Path("registration.json")
            path.write_text(json.dumps(record))
            with patch("batch.check_budget"), patch("batch.run_one") as dispatch:
                run = vanilla_six.vanilla.run
                with (formal / "measurement.lock").open() as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    with self.assertRaises(BlockingIOError):
                        run(formal, Path("."), record, digest(path), Path("budget"))
                with self.assertRaises(ValueError):
                    run(formal, Path("."), record, vanilla_six.PARENT, Path("budget"))
                dispatch.assert_not_called()
                run(formal, Path("."), record, digest(path), Path("budget"))
                self.assertEqual([call.args[0]["room"] for call in dispatch.call_args_list], self.rooms)

    def test_rejects_duplicate_or_missing_controls(self):
        jobs = self.original["plan"]["jobs"]
        jobs.append(jobs[0])
        with self.assertRaises(ValueError):
            vanilla_six.restrict(self.original)
        del jobs[-2:]
        with self.assertRaises(ValueError):
            vanilla_six.restrict(self.original)


def fixture(arm, suffix, registration):
    root = Path(paired.__file__).parent
    files = ("candidate-inputs.json", "evaluation.json", "paired.py", "study_report.py")
    attempts, outcomes, pairs = {}, {}, {}
    for room in vanilla_pairs.registered_rooms()["rooms"]:
        job = f"{room}-{suffix}"
        pairs[room] = {arm: dict(job=job, endpoint="initial")}
        roles = {
            "room": dict(
                responses=2, fresh_input=10, cached_input=50, output=2, model_equivalent_usd=0.00018
            )
        }
        if arm == "release":
            roles["survey"] = dict(
                responses=1, fresh_input=5, cached_input=0, output=1, model_equivalent_usd=0.00008
            )
        model = sum(r["model_equivalent_usd"] for r in roles.values())
        costs = dict(seconds=3600, cost=model + 2.24208, meter_complete=True)
        attempts[job] = dict(
            **costs, roles=roles, model_equivalent_usd=model, instance_estimate_usd=2.24208
        )
        outcomes[job] = dict(
            **costs,
            room=room,
            source=job,
            condition="clean",
            scored=True,
            published=True,
            qualified=True,
            depth_fraction=0.8,
        )
    return dict(
        registration=registration,
        arms=dict(pairs=pairs),
        attempts=attempts,
        outcomes=outcomes,
        analysis_files={name: digest(root / name) for name in files},
    )


class VanillaPairs(unittest.TestCase):
    def test_collector_preserves_source_measurements_on_both_arms(self):
        result = dict(
            sha256="glb", mesh_nodes=2, independently_moved=1, surface=dict(chamfer_mm=50, f1=0.7),
            held=dict(ssim_y=dict(mean=0.65, scored=20), within_50mm=dict(mean=0.5)),
            lpips=dict(mean=0.3), pixel_coverage=0.8, frames=list(range(20)),
        )
        qc = dict(held=20, held_over_10pct=20)
        for suffix in ("release", "vanilla"):
            task = dict(key="fixture-" + suffix)
            link = dict(selection={"candidate": "initial"}, measurement="frozen")
            with patch.object(initial_rows, "read", return_value=link), patch.object(
                initial_rows, "freeze_metrics"
            ) as freeze:
                freeze.return_value = "packet", None, dict(result, laser={"visible_surface": {"f1": 0.61}})
                laser = initial_rows.measurement(task, qc)
                self.assertAlmostEqual(laser["laser_f1"], 0.61)
                self.assertFalse(laser["qualified"])
                boxes = {
                    "observed": 4, "still_observable": 4,
                    "0.25": {"all": {"recall": 0.4}, "observed": {"recall": 0.5, "excess_overlaps": 2}},
                    "0.5": {"observed": {"recall": 0.25}},
                }
                freeze.return_value = "packet", None, dict(result, boxes=boxes)
                arkit = initial_rows.measurement(task, qc)
                self.assertEqual(arkit["observable_clean"], 4)
                self.assertAlmostEqual(arkit["observable_arkit_iou50_recall"], 0.25)
                self.assertNotIn("laser_f1", arkit)

    def test_initial_selection_excludes_deferred_rooms_and_supplemental_fits(self):
        cohort = vanilla_pairs.registered_rooms()["rooms"]
        for registration, arm, suffix, count in (
            (vanilla_pairs.PRIMARY, "release", "release", 12),
            (vanilla_pairs.SIX_CONTROL, "external", "vanilla", 6),
        ):
            pairs = fixture(arm, suffix, registration)["arms"]["pairs"]
            jobs = [
                dict(key=pair[arm]["job"], room=room, condition="clean", split=cohort[room]["split"])
                for room, pair in pairs.items()
            ]
            plan = dict(pairs=pairs, jobs=jobs)
            selected = [task["room"] for _, task in initial_rows.selected_jobs(registration, plan, cohort)]
            self.assertEqual(len(selected), count)
            self.assertNotIn("mushroom-coffee_room", selected)
            self.assertIn("mushroom-honka", selected)
            pairs["mushroom-honka"][arm]["endpoint"] = "recovered"
            with self.assertRaises(ValueError):
                list(initial_rows.selected_jobs(registration, plan, cohort))

    def test_unscored_failure_is_distinct_from_an_unmeasured_delivery(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            Path("job").mkdir()
            with self.assertRaises(FileNotFoundError):
                initial_rows.measurement(dict(key="job"), {})
            Path("job/failure.json").write_text(json.dumps(dict(reason="replay")))
            row = initial_rows.measurement(dict(key="job"), {})
            self.assertFalse(row["scored"])
            self.assertEqual(row["failure"], "replay")
            self.assertNotIn("depth_fraction", row)

    def test_group_failure_keeps_verified_views_but_no_publication_or_missing_scores(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            job = Path("fixture-vanilla")
            folder = job / "run/results/aligned"
            folder.mkdir(parents=True)
            model = job / "jobs/aligned/work/scene.glb"
            groups = job / "jobs/room/work/groups.json"
            for f in (model, groups):
                f.parent.mkdir(parents=True)
                f.write_bytes(b"frozen")
            (job / "split.json").write_text(json.dumps(dict(review_frames=list(range(20)))))
            inputs = dict(split=digest(job / "split.json"), model=digest(model), groups=digest(groups))
            frames = {str(i): dict(held_out=True, valid=10, hits=9) for i in range(20)}
            held = dict(within_50mm=dict(mean=0.74), ssim_y=dict(mean=0.48, scored=20))
            (folder / "metrics.json").write_text(json.dumps(dict(frames=frames, held=held)))
            status = dict(sha=digest(model), objects={"mesh": {"carried": []}}, families=[{"moved": False}])
            (folder / "verified.json").write_text(json.dumps(status))
            files = {p.name: digest(p) for p in folder.iterdir()}
            (folder / "evidence.json").write_text(json.dumps(dict(inputs=inputs, files=files)))
            failure = dict(reason="motion", evidence=digest(folder / "evidence.json"))
            (job / "failure.json").write_text(json.dumps(failure))
            task = dict(key=job.name, split=inputs["split"])
            row = initial_rows.measurement(task, dict(held=20, held_over_10pct=20))
            self.assertTrue(row["scored"])
            self.assertFalse(row["published"])
            self.assertTrue(row["qualified"])
            self.assertEqual((row["families_moved"], row["families"]), (0, 1))
            self.assertEqual((row["depth_fraction"], row["pixel_coverage"]), (0.74, 0.9))
            self.assertNotIn("lpips_increase", row)
            (folder / "metrics.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Unverified"):
                initial_rows.measurement(task, {})

    def test_six_pairs_keep_both_original_release_failures(self):
        release = fixture("release", "release", vanilla_pairs.PRIMARY)
        control = fixture("external", "vanilla", vanilla_pairs.SIX_CONTROL)
        all_rooms = release["arms"]["pairs"]
        primary = sorted(all_rooms, key=vanilla_pairs.order_key)[:12]
        release["arms"]["pairs"] = {key: all_rooms[key] for key in primary}
        control["arms"]["pairs"] = {key: control["arms"]["pairs"][key] for key in vanilla_six.ROOMS}
        for room in ("replica-room1", "mushroom-honka"):
            release["outcomes"][room + "-release"].update(
                scored=False, published=False, qualified=False, depth_fraction=None
            )
        failed = "arkit-45663149-vanilla"
        control["attempts"][failed]["meter_complete"] = False
        control["outcomes"][failed].update(
            scored=True, published=False, qualified=False, meter_complete=False, depth_fraction=0.64
        )
        result = vanilla_pairs.compare(release, control, vanilla_pairs.SIX_CONTROL)
        self.assertEqual(result["scope"]["original"], 24)
        self.assertEqual(len(result["scope"]["release_rooms"]), 12)
        self.assertEqual(result["comparison"]["rooms"], 6)
        self.assertEqual(result["comparison"]["jointly_scorable"]["n"], 4)
        self.assertEqual(result["comparison"]["methods"]["external"]["published"], 5)
        delta = result["room_pairs"]["arkit-45663149"]["release_minus_vanilla"]
        self.assertAlmostEqual(delta["depth_fraction"], 0.16)
        self.assertIsNone(delta["cost"])
        self.assertIsNone(result["numerical_requirements"])
        pairs = control["arms"]["pairs"]
        pairs["replica-office3"] = pairs.pop("mushroom-honka")
        with self.assertRaisesRegex(ValueError, "all 6"):
            vanilla_pairs.compare(release, control, vanilla_pairs.SIX_CONTROL)

    def test_partial_failure_stays_in_denominator_and_withholds_savings(self):
        release = fixture("release", "release", vanilla_pairs.PRIMARY)
        control = fixture("external", "vanilla", "control")
        room, other = list(release["arms"]["pairs"])[:2]
        job = room + "-release"
        release["attempts"][job]["meter_complete"] = False
        release["outcomes"][job].update(
            meter_complete=False,
            scored=False,
            published=False,
            qualified=False,
            depth_fraction=None,
        )
        report = vanilla_pairs.compare(release, control, "control")
        summary = report["comparison"]
        self.assertEqual(summary["rooms"], 24)
        self.assertEqual(summary["jointly_scorable"]["n"], 23)
        self.assertEqual(len(report["scaling"]), 48)
        self.assertIsNone(summary["cost_per_qualified_reduction"])
        failed = report["room_pairs"][room]
        self.assertEqual(failed["release"]["observed_usage"]["responses"], 3)
        for field in ("fresh_input", "model_equivalent_usd", "cost", "depth_fraction"):
            self.assertIsNone(failed["release_minus_vanilla"][field])
        change = report["room_pairs"][other]["release_minus_vanilla"]
        self.assertEqual(change["fresh_input"], 5)
        self.assertEqual(change["cached_input"], 0)
        self.assertAlmostEqual(change["model_equivalent_usd"], 0.00008)

    def test_role_leak_and_incorrect_cache_pricing_are_rejected(self):
        table = fixture("release", "release", vanilla_pairs.PRIMARY)
        item = next(iter(table["attempts"].values()))
        with self.assertRaisesRegex(ValueError, "roles"):
            vanilla_pairs.observed_usage(item, "external", True)
        item["roles"]["room"]["cached_input"] += 1
        with self.assertRaisesRegex(ValueError, "accounting"):
            vanilla_pairs.observed_usage(item, "release", True)
