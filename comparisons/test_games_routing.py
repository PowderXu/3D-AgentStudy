"""Exercise both patched GAMES transports with intercepted CLI calls and no account data."""

import asyncio
from dataclasses import replace
import fcntl
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from agent_config import adapt
import games_preflight

MODEL = "gpt-6.3-astra"
LAUNCHER = Path(__file__).resolve().parents[1] / "benchmark/external/codex"
RECOVERY_PATCH = Path(__file__).with_name("games_recovery.diff")
SUBSCRIPTION_PATCH = Path(__file__).with_name("games_subscription.diff")


class OfflineMounts(unittest.TestCase):
    @unittest.skipUnless(find_spec("batch"), "Add the frozen benchmark to PYTHONPATH")
    def test_rebuild_rejects_replaced_model_and_receipt(self):
        import games_rebuild as g
        from checkpoint import atomic_json, digest

        job = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source = job / ".background-work/checkpoint.py"
        source.parent.mkdir()
        source.write_text("edit")
        glb = job / "work/results" / g.CAPTURE / "offline.glb"
        glb.parent.mkdir(parents=True)
        evidence = glb.with_suffix(".json")
        def record(content):
            glb.write_bytes(content)
            atomic_json(evidence, dict(sha256=digest(glb), recipe=digest(source),
                                       source=glb.name, verifier=g.VERIFIER))
        record(b"initial")
        atomic_json(job / "dispatch.json", {})
        atomic_json(job / "exit.json", dict(exit=0, dispatch=digest(job / "dispatch.json"),
                                           offline=digest(evidence)))
        self.assertEqual(g.verified_result(job, job)["sha256"], digest(glb))
        record(b"changed")
        with self.assertRaisesRegex(ValueError, "Unverified"):
            g.verified_result(job, job)

    @unittest.skipUnless(find_spec("batch"), "Add the frozen benchmark to PYTHONPATH")
    def test_background_rebuild_only_accepts_the_validated_source(self):
        import games_rebuild
        from checkpoint import atomic_json, digest, file_index

        scene = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        work = scene / ".background-work"
        (work / "room").mkdir(parents=True)
        source = work / "room/Room.py"
        source.write_text("signed")
        saved = work / "checkpoint.py"
        saved.write_text("changed")
        for name in ("baseline.json", "baseline-geometry.json", "background_rounds.json"):
            atomic_json(work / name, {})
        atomic_json(work / "background_validation.json", {"pass": True, "source_sha256": digest(source)})
        def pin():
            files = file_index(scene, work.rglob("*"))
            return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        with patch.object(games_rebuild, "EDIT", pin()), self.assertRaisesRegex(ValueError, "signed"):
            games_rebuild.signed_edit(scene)
        saved.write_text("signed")
        with patch.object(games_rebuild, "EDIT", pin()):
            (work / "preview.glb").write_bytes(b"unverified")
            self.assertEqual(len(games_rebuild.signed_edit(scene)), 6)
            source.write_text("changed")
            with self.assertRaisesRegex(ValueError, "Changed"):
                games_rebuild.signed_edit(scene)

    @unittest.skipUnless(os.getenv("GAMES_SOURCE"), "Set GAMES_SOURCE to unmodified GAMES 384c299b")
    @unittest.skipUnless(RECOVERY_PATCH.is_file(), "Requires the separate GAMES recovery patch")
    @unittest.skipUnless(find_spec("batch"), "Add the frozen benchmark to PYTHONPATH")
    def test_recovery_receipt_binds_the_adapter_and_original_dispatch(self):
        import games_delivery
        import games_run
        from checkpoint import atomic_json, digest

        study = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = games_preflight.GRAPH_PATH
        src = study / "comparisons/games-build-384c299b/adapted" / path
        src.parent.mkdir(parents=True)
        shutil.copyfile(Path(os.environ["GAMES_SOURCE"]) / path, src)
        job = study / "trial"
        workspace = job / "results/capture-05"
        manifest = workspace / "scene_parsing/manifest.json"
        manifest.parent.mkdir(parents=True)
        atomic_json(manifest, dict(sources={"code/scene_parsing/build_scene_graph.py": digest(src)},
                                   products={"room.json": "unchanged"}, error="unresolved"))
        original = digest(manifest)
        games_run.prepare_parser(study, job, workspace.name)
        state = json.loads(manifest.read_text())
        self.assertEqual(state["recovery"]["original_manifest"], original)
        self.assertEqual(state["products"], {"room.json": "unchanged"})
        atomic_json(job / "dispatch.json", dict(capture=workspace.name, upstream="input",
                    repair_parsing="snapshot", graph=games_preflight.RECOVERY_GRAPH, patch="delta"))
        atomic_json(job / "exit.json", dict(exit=0, dispatch=digest(job / "dispatch.json")))
        (job / "work").mkdir()
        (job / "results").rename(job / "work/results")
        workspace = job / "work/results/capture-05"
        record = games_delivery.production(workspace, "input", 0)
        self.assertEqual(record["recovery"]["checkpoint"], "snapshot")
        (job / "adapter" / path).write_text("changed")
        with self.assertRaisesRegex(ValueError, "adapter"):
            games_delivery.production(workspace, "input", 0)

    @unittest.skipUnless(find_spec("batch"), "Add the frozen benchmark to PYTHONPATH")
    def test_background_resumes_initialized_scene_without_agent_scratch(self):
        import games_run
        from checkpoint import atomic_json, digest, file_index

        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        job = root / "capture-03"
        scene = job / "work/results" / job.name
        seed = scene / "scene_initialization"
        work = scene / ".background-work"
        parsed = scene / "scene_parsing/manifest.json"
        for folder in (seed, work, parsed.parent):
            folder.mkdir(parents=True)
        atomic_json(job / "dispatch.json", dict(capture=job.name, upstream="pi3x"))
        atomic_json(job / "exit.json", dict(exit=1, dispatch=digest(job / "dispatch.json")))
        atomic_json(job / "usage.json", dict(responses=202))
        atomic_json(job / "elapsed.json", dict(seconds=7501.1))
        project = scene / "manifest.json"
        atomic_json(project, dict(scene_id=job.name, stages={"scene_initialization": {
            "manifest": "scene_initialization/manifest.json", "status": "complete"}}))
        atomic_json(parsed, dict(scene_id=job.name, status="complete"))
        glb = seed / "room.glb"
        glb.write_bytes(b"original")
        (seed / "room").mkdir()
        (seed / "room/Room.py").write_text("source")
        (seed / "room.blend").write_bytes(b"authoring")
        atomic_json(seed / "manifest.json", dict(scene_id=job.name, status="complete",
                    source_sha256=digest(parsed), products_sha256=file_index(seed, seed.rglob("*"))))
        atomic_json(work / "job.json", dict(source_sha256=digest(seed / "manifest.json")))
        index = file_index(job, job.rglob("*"))
        pin = hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()
        (work / "scratch").symlink_to("/input")
        (work / "checkpoint.py").write_text("unverified")
        saved, files, seconds = games_run.background_checkpoint(job, "pi3x", pin)
        self.assertEqual(seconds, 7500)
        copy = root / "copy"
        games_run.copy_checkpoint(saved, files, copy)
        self.assertEqual(list((copy / ".background-work").iterdir()), [copy / ".background-work/job.json"])
        self.assertEqual((copy / "scene_initialization/room.glb").read_bytes(), b"original")
        stages = games_preflight.room_stages(copy)
        self.assertEqual(stages[0], ["scene_refinement", "--refine", "background", "--resume"])
        self.assertEqual([s[-1] for s in stages[1:]], ["objects", "completion", "contacts", "appearance"])
        glb.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            games_run.background_checkpoint(job, "pi3x", pin)
        glb.write_bytes(b"original")
        project.unlink()
        del index[str(project.relative_to(job))]
        partial_pin = hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, "project manifest"):
            games_run.background_checkpoint(job, "pi3x", partial_pin)
        atomic_json(work / "completed_edit.json", {})
        with self.assertRaisesRegex(ValueError, "later"):
            games_run.background_checkpoint(job, "pi3x", pin)

    @unittest.skipUnless(find_spec("batch"), "Add the frozen benchmark to PYTHONPATH")
    def test_only_reopen_explicit_relation_conflicts_within_remaining_time(self):
        import games_run
        from checkpoint import atomic_json, digest, file_index

        study = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        job = study / "comparisons/trio-games/capture-05"
        parsing = job / "work/results" / job.name / "scene_parsing"
        parsing.mkdir(parents=True)
        atomic_json(job / "dispatch.json", dict(capture=job.name, upstream="pi3x"))
        atomic_json(job / "exit.json", dict(exit=1, dispatch=digest(job / "dispatch.json")))
        atomic_json(job / "usage.json", dict(responses=55))
        atomic_json(job / "elapsed.json", dict(seconds=1118.2))
        manifest = parsing / "manifest.json"
        state = dict(scene_id=job.name, status="failed", repeat_relation_review=True)
        atomic_json(manifest, state)

        def pin():
            index = file_index(job, job.rglob("*"))
            return hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()

        original = pin()
        scene, files, remaining = games_run.relation_checkpoint(job, "pi3x", original)
        self.assertEqual((scene, remaining), (parsing.parent, 6381))
        self.assertEqual(files, {"scene_parsing/manifest.json": digest(manifest)})
        atomic_json(parsing / "reviews.json", {})
        with (patch.object(games_run, "inputs", return_value=[]), patch.object(games_run, "reader"),
              self.assertRaisesRegex(ValueError, "changed")):
            games_run.run(study, job.name, "pi3x", False, original)
        atomic_json(manifest, dict(state, repeat_relation_review=False))
        with self.assertRaisesRegex(ValueError, "relation"):
            games_run.relation_checkpoint(job, "pi3x", pin())
        atomic_json(manifest, state)
        atomic_json(job / "elapsed.json", dict(seconds=7499.9))
        with self.assertRaisesRegex(ValueError, "remaining"):
            games_run.relation_checkpoint(job, "pi3x", pin())

    @unittest.skipUnless(find_spec("batch"), "Add the frozen benchmark to PYTHONPATH")
    def test_external_dispatch_respects_sibling_measurement_and_preserves_failure(self):
        import room_worker

        study = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for rel in ("formal", "comparisons/vanilla-7beff4ab/paired-six", "trio-04/runs", "trio-05b/runs"):
            folder = study / rel
            folder.mkdir(parents=True)
            for name in ("queue.lock", "measurement.lock"):
                (folder / name).touch()
        job = study / "job"
        with (folder / "measurement.lock").open() as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError), room_worker.measured(study, job, {}):
                self.fail("Dispatched while a sibling was scoring")
        self.assertFalse(job.exists())
        with (patch.object(room_worker.batch, "resources"), patch.object(room_worker.time, "time", return_value=123),
              patch.object(room_worker.batch, "check_budget", return_value="valid"),
              patch.object(subprocess, "run", return_value=SimpleNamespace(returncode=1)),
              patch.object(subprocess, "Popen") as sampler):
            with self.assertRaisesRegex(RuntimeError, "failed"), room_worker.measured(study, job, {}):
                raise RuntimeError("failed")
            sampler.return_value.wait.assert_called_once()
            self.assertTrue((job / "elapsed.json").is_file())
            with self.assertRaises(FileExistsError), room_worker.measured(study, job, {}):
                self.fail("Repeated dispatch")

    @unittest.skipUnless(find_spec("batch"), "Add the frozen benchmark to PYTHONPATH")
    def test_whole_room_requires_locks_and_cannot_repeat_a_dispatch(self):
        import games_run
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        name = "capture-05"
        with self.assertRaisesRegex(ValueError, "both study locks"):
            games_preflight.launch(games_preflight.STUDY, root, login=False, capture=name)
        with self.assertRaisesRegex(ValueError, "without login"):
            games_preflight.launch(games_preflight.STUDY, root, login=True, capture="capture-01",
                                   remaining=1819, offline_rebuild=True)
        with self.assertRaisesRegex(ValueError, "Unregistered"):
            games_run.inputs(root, "capture-02", "hash")
        with (patch.object(games_run.pi3x_run, "camera_receipt", return_value="camera"),
              patch.object(games_run.pi3x_run, "verify_inference", side_effect=ValueError("changed")) as verify):
            with self.assertRaisesRegex(ValueError, "changed"):
                games_run.inputs(root, name, "independent")
            self.assertEqual(verify.call_args.args[-1], "independent")
        with (patch.object(games_run, "inputs", return_value=["verified"]),
              patch.object(games_run, "reader") as reader,
              patch.object(games_preflight, "launch") as launch):
            games_run.run(root, name, "hash", False)
            reader.assert_called_once_with(root, "games_readback.py", ["verified"])
            (root / "comparisons/trio-games" / name).mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                games_run.run(root, name, "hash", True)
            launch.assert_not_called()

    @unittest.skipUnless(find_spec("batch"), "Add the frozen benchmark to PYTHONPATH")
    def test_native_setup_respects_both_locks_budget_and_driver_failure(self):
        import batch

        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        formal = root / "formal"
        formal.mkdir()
        ledger = root / "ledgers/verified-current.json"
        marker = root / "comparisons/games-build-384c299b/adapted/.envs/games/.games-native-ready"
        marker.parent.mkdir(parents=True)
        queue, measure = formal / "queue.lock", formal / "measurement.lock"
        queue.touch()
        measure.touch()
        with (
            patch.object(batch, "check_budget", return_value="today") as budget,
            patch.object(batch, "resources") as devices,
            patch.object(games_preflight, "launch") as launch,
        ):
            for path in (queue, measure):
                with path.open("r") as held, self.assertRaises(BlockingIOError):
                    fcntl.flock(held, fcntl.LOCK_EX)
                    games_preflight.check_native(root, ledger)
            devices.assert_not_called()
            launch.assert_not_called()
            launch.side_effect = RuntimeError("CUDA")
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                games_preflight.check_native(root, ledger)
            self.assertFalse(marker.exists())
            launch.side_effect = None
            budget.side_effect = ["today", "tomorrow"]
            with self.assertRaisesRegex(ValueError, "Ledger changed"):
                games_preflight.check_native(root, ledger)
            self.assertFalse(marker.exists())
            budget.side_effect = None
            games_preflight.check_native(root, ledger)
            self.assertFalse(launch.call_args.kwargs["login"])
            self.assertTrue(marker.is_file())
            with self.assertRaisesRegex(ValueError, "Preserve"):
                games_preflight.check_native(root, ledger)

    def test_readonly_file_mounts_refuse_links_and_writable_sources(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        frame = root / "training.png"
        frame.write_bytes(b"rgb")
        with self.assertRaisesRegex(ValueError, "Writable mount"):
            games_preflight.readonly_files(root)
        with patch("os.statvfs", return_value=SimpleNamespace(f_flag=os.ST_RDONLY)):
            self.assertEqual(games_preflight.readonly_files(root), {"training.png": 3})
            (root / "other.png").symlink_to(frame)
            with self.assertRaisesRegex(ValueError, "Unexpected input"):
                games_preflight.readonly_files(root)

    def test_reused_weight_must_resolve_in_registered_roots(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        base = root / "comparisons/external-models/games-384c299b"
        weights = base / "model_cpt/test"
        weights.mkdir(parents=True)
        outside = root / "unregistered"
        outside.write_bytes(b"a")
        (weights / "weight").symlink_to(outside)
        manifest = base / "weights.json"
        manifest.write_text(json.dumps([dict(directory="test", files=[dict(path="weight", bytes=1)])]))
        with patch.object(games_preflight, "WEIGHTS", hashlib.sha256(manifest.read_bytes()).hexdigest()):
            with self.assertRaisesRegex(ValueError, "Unregistered weight location"):
                games_preflight.weight_mounts(root)


@unittest.skipUnless(find_spec("budget"), "Add the frozen runner to PYTHONPATH")
class RolloutAudit(unittest.TestCase):
    def setUp(self):
        from rollout_audit import audit

        self.account = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.audit = lambda: audit(self.account)
        self.starts = self.account / "starts"
        self.starts.write_text("exec\n")
        folder = self.account / "sessions"
        folder.mkdir()
        self.log = folder / "rollout-test.jsonl"
        usage = dict(input_tokens=100, cached_input_tokens=80, output_tokens=3)
        self.rows = [
            ("session_meta", dict(id="a")),
            ("event_msg", dict(type="task_started")),
            ("turn_context", dict(model=MODEL, effort="high")),
            ("token_usage_record", dict(response_id="r", model=MODEL, usage=usage)),
            ("event_msg", dict(type="token_count", info=dict(total_token_usage=usage))),
            ("event_msg", dict(type="task_complete")),
        ]

    def write(self, path, rows):
        path.write_text("".join(json.dumps(dict(type=t, payload=p)) + "\n" for t, p in rows))

    def test_app_server_counts_turns_and_rejects_missing_receipts(self):
        from rollout_audit import audit

        second = self.rows[1:].copy()
        second[2] = ("token_usage_record", dict(second[2][1], response_id="second"))
        total = dict(input_tokens=200, cached_input_tokens=160, output_tokens=6)
        second[3] = ("event_msg", dict(type="token_count", info=dict(total_token_usage=total)))
        self.write(self.log, self.rows + second)
        self.assertFalse(audit(self.account, per_turn=True)[1]["reconciled"])
        self.starts.write_text("exec\nexec\n")
        self.assertTrue(audit(self.account, per_turn=True)[1]["reconciled"])
        self.assertFalse(self.audit()[1]["reconciled"])
        self.write(self.log, self.rows + self.rows[1:])
        self.assertFalse(audit(self.account, per_turn=True)[1]["reconciled"])

    def test_cutoff_after_receipt_keeps_observed_spend(self):
        final = dict(input_tokens=138566, cached_input_tokens=134605, output_tokens=252)
        extra = ("token_usage_record", dict(model=MODEL, response_id="last", usage=final))
        self.write(self.log, [*self.rows[:-1], extra, extra])
        with self.log.open("ab") as stream:
            stream.write(b'{"type":')
        receipts, report = self.audit()
        self.assertFalse(report["reconciled"])
        self.assertEqual(len(receipts), 2)
        self.assertEqual(report["gaps"][0]["last_total"]["input_tokens"], 100)
        self.assertEqual(report["fresh_input"], 3981)
        self.assertAlmostEqual(report["observed_model_equivalent_usd"], 0.09561 + 0.000312)
        gap = report["gaps"][0]
        self.assertEqual(gap["log_sha256"], hashlib.sha256(self.log.read_bytes()).hexdigest())
        self.assertEqual(gap["issues"], ["unterminated_line", "incomplete_turn", "total_mismatch"])

    def test_complete_receipt_without_final_newline_is_counted(self):
        self.write(self.log, self.rows[:4])
        self.log.write_bytes(self.log.read_bytes().rstrip(b"\n"))
        receipts, report = self.audit()
        self.assertEqual(set(receipts), {"r"})
        self.assertEqual(report["fresh_input"], 20)
        self.assertFalse(report["reconciled"])
        self.assertIn("unterminated_line", report["gaps"][0]["issues"])

    def test_missing_launch_log_and_cross_session_reuse(self):
        self.write(self.log, self.rows)
        self.assertTrue(self.audit()[1]["reconciled"])
        self.starts.write_text("exec\nexec\n")
        self.assertFalse(self.audit()[1]["reconciled"])
        self.write(self.log.with_name("rollout-next.jsonl"), [("session_meta", dict(id="b")), *self.rows[1:]])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            self.audit()


@unittest.skipUnless(os.getenv("GAMES_SOURCE"), "Set GAMES_SOURCE to unmodified GAMES 384c299b")
@unittest.skipUnless(RECOVERY_PATCH.is_file() and SUBSCRIPTION_PATCH.is_file(),
                     "Requires the separate GAMES recovery and subscription patches")
class GamesRouting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(os.environ["GAMES_SOURCE"])
        cls.settings = adapt("games", (base / "games.json").read_bytes())
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        for name in ("agent", "utils", "scene_parsing", "scene_initialization", "scene_refinement"):
            shutil.copytree(base / "src" / name, cls.root / "src" / name)
        for diff in (SUBSCRIPTION_PATCH, RECOVERY_PATCH):
            subprocess.run(["git", "apply", diff], cwd=cls.root, check=True)
        games_preflight.checked(cls.root / games_preflight.GRAPH_PATH, games_preflight.RECOVERY_GRAPH)
        shutil.copyfile(Path(__file__).with_name("games_receipts.py"), cls.root / "src/agent/study.py")
        sys.path.insert(0, str(cls.root / "src"))
        cls.addClassCleanup(sys.path.pop, 0)
        from agent import run_codex_session, run_visual_session, study

        for mod in (run_codex_session, run_visual_session):
            if not Path(mod.__file__).is_relative_to(cls.root):
                raise RuntimeError("GAMES package shadowed by another checkout")
        cls.editor = run_codex_session
        cls.visual = run_visual_session
        cls.study = study

    def setUp(self):
        self.account = self.root / str(uuid4())
        self.enterContext(patch.dict(os.environ, {"CODEX_HOME": str(self.account)}, clear=True))
        self.enterContext(patch.object(self.study, "ACCOUNT", self.account))
        self.enterContext(patch("shutil.which", return_value=str(LAUNCHER)))
        self.login = self.enterContext(patch("subprocess.run"))
        self.login.return_value = subprocess.CompletedProcess(
            [], 0, "", "Logged in using ChatGPT\n"
        )
        self.sync = self.enterContext(patch("subprocess.Popen"))
        self.async_launch = self.enterContext(patch("asyncio.create_subprocess_exec"))
        self.sync.return_value.returncode = 0
        self.thread = str(uuid4())
        self.totals = dict(input_tokens=10, cached_input_tokens=5, output_tokens=1)
        self.start = dict(type="thread.started", thread_id=self.thread)
        end = dict(type="turn.completed", usage=self.totals)
        events = "\n".join(map(json.dumps, [self.start, end]))
        self.sync.return_value.communicate.return_value = (events, "")
        self.log = self.account / "sessions/2026/12/20" / f"rollout-test-{self.thread}.jsonl"
        self.log.parent.mkdir(parents=True)
        meta = dict(type="session_meta", payload=dict(id=self.thread))
        response = dict(
            type="token_usage_record",
            payload=dict(model=MODEL, response_id="one", usage=self.totals),
        )
        self.log.write_text("\n".join(map(json.dumps, [meta, response])))
        self.spec = self.editor.SessionSpec("task", self.root, MODEL, "high", 30, 5)

    def assert_command(self, command, sandbox):
        flag = "-m" if "-m" in command else "--model"
        self.assertEqual(command[command.index(flag) + 1], MODEL)
        self.assertEqual(command[command.index("--sandbox") + 1], sandbox)
        self.assertIn('model_reasoning_effort="high"', command)
        # Inspect the final argument vector after the registered launcher adds its controls.
        with (
            patch.dict(os.environ),
            patch.object(sys, "argv", list(command)),
            patch("os.execv") as launch,
            patch.object(Path, "open"),
        ):
            runpy.run_path(str(LAUNCHER))
        final = launch.call_args.args[1]
        for option in (
            'forced_login_method="chatgpt"',
            'model_provider="openai"',
            "--ignore-user-config",
            'web_search="disabled"',
        ):
            self.assertIn(option, final)
        self.assertTrue(any('"/account"="deny"' in value for value in final))

    def test_preflight_matches_patched_transports_and_rejects_shadowing(self):
        package = self.root / "src/agent"
        games_preflight.verify_routes(package)
        with patch.object(self.visual, "__file__", str(self.root / "run_visual_session.py")):
            with self.assertRaisesRegex(ValueError, "Unexpected import"):
                games_preflight.verify_routes(package)

    def test_incomplete_or_wrong_response_is_rejected(self):
        for text in (
            "",
            self.log.read_text().replace(MODEL, "old"),
            self.log.read_text().replace("10,", "11,"),
        ):
            self.log.write_text(text)
            with self.assertRaises(ValueError):
                self.visual.run_codex("codex", MODEL, "frame", "task", self.root, 30)

    def test_image_requires_matching_call_output_in_this_thread(self):
        image = self.account / "generated_images" / self.thread / "test.png"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"fixture")
        call = dict(type="custom_tool_call", call_id="a", input="imagegen()")
        content = [dict(type="input_image"), dict(type="input_text", text=str(image))]
        result = dict(type="custom_tool_call_output", call_id="b", output=content)
        events = [
            self.start,
            dict(type="response_item", payload=call),
            dict(type="agent_message", text=json.dumps({"generated_paths": [str(image)]})),
            dict(type="response_item", payload=result),
        ]
        with self.assertRaisesRegex(ValueError, "matching native"):
            self.study.generated_blobs(events)
        result["call_id"] = "a"
        blobs, _ = self.study.generated_blobs(events)
        self.assertEqual(blobs, [b"fixture"])

    def test_native_completion_requires_the_single_file_in_the_same_thread(self):
        image = self.account / "generated_images" / self.thread / "native.png"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"fixture")
        item = dict(type="image_generation_call", status="completed", saved_path=str(image))
        events = [self.start, dict(type="response_item", payload=item)]
        self.assertEqual(self.study.generated_blobs(events)[0], [b"fixture"])
        item["saved_path"] = str(image.parent.parent / "different" / image.name)
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            self.study.generated_blobs(events)
        item.update(saved_path=str(image), status="failed")
        with self.assertRaisesRegex(ValueError, "matching native"):
            self.study.generated_blobs(events)
        image.with_name("extra.png").write_bytes(b"another")
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.study.generated_blobs(events)

    def test_generation_failure_cannot_be_counted_as_a_deferral(self):
        self.assertEqual(self.study.IMAGE_TYPES, self.visual.IMAGE_TYPES)
        self.assertEqual(self.study.generated_blobs([self.start]), ([], []))
        for call in (
            dict(type="custom_tool_call", call_id="a", input="imagegen()"),
            dict(type="image_generation_call", status="failed"),
        ):
            with self.assertRaisesRegex(ValueError, "no image"):
                self.study.generated_blobs([self.start, dict(type="response_item", payload=call)])

    def test_interrupted_procedural_asset_stays_unverified(self):
        # Only the upstream save helper and category path are needed before geometry checks.
        from utils.store_artifacts import write_json

        dependencies = {
            "games_boxer.scripts.export_pi3_depth_maps": SimpleNamespace(save_json=write_json),
            "games_procedural": SimpleNamespace(category_specs=SimpleNamespace(__file__=__file__)),
        }
        with patch.dict(sys.modules, dependencies):
            from scene_initialization import build_object_assets as assets

        job = self.root / "interrupted"
        entry = dict(category="table", object_type=1)
        settings = SimpleNamespace(
            blender="blender",
            procedural_retries=1,
            procedural_model=MODEL,
            timeout=10,
            usage=None,
            force=False,
        )

        def interrupted(*args, **kwargs):
            (job / "model.glb").write_bytes(b"unverified")
            raise RuntimeError("timeout")

        with (
            patch.object(assets, "build_procedural_prompt", return_value="trial"),
            patch.object(assets, "run_procedural_session", side_effect=interrupted) as run,
            patch.object(assets, "check_procedural_geometry") as check,
        ):
            with self.assertRaisesRegex(RuntimeError, "timeout"):
                assets.build_procedural_model("codex", settings, None, entry, {}, job)
            entry["_reuse_existing"] = True
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                assets.build_procedural_model("codex", settings, None, entry, {}, job)
            run.assert_called_once()
            check.assert_not_called()

    @unittest.skipUnless(find_spec("shapely"), "Requires the GAMES geometry dependency")
    def test_confirmed_parent_does_not_imply_a_known_support_level(self):
        from scene_parsing import build_scene_graph as graph
        from scene_refinement.refine_objects import plan_object_refinement

        shell = dict(walls={}, objects={"1": {}, "4": {}})
        entries = [dict(object_type=i, source_instance_id=int(i)) for i in shell["objects"]]
        flower = dict(child="1", parent="4", relation="supported", reason="visible", source_instance_id=1)
        with patch.object(graph, "infer_point_cloud_parents", return_value={}):
            result = graph.build_scene_graph(shell, scene_id="test", source_entries=entries,
                                             confirmed_relations=[flower])
            nodes = {n["id"]: n for n in result["nodes"]}
            self.assertIsNone(nodes["1"]["parent_id"])
            self.assertEqual(nodes["4"]["children"], [])
            self.assertIsNone(nodes["4"]["parent_id"])
            self.assertEqual({n["id"] for n in result["unresolved"]}, {"1", "4"})
            pending = next(n for n in result["unresolved"] if n["id"] == "1")
            self.assertEqual((pending["confirmed_parent"], pending["relation"]), ("4", "supported"))
            self.assertIsNone(nodes["1"]["level"])
            order = dict(parents=[], children=[], unresolved=["1", "4"])
            self.assertEqual(plan_object_refinement(dict(graph=result, refinement_order=order)), ["1", "4"])
            vase = dict(flower, child="4", parent="1", source_instance_id=4)
            with self.assertRaisesRegex(ValueError, "Cycle"):
                graph.build_scene_graph(shell, scene_id="test", source_entries=entries,
                                        confirmed_relations=[flower, vase])

    @unittest.skipUnless(find_spec("shapely"), "Requires the GAMES geometry dependency")
    def test_door_projection_keeps_dimensions_and_rejects_end_overrun(self):
        from games_door import prepare, project_door
        from scene_parsing.build_scene_graph import read_layout, RoomStructureExtractor

        walls = [(0, 0, 2, 2), (2, 2, 0, 4), (0, 4, -2, 2), (-2, 2, 0, 0)]
        shell = "".join(f"wall_{i}=Wall({x},{y},0,{a},{b},0,3,0)\n"
                        for i, (x, y, a, b) in enumerate(walls))
        source = self.account / "rejected-43.txt"
        layout = self.account / "layout.txt"
        original = shell + "door_0=Door(wall_0,0.95,1.05,1,0.9,2)"
        source.write_text(original)
        with self.assertRaisesRegex(ValueError, "Opening exceeds"):
            RoomStructureExtractor.parse(source)
        result = project_door(source, layout)
        self.assertEqual(source.read_text(), original)
        self.assertEqual(result["inference"]["projected_xy"], [1, 1])
        raw_walls, doors = read_layout(source)
        doors[0]["center"] = [1, 1, 1]
        self.assertEqual(read_layout(layout), (raw_walls, doors))
        source.write_text(shell + "door_0=Door(wall_0,0.05,0.15,1,0.9,2)")
        with self.assertRaisesRegex(ValueError, "Opening exceeds"):
            project_door(source, self.account / "invalid.txt")
        # This test fixture imports the patched graph, unlike the separate CPU reader.
        with self.assertRaisesRegex(ValueError, "original GAMES geometry"):
            prepare(self.account)

    @unittest.skipUnless(find_spec("shapely"), "Requires the GAMES geometry dependency")
    def test_retry_stops_on_first_closed_layout(self):
        from scene_parsing import build_scene_graph as graph

        predictions = []
        def infer(cmd, **kwargs):
            if "--seed" not in cmd:
                return
            predictions.append(cmd[-1])
            output = Path(cmd[cmd.index("--output") + 1])
            walls = [(0, 0, 2, 0), (2, 0, 2, 2), (2, 2, 0, 2), (0, 2, 0, 0)]
            if cmd[-1] == "43":
                walls.append((2, 2, 3, 2))
            output.write_text("".join(f"wall_{i}=Wall({x},{y},0,{a},{b},0,2,0)\n"
                                      for i, (x,y,a,b) in enumerate(walls)))
        with (patch.object(graph, "file_sha256", return_value="ed2e1ca161d9ca51342bdee27e801ff7aac4f6ef4b2585f530b7ba657ed8a827"),
              patch.object(graph, "source_digest", return_value=graph.SOURCE_DIGEST),
              patch.object(graph, "spatiallm_environment", return_value={}),
              patch.object(graph.subprocess, "run", side_effect=infer)):
            room = graph.RoomStructureExtractor().predict(*([self.account] * 5))
        self.assertEqual(predictions, ["43", "44"])
        self.assertEqual(room["inference"]["seed"], 44)
        self.assertTrue((self.account / "rejected-43.txt").is_file())

    def test_pinned_preset_is_accepted_by_native_appearance(self):
        from scene_refinement.refine_scene_appearance import AppearanceRefiner

        job = AppearanceRefiner(self.root, "blender", self.settings["appearance_refinement"])
        self.assertEqual(job.render_settings["render_device"], "CPU")
        preset = json.dumps(self.settings, indent=2, allow_nan=False).encode()
        self.assertEqual(hashlib.sha256(preset).hexdigest(), games_preflight.PRESET)

    def test_model_selection_and_visual_commands(self):
        stages = [stage for stage in self.settings.values() if "model" in stage]
        self.assertEqual(len(stages), 4)
        self.assertTrue(
            all(s["model"] == MODEL and s["reasoning_effort"] == "high" for s in stages)
        )
        for path in (self.root / "src").rglob("*.py"):
            self.assertNotIn("gpt-6-luna", path.read_text())
            self.assertNotIn("gpt-6-astra", path.read_text())
        for enabled in (False, True):
            self.visual.run_codex(
                "codex", MODEL, "frame", "task", self.root, 30, image_generation=enabled
            )
            command = self.sync.call_args.args[0]
            self.assert_command(command, "read-only")
            self.assertEqual(
                command[command.index("image_generation") - 1],
                "--enable" if enabled else "--disable",
            )
        self.visual.run_workspace_session(
            "codex", MODEL, "frame", "task", self.root, 30, self.root, {}
        )
        self.assert_command(self.sync.call_args.args[0], "workspace-write")
        self.assertEqual(self.login.call_count, 3)

    def run_editor(self, spec):
        async def call():
            async for _ in self.editor.CodexHarness().run(spec):
                self.fail("Unexpected model event")

        asyncio.run(call())

    def test_refinement_stops_at_intercepted_launch(self):
        self.async_launch.side_effect = InterruptedError
        with self.assertRaises(InterruptedError):
            self.run_editor(self.spec)
        self.assert_command(self.async_launch.call_args.args, "workspace-write")
        self.login.assert_called_once()

    def test_wrong_model_effort_or_auth_cannot_start(self):
        with self.assertRaises(ValueError):
            self.visual.run_codex("codex", "gpt-6-luna", "frame", "task", self.root, 30)
        with self.assertRaises(ValueError):
            self.run_editor(replace(self.spec, reasoning_effort="medium"))
        with self.assertRaises(RuntimeError):
            self.visual.run_workspace_session(
                "codex",
                MODEL,
                "frame",
                "task",
                self.root,
                30,
                self.root,
                {"OPENAI_API_KEY": "dummy"},
            )
        self.login.assert_not_called()
        self.login.return_value = subprocess.CompletedProcess([], 0, "", "Sign in with ChatGPT\n")
        with self.assertRaises(RuntimeError):
            self.run_editor(self.spec)
        self.sync.assert_not_called()
        self.async_launch.assert_not_called()
