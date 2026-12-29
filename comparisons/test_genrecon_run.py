"""Regression checks with no model, network or GPU calls."""

from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from checkpoint import atomic_json, digest, file_index
from finish import read
import genrecon_run as gr


class GenReconTrial(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.study = Path(temp.name)
        self.formal = self.study / "formal"
        self.formal.mkdir()
        for name in ("queue.lock", "measurement.lock"):
            (self.formal / name).touch()
        self.job = self.study / "comparisons/genrecon-eaf1468/rooms/test"
        self.ledger = self.study / "day.json"
        today = datetime.now(timezone.utc).date().isoformat()
        record = dict(utc_day=today, subscription_only=True, incurred=1, in_flight=2, reserved=60)
        self.ledger.write_text(json.dumps(record) + "\n")
        self.budget = self.study / "current.json"
        self.budget.symlink_to(self.ledger)

    def test_either_formal_lock_blocks_before_preflight(self):
        for name in ("queue.lock", "measurement.lock"):
            with (self.formal / name).open() as stream, patch.object(gr, "preflight") as check:
                fcntl.flock(stream, fcntl.LOCK_EX)
                with self.assertRaises(BlockingIOError):
                    gr.run(self.study, self.budget, True)
                check.assert_not_called()
        self.assertFalse(self.job.parent.exists())

    def test_only_three_matched_inputs_reach_inference(self):
        rooms = gr.registered_rooms()["rooms"]
        self.assertEqual(len(rooms), 24)
        self.use_mock(gr, "preflight", return_value=(dict.fromkeys(rooms), {}, {}))
        self.use_mock(gr, "check_input")
        self.use_mock(gr, "check_inference", return_value=None)
        infer = self.use_mock(gr, "infer")
        gr.run(self.study, self.budget, True)
        self.assertEqual([c.args[0].name for c in infer.call_args_list], list(gr.PAIRED_ROOMS))
        self.assertEqual(list(gr.PAIRED_ROOMS), ["arkit-42444953", "mushroom-honka", "replica-room1"])

    def prepare_room(self):
        self.use_mock(gr, "PAIRED_ROOMS", new=("test",))
        scan = self.study / "inputs/converted/scan"
        scan.mkdir(parents=True)
        Image.fromarray(np.full((192, 256), 1000, np.uint16)).save(scan / "depth_00001.png")
        Image.fromarray(np.full((192, 256), 2, np.uint8)).save(scan / "conf_00001.png")
        split = scan / "input-split.json"
        files = file_index(scan, scan.glob("*.png"))
        atomic_json(split, dict(review_frames=[1], frame_files={"1": files}))
        manifest = digest(split)
        self.root = self.study / "comparisons/projected-rgb-1e0f9dd7/geometry/test"
        data = self.root / "input"
        data.mkdir(parents=True)
        (data / "capture").write_bytes(b"modeling views")
        receipt = self.root / "receipt.json"
        atomic_json(
            receipt,
            dict(
                room="test",
                manifest=manifest,
                files=file_index(data, data.iterdir()),
                conversion_s=2,
                verification_s=1,
            ),
        )
        self.use_mock(
            gr,
            "registered_rooms",
            return_value={"rooms": {"test": dict(location="scan", manifest=manifest)}},
        )
        self.use_mock(gr, "preflight", return_value=({"test": digest(receipt)}, {"seed": 0}, {}))
        self.use_mock(gr.batch, "resources")
        self.use_mock(gr.subprocess, "Popen", side_effect=self.sampler)
        return self.use_mock(gr.subprocess, "run", side_effect=self.process)

    def use_mock(self, module, name, **kwargs):
        mock = patch.object(module, name, **kwargs)
        self.addCleanup(mock.stop)
        return mock.start()

    @staticmethod
    def sampler(args, stdout):
        stdout.write("start, 10, 0\nend, 2000, 88\n")
        return Mock(spec=["terminate", "wait"])

    def process(self, args, **kwargs):
        if args[0] == "/bin/bash":
            out = args[5]
            self.assertEqual(Path(kwargs["stdin"].name), self.formal / "queue.lock")
            self.assertEqual(Path(kwargs["stdout"].name), self.formal / "measurement.lock")
            atomic_json(out / "args.json", {"seed": 0})
            (out / "mesh.ply").write_bytes(b"fixture")
        else:
            evaluation = args[5]
            evaluation.mkdir()
            depth = np.ones((1, 192, 256), np.float32)
            depth[:, :, 128:] = np.inf
            np.savez_compressed(evaluation / "held.npz", frames=[1], depth_m=depth)
            row = dict(valid=49152, hits=24576, within_50mm=0.5, median_hit_mm=0)
            atomic_json(
                evaluation / "mesh-metrics.json",
                dict(
                    held={"1": row},
                    depth=digest(evaluation / "held.npz"),
                    split=digest(args[4]),
                    mesh=digest(args[-1]),
                ),
            )
        return CompletedProcess(args, 0)

    def test_staging_rejects_unregistered_frame_and_stale_budget(self):
        process = self.prepare_room()
        (self.root / "input/held.jpg").touch()
        with self.assertRaisesRegex(ValueError, "Different files"):
            gr.run(self.study, self.budget, True)
        atomic_json(self.ledger, dict(read(self.ledger), utc_day="2000-01-01"))
        with self.assertRaisesRegex(ValueError, "Refresh daily"):
            gr.run(self.study, self.budget, True)
        process.assert_not_called()

    def test_reopen_preserves_ledger_and_rejects_changed_metrics(self):
        process = self.prepare_room()
        gr.run(self.study, self.budget, False)
        process.assert_not_called()
        gr.run(self.study, self.budget, True)
        saved = read(self.job / "verified.json")
        self.assertEqual(saved["sampled_peak_mib"], 2000)
        self.assertEqual(saved["depth_fraction"], 0.5)
        self.assertEqual(saved["coverage"], 0.5)
        self.assertEqual(digest(self.ledger), digest(self.job / "reservation.json"))
        gr.run(self.study, self.budget, True)
        metrics = self.job / "evaluation/mesh-metrics.json"
        scores = read(metrics)
        scores["held"]["1"]["within_50mm"] = 1
        atomic_json(metrics, scores)
        with self.assertRaisesRegex(ValueError, "Depth statistics"):
            gr.run(self.study, self.budget, True)
        self.assertEqual(process.call_count, 2)

    def test_interrupted_readbacks_keep_the_mesh_and_all_logs(self):
        process = self.prepare_room()
        attempts = []

        def interrupt(args, **kwargs):
            if args[0] != "/bin/bash" and len(attempts) < 2:
                if attempts:
                    args[5].mkdir()
                attempts.append(args[5])
                raise InterruptedError
            return self.process(args, **kwargs)

        process.side_effect = interrupt
        for _ in range(2):
            with self.assertRaises(InterruptedError):
                gr.run(self.study, self.budget, True)
            self.assertFalse((self.job / "evaluation").exists())
        gr.run(self.study, self.budget, True)
        self.assertEqual(len(list(self.job.glob("readback-*/readback.log"))), 3)
        self.assertIsNone(read(self.job / "verified.json")["readback_s"])
        self.assertEqual(sum(c.args[0][0] == "/bin/bash" for c in process.call_args_list), 1)

    def test_budget_handoff_does_not_create_unstarted_job(self):
        process = self.prepare_room()
        real_check = gr.batch.check_budget

        def switch_ledger(path):
            if path.name == "reservation.json":
                atomic_json(self.ledger, dict(read(self.ledger), reserved=62))
            return real_check(path)

        with patch.object(gr.batch, "check_budget", side_effect=switch_ledger):
            with self.assertRaisesRegex(ValueError, "Budget changed"):
                gr.run(self.study, self.budget, True)
        self.assertFalse(self.job.exists())
        process.assert_not_called()
        gr.run(self.study, self.budget, True)
        self.assertTrue((self.job / "verified.json").is_file())

    def test_failed_worker_is_metered_and_never_resubmitted(self):
        process = self.prepare_room()
        process.side_effect = [CompletedProcess([], 17)]
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "do not resubmit"):
                gr.run(self.study, self.budget, True)
        failure = read(self.job / "inference.json")
        self.assertEqual(failure["exit"], 17)
        self.assertGreater(failure["instance_estimate_usd"], 0)
        receipt = self.job / "failure.json"
        review = dict(
            dispatch=failure["dispatch"],
            usage=digest(self.job / "inference.json"),
            reason="Fixture",
            terminal_method_failure=True,
        )
        atomic_json(receipt, dict(review, usage="mismatched"))
        with self.assertRaisesRegex(ValueError, "Invalid failure review"):
            gr.run(self.study, self.budget, True)
        atomic_json(receipt, review)
        gr.run(self.study, self.budget, True)
        self.assertFalse((self.job / "verified.json").exists())
        process.assert_called_once()
