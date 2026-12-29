"""Regression tests for the shared initial scene and missing paired observations."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import ablation
import charges
from checkpoint import atomic_json, digest
import paired
import release_sensitivity


class UnplannedRepair(unittest.TestCase):
    def test_replication_gates_all_other_rooms_and_excludes_unregistered_jobs(self):
        import ablation_meter as meter

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / meter.REPLICATION
            pilot = root / meter.REPEAT_EDITS[0]
            name = meter.SECOND_ROOMS[0]
            routed = root / "runs" / (name + "-routed")
            self.assertEqual(meter.allowance(root, pilot / "guided-old", "targeted")[0], pilot.name)
            with self.assertRaisesRegex(ValueError, "Pilot"):
                meter.allowance(root, routed, "survey")
            pilot.mkdir(parents=True)
            atomic_json(pilot / "accepted.json", {})
            self.assertEqual(meter.allowance(root, routed, "survey")[1], meter.REPLICATION_LIMIT)
            for folder, role in [(root / name / "guided-old", "review"), (pilot / "guided-new", "targeted"),
                                 (root / name / "draft", "planner"), (pilot / "guided", "room"),
                                 (root / "runs" / (name + "-vanilla"), "room")]:
                with self.assertRaises(ValueError):
                    meter.allowance(root, folder, role)

    def test_unplanned_guidance_preserves_light_and_views_and_rejects_graph(self):
        with patch.dict("os.environ", CONTROL_ROOT="/replicate-01"):
            from replicate import add_guidance
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            prompt = ("Identify defects independently from the available evidence. "
                      "Diagnose the most important defects yourself.")
            (work / "task.txt").write_text(prompt)
            atomic_json(work / "v9-materials.json", {"lights": 1})
            light = digest(work / "v9-materials.json")
            assignment = {"attached": [0, 3, 6, 9]}
            frames = list(range(10))
            review = dict(frames=frames, verdict={"issues": [{"frames": [2]}, {"frames": [3]}]})
            for f in frames:
                prefix = "page" if f in assignment["attached"] else "optional"
                (work / f"{prefix}{f:05}.jpg").write_bytes(bytes([f]))
            with self.assertRaises(ValueError):
                add_guidance(work, {"graph.json": "", "v9-materials.json": light}, assignment, review)
            locked = add_guidance(work, {"v9-materials.json": light}, assignment, review)
            self.assertEqual(assignment["attached"], [2, 3])
            self.assertEqual(locked["v9-materials.json"], light)
            self.assertEqual(json.loads((work / "findings.json").read_text()), review["verdict"])
            for f in frames:
                prefix = "page" if f in (2, 3) else "optional"
                self.assertEqual((work / f"{prefix}{f:05}.jpg").read_bytes(), bytes([f]))

    def test_blind_assignment_has_distinct_reordered_repeats_and_same_views(self):
        from blind_pack import order_for
        from blind_sample import select
        cases = select()["cases"]
        tasks = order_for(cases, 31, False)
        first = {t["case"]: i for i, t in enumerate(tasks) if not t["repeat"]}
        self.assertEqual((len(tasks), len(first)), (106, 96))
        for i, t in enumerate(tasks):
            case = cases[t["case"]]
            self.assertEqual(len(set(case["frames"])), 3)
            self.assertEqual(set(t["methods"]), set("PGS" if case["draft"] == "P" else "NBU"))
            if t["repeat"]:
                j = first[t["case"]]
                self.assertGreater(i - j, 20)
                self.assertNotEqual(t["methods"], tasks[j]["methods"])

    def test_blind_analysis_rejects_preview_incomplete_and_duplicate_assignments(self):
        from blind_score import analyze, consensus, ordinal_alpha, unpack

        key = dict(id="example", demo=False)
        ballot = dict(id="example", complete=True, demo=True, answers=[[4] * 12] * 106)
        with self.assertRaises(ValueError):
            unpack(ballot, key)
        ballot.update(demo=False, answers=ballot["answers"][:-1])
        with self.assertRaises(ValueError):
            unpack(ballot, key)
        with self.assertRaisesRegex(ValueError, "distinct"):
            analyze([ballot] * 3, [], {})
        self.assertEqual(consensus([(2, 4), (5, 0), (1, 0)]), "insufficient")
        self.assertEqual(consensus([(2, 4), (5, 4), (2, 2)]), "disagree")
        self.assertEqual(ordinal_alpha([[2, 2, 0], [3, 3, 3]]), 1)
        self.assertIsNone(ordinal_alpha([[0, 0, 1], [4, 4, 4]]))

    def test_blind_analysis_separates_displayed_poses_from_all_poses(self):
        import blind_score
        from blind_pack import order_for

        cases = [dict(draft="P", room="test", item=i, group="control") for i in range(96)]
        data = dict(shown_joint="gain", all_joint="loss", shown_delta=3, all_delta=-3,
                    shown_reduction=6, all_reduction=-6)
        reference = {("test", str(i), m): data for i in range(96) for m in "GS"}
        with tempfile.TemporaryDirectory() as temp, patch.object(blind_score, "PRIVATE", Path(temp)):
            ballots = []
            for seed in range(3):
                tasks = order_for(cases, seed, False)
                key = dict(id=str(seed), demo=False, tasks=tasks)
                atomic_json(Path(temp) / f"rater-{seed}.json", key)
                scores = {"P": 3, "G": 4, "S": 2}
                answers = [[scores[m] for m in t["methods"]] * 4 for t in tasks]
                ballots.append(dict(id=str(seed), demo=False, complete=True, answers=answers))
            result = blind_score.analyze(ballots, cases, reference)
        guided = result["summary"]["PG"]
        self.assertEqual(guided["shown_geometry_agree"], 96)
        self.assertEqual(guided["all_geometry_agree"], 0)
        self.assertEqual(result["guided_vs_self"]["P_overall"]["better"], 96)
        self.assertEqual(result["repeat"]["0"]["exact"], 1)

    def test_guidance_interaction_uses_matched_rooms_and_excludes_edit_only_repeats(self):
        from replicate_tables import COLUMNS, classify, contrasts

        scores = {}
        for name, values in {"a": [9, 8, 6, 4], "b": [5, 4, 7, 3]}.items():
            for method, value in zip("GSBU", values):
                scores[name, 1, method] = dict.fromkeys(COLUMNS, value)
        for name in ("a", "b"):
            scores[name, 2, "G"] = dict.fromkeys(COLUMNS, 100)
            scores[name, 2, "S"] = dict.fromkeys(COLUMNS, 40)
        results = contrasts(scores)
        frozen = [x for x in results if x["round"] == 2]
        self.assertEqual({(r["cohort"], r["contrast"], r["mean"]) for r in frozen},
                         {("frozen", "guided_planned", 60)})
        row = next(x for x in results if x["contrast"] == "interaction")
        self.assertEqual((row["mean"], row["loo_low"], row["loo_high"]), (-2, -3, -1))
        self.assertEqual(classify(2, -5), "tradeoff")
        self.assertEqual(classify(2, 5), "gain")
        self.assertEqual(classify(-2, -5), "loss")

    def test_replay_rejects_stale_scene_and_missing_movement_evidence(self):
        with patch.dict("os.environ", CONTROL_ROOT="/expand-02"):
            from expand_audit import verify_replay

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source, rebuilt = folder / "original", folder / "rebuilt"
            source.write_bytes(b"one")
            rebuilt.write_bytes(b"two")
            report = dict(source=digest(source), rebuilt=digest(rebuilt), same_groups=True, exact=False)
            path = folder / "replay-audit.json"
            atomic_json(path, report)
            with self.assertRaises(ValueError):
                verify_replay(folder, source, rebuilt)
            atomic_json(path, dict(report, same_movement=True))
            verify_replay(folder, source, rebuilt)
            rebuilt.write_bytes(b"three")
            with self.assertRaises(ValueError):
                verify_replay(folder, source, rebuilt)

    def test_second_batch_needs_six_intact_endpoints_and_rejects_cross_batch_calls(self):
        import ablation_meter as meter
        from expand_rooms import check_predecessors

        first, second, _ = meter.SECOND_ROOMS
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "expand-02"
            room = root / first
            room.mkdir(parents=True)
            check_predecessors(root, first, "pin")
            with self.assertRaises(FileNotFoundError):
                check_predecessors(root, second, "pin")
            evidence = room / "metrics.json"
            atomic_json(evidence, [1, 2])
            receipt = dict(room=first, registration="pin", endpoints=list(range(6)),
                           files={str(evidence.relative_to(root)): digest(evidence)})
            atomic_json(room / "accepted.json", receipt)
            check_predecessors(root, second, "pin")
            atomic_json(evidence, [1])
            with self.assertRaises(ValueError):
                check_predecessors(root, second, "pin")
            self.assertEqual(meter.allowance(root, room / "autonomous", "review")[1], 1950)
            for folder, role in ((room / "autonomous", "planner"),
                                 (root / meter.EXPANSION[0] / "draft", "room")):
                with self.assertRaises(ValueError):
                    meter.allowance(root, folder, role)

    def test_one_millimetre_is_not_a_change_and_new_faces_are(self):
        with patch.dict("os.environ", CONTROL_ROOT="/self-six-01"):
            from repair_nodes import geometry

        original = dict(bounds=[[1, 1, 1], [2, 2, 2]], faces=12)
        moved = dict(original, bounds=[[1.001, 1, 1], [2.001, 2, 2]])
        self.assertEqual(geometry(original, moved), (1.0, False))
        self.assertEqual(geometry(original, dict(moved, faces=14)), (1.0, True))
        moved["bounds"][0][0] = 1.0011
        self.assertEqual(geometry(original, moved), (1.1, True))

    def test_geometry_rejection_can_skip_review_but_missing_evidence_cannot(self):
        with patch.dict("os.environ", CONTROL_ROOT="/self-six-01"):
            from unplanned_repair import validate_gate

        errors = ["support gap"]
        gate = dict(draft="a", candidate="b", before=6, after=None, keep=False, errors=errors)
        result = dict(accepted=False, score_before=6, errors=errors, geometry=dict(errors=errors))
        self.assertEqual(validate_gate(gate, result, "a", "b"), ("review", "targeted"))
        del result["geometry"]
        with self.assertRaises(ValueError):
            validate_gate(gate, result, "a", "b")
        gate["after"] = result["score_after"] = 6
        self.assertEqual(validate_gate(gate, result, "a", "b")[-1], "targeted-review")
        with self.assertRaises(ValueError):
            validate_gate(gate, result, "a", "different")

    def test_group_rejection_requires_reproduced_change_and_selected_draft(self):
        from contextlib import chdir
        with patch.dict("os.environ", CONTROL_ROOT="/expand-02"):
            from expand_audit import GROUP_REJECTION, verify_group_rollback

        with tempfile.TemporaryDirectory() as temp, chdir(temp):
            source = Path("source")
            for base in (source, Path(".")):
                groups = base / "jobs/room/work/groups.json"
                groups.parent.mkdir(parents=True)
                atomic_json(groups, [dict(root="shelf", members=[])])
            for role in ("targeted", "targeted-replay"):
                groups = Path("jobs", role, "work/groups.json")
                groups.parent.mkdir(parents=True)
                atomic_json(groups, [dict(root="shelf", members=["book"])])
            atomic_json("measurement.json", dict(sha256="draft"))
            errors = [GROUP_REJECTION]
            result = dict(accepted=False, sha256="draft", score_before=5, errors=errors)
            gate = dict(draft="draft", candidate="edit", before=5, after=None, keep=False, errors=errors)
            verify_group_rollback(source, gate, result, "draft", "edit")
            with self.assertRaises(ValueError):
                verify_group_rollback(source, dict(gate, keep=True), result, "draft", "edit")
            atomic_json(groups, [dict(root="shelf", members=[])])
            with self.assertRaises(ValueError):
                verify_group_rollback(source, gate, result, "draft", "edit")

    def test_group_rollback_reuses_only_matching_diagnostics(self):
        from contextlib import chdir, ExitStack
        with patch.dict("os.environ", CONTROL_ROOT="/expand-02"):
            import expand_audit as audit

        with tempfile.TemporaryDirectory() as temp, chdir(temp), ExitStack() as stack:
            stack.enter_context(patch.object(audit.autonomous, "check_replay"))
            stack.enter_context(patch.object(audit, "readback", return_value=dict(objects={}, families=[])))
            candidate = Path("jobs/targeted/work/candidate.glb")
            candidate.parent.mkdir(parents=True)
            candidate.write_bytes(b"proposal")
            evidence = Path("run/results/candidate-quality/evidence.json")
            evidence.parent.mkdir(parents=True)
            atomic_json(evidence, {})
            atomic_json("split.json", dict(review_frames=list(range(20))))
            frames = {str(i): 1 for i in range(20)}
            report = dict(scene="room", endpoint="candidate-quality", sha256=digest(candidate),
                          evidence=digest(evidence), split=digest("split.json"), lpips=dict(frames=frames),
                          frames=frames, mesh_nodes=1, independently_moved=1, families=1, families_moved=1)
            measure = stack.enter_context(patch.object(audit.final_metrics, "measure_scene", return_value=report))
            audit.measure_rejected_proposal("room", digest(candidate))
            audit.measure_rejected_proposal("room", digest(candidate))
            atomic_json(evidence, dict(changed=True))
            with self.assertRaises(ValueError):
                audit.measure_rejected_proposal("room", digest(candidate))
            measure.assert_called_once()

    def test_autonomous_pairs_do_not_depend_on_findings(self):
        from refine_room import choose_pages

        frames = list(range(10, 20))
        review = dict(frames=frames, verdict=dict(issues=[dict(frames=[12])]))
        self.assertEqual(choose_pages(review, "targeted"), [12])
        self.assertEqual(choose_pages(review, "autonomous"), [10, 13, 16, 19])
        frames[-1] = frames[0]
        with self.assertRaises(ValueError):
            choose_pages(review, "autonomous")

    def test_only_registered_repair_jobs_spend_and_unfinished_responses_count(self):
        import ablation_meter as meter

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "self-six-01"
            room = root / "replica-room0"
            repair = room / "repair"
            for path, role in ((repair, "room"), (room / "draft", "review"),
                               (root / "other" / "repair", "targeted")):
                with self.assertRaises(ValueError):
                    meter.allowance(root, path, role)
            self.assertEqual(meter.allowance(root, repair, "review")[1], 900)
            log = repair / "jobs/review/account/sessions/rollout-test.jsonl"
            log.parent.mkdir(parents=True)
            usage = dict(input_tokens=20, cached_input_tokens=10, output_tokens=1)
            event = dict(type="token_usage_record", payload=dict(
                model="gpt-6.3-astra", response_id="r1", usage=usage))
            log.write_text(json.dumps(event) + "\n")
            second = Path(str(log).replace("/review/", "/targeted/"))
            second.parent.mkdir(parents=True)
            second.write_text(log.read_text())
            self.assertEqual(meter.sample(root, {}, {}), 0.0031)


class DepthSupport(unittest.TestCase):
    def test_missing_annotations_are_unknown_and_views_are_modeling_only(self):
        snapshot, rooms = release_sensitivity.scaling_snapshot()
        rows = release_sensitivity.depth_support(rooms, snapshot["support"])
        self.assertEqual(sum(value is None for value in rows.values()), 14)
        self.assertIsNone(rows["replica-room1"])
        self.assertEqual(rows["arkit-42444953"]["views_per_observable_box"], [2, 4, 11])
        self.assertEqual(rows["arkit-47331651"]["observable"], 23)
        self.assertEqual(rows["arkit-47331651"]["median_views"], 6)

    def test_support_requires_two_views_and_respects_registered_counts(self):
        snapshot, rooms = release_sensitivity.scaling_snapshot()
        records = snapshot["support"]
        views = records["arkit-42444953"]["views_64px_and_peak_pixels"]
        for row, reason in (([1, 64], "denominator"), ([2, 63], "counts"), ([57, 64], "counts")):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, reason):
                views[0] = row
                release_sensitivity.depth_support(rooms, records)


class Accounting(unittest.TestCase):
    def test_changed_inputs_keep_partial_usage_without_an_approved_clock(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            role = folder / "jobs/room"
            role.mkdir(parents=True)
            task = dict(key=folder.name, config=dict(workflow="unified"))
            atomic_json(
                folder / "dispatch.json",
                dict(
                    registration=ablation.REGISTRATION,
                    task=task,
                    exit=1,
                    start=1,
                    queued=0,
                    end=11,
                ),
            )
            atomic_json(role / "receipt.json", dict(verified=True, inputs_unchanged=False))
            tokens = dict(input_tokens=15, cached_input_tokens=10, output_tokens=2)
            atomic_json(
                folder / "failed-usage.json",
                dict(
                    observed={"response": dict(role="room", usage=tokens)},
                    meter_complete=False,
                    elapsed_s=10,
                    model_equivalent_observed_usd=0.000124,
                    instance_estimate_usd=10 * 2.24208 / 3600,
                ),
            )
            (folder / "gpu.csv").write_text("1,242\n")
            study = dict(attempts={folder.name: charges.charged(folder, task, set())})
            item = ablation.audit_attempt(folder, task, study, set())
            self.assertEqual(item["roles"]["room"]["fresh_input"], 5)
            self.assertIsNone(item["session_seconds"]["room"])
            self.assertFalse(item["meter_complete"])

    def test_mismatched_protocol_rejected_even_if_the_table_matches_it(self):
        root = Path(paired.__file__).parent
        reported = {
            "candidate-inputs.json": digest(root / "candidate-inputs.json"),
            "evaluation.json": "changed",
        }
        software = {"benchmark/" + name: sha for name, sha in reported.items()}
        with self.assertRaisesRegex(ValueError, "evaluation.json"):
            ablation.check_analysis(software, reported)

    def test_verified_session_time_and_duplicate_response(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            editor = folder / "jobs/room"
            editor.mkdir(parents=True)
            task = dict(key=folder.name, config=dict(workflow="unified"))
            atomic_json(
                folder / "dispatch.json",
                dict(
                    registration=ablation.REGISTRATION,
                    task=task,
                    exit=0,
                    start=1,
                    queued=0,
                    end=11,
                ),
            )
            atomic_json(
                folder / "delivery.json",
                dict(
                    costs=dict(
                        roles=["room"],
                        elapsed_s=10,
                        subscription_equivalent_usd=0.000124,
                        instance_estimate_usd=10 * 2.24208 / 3600,
                    )
                ),
            )
            atomic_json(
                editor / "receipt.json",
                dict(
                    start=2,
                    end=9,
                    seconds=7,
                    verified=True,
                    inputs_unchanged=True,
                    account="ChatGPT",
                    models=["gpt-6.3-astra"],
                    count=1,
                    receipts={
                        "response": dict(input_tokens=15, cached_input_tokens=10, output_tokens=2)
                    },
                ),
            )
            (editor / "start").write_text("2")
            (editor / "end").write_text("9 0")
            (folder / "gpu.csv").write_text("1,242\n")
            study = dict(attempts={folder.name: charges.charged(folder, task, set())})
            seen = set()
            item = ablation.audit_attempt(folder, task, study, seen)
            self.assertEqual(item["session_seconds"], {"room": 7})
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                ablation.audit_attempt(folder, task, study, seen)
            (editor / "end").write_text("10 0")
            with self.assertRaisesRegex(ValueError, "clock"):
                ablation.audit_attempt(folder, task, study, set())

    def test_rollback_bills_review_but_never_duplicates_the_initial_scene(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            plan = dict(
                jobs=[dict(key="build")],
                ablations={
                    "r": dict(
                        complete=dict(job="build", endpoint="targeted"),
                        **{"no-repair": dict(job="build", endpoint="initial")},
                    )
                },
                repairs={"build": dict(key="repair", source="build")},
            )
            atomic_json(folder / "registration.json", dict(plan=plan, software={}))
            sha = digest(folder / "registration.json")
            row = dict(
                room="r",
                source="build",
                condition="clean",
                meter_complete=True,
                scored=True,
                qualified=True,
                depth_fraction=0.9,
            )
            cases = dict(
                build=dict(row, cost=4, seconds=30, candidate="initial"),
                repair=dict(row, cost=5, seconds=40, candidate="rollback"),
            )
            study = dict(registration=sha, arms=plan, outcomes=cases, analysis_files={})
            cohort = dict(rooms={"r": dict(source="a")}, subset=["r"])
            items = [
                dict(cost=4, seconds=30, meter_complete=True, roles={}),
                dict(cost=1, seconds=10, meter_complete=True, roles={}),
            ]
            with (
                patch.object(ablation, "check_analysis"),
                patch.object(ablation, "REGISTRATION", sha),
                patch.object(ablation, "registered_rooms", return_value=cohort),
                patch.object(ablation, "audit_attempt", side_effect=items),
            ):
                result = ablation.audit(folder, study)
            self.assertEqual(result["observed_equivalent_usd"], 5)
            change = result["arm_minus_complete"]["r"]["no-repair"]["change"]
            self.assertEqual(
                (change["cost"], change["seconds"], change["depth_fraction"]), (-1, -10, 0)
            )
            json.dumps(result, allow_nan=False)

    def test_failed_unmetered_attempt_is_never_free_or_scored_as_zero(self):
        good = dict(
            scored=True, qualified=True, meter_complete=True, seconds=60, cost=4, depth_fraction=0.8
        )
        failed = dict(scored=False, qualified=False, meter_complete=False, seconds=20, cost=1)
        a = ablation.endpoint(good, {"build": dict(good, roles={})})
        b = ablation.endpoint(failed, {"failed": dict(failed, roles={})})
        rooms = {k: dict(source="a") for k in ("x", "y")}
        arms = {"x": dict(complete=a, handoff=b), "y": dict(complete=a, handoff=a)}
        result = ablation.contrasts(rooms, arms)
        delta = result["arm_minus_complete"]["x"]["handoff"]["change"]
        self.assertEqual(delta["qualified"], -1)
        for key in ("cost", "responses", "depth_fraction"):
            self.assertIsNone(delta[key])
            estimate = result["paired_means"]["handoff"][key]
            self.assertEqual(estimate["n"], 1)
            self.assertGreater(estimate["undefined"], 0)
        self.assertEqual(
            result["paired_means"]["handoff"]["ssim_y"]["undefined"],
            paired.PROTOCOL["statistics"]["replicates"],
        )
        with self.assertRaises(ValueError):
            ablation.endpoint(good, {"build": dict(good, roles={}), "second": dict(good, roles={})})
