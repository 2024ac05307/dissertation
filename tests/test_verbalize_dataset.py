import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import verbalize_dataset as verbalizer


def scenario(scenario_id="SCN_1", bucket="bucket-a"):
    return {
        "scenario_id": scenario_id,
        "bucket": bucket,
        "input_params": {},
        "gold_cypher": "RETURN 1",
        "oracle_tco_table": [
            {
                "plan_name": "Plan A",
                "monthly_plan_net": 50.0,
                "monthly_device_net": 10.0,
                "applied_credit": 100.0,
                "total_36m_tco": 2260.0,
                "matched_promo": "Save $100",
                "policy_warnings": ["The offer lasts 36 months."],
            },
            {
                "plan_name": "Plan B",
                "monthly_plan_net": 60.0,
                "monthly_device_net": 10.0,
                "applied_credit": 100.0,
                "total_36m_tco": 2620.0,
                "matched_promo": None,
                "policy_warnings": [],
            },
        ],
        "customer_first_best_plan": "Plan A",
        "lowest_36m_tco_usd": 2260.0,
    }


class StratifiedSplitTests(unittest.TestCase):
    def test_split_is_reproducible_disjoint_and_keeps_each_bucket_in_both_splits(self):
        rows = [
            scenario(f"SCN_{bucket}_{index:02}", bucket)
            for bucket in ("easy", "hard")
            for index in range(10)
        ]
        train, test = verbalizer.stratified_split(rows)
        repeat_train, repeat_test = verbalizer.stratified_split(rows)

        self.assertEqual([row["scenario_id"] for row in train], [row["scenario_id"] for row in repeat_train])
        self.assertEqual([row["scenario_id"] for row in test], [row["scenario_id"] for row in repeat_test])
        self.assertEqual(len(train), 16)
        self.assertEqual(len(test), 4)
        self.assertFalse({row["scenario_id"] for row in train} & {row["scenario_id"] for row in test})
        self.assertEqual({row["bucket"] for row in train}, {"easy", "hard"})
        self.assertEqual({row["bucket"] for row in test}, {"easy", "hard"})

    def test_run_limit_caps_total_and_preserves_train_test_split(self):
        rows = [
            scenario(f"SCN_{bucket}_{index:02}", bucket)
            for bucket in ("easy", "medium", "hard")
            for index in range(20)
        ]
        train, test = verbalizer.stratified_split(rows)
        limited_train, limited_test = verbalizer.limit_splits(train, test, 10)

        self.assertEqual(len(limited_train) + len(limited_test), 10)
        self.assertEqual(len(limited_train), 8)
        self.assertEqual(len(limited_test), 2)

    def test_repeated_limited_runs_choose_unprocessed_scenarios(self):
        rows = [
            scenario(f"SCN_{bucket}_{index:02}", bucket)
            for bucket in ("easy", "medium", "hard")
            for index in range(20)
        ]
        train, test = verbalizer.stratified_split(rows)
        first_train, first_test = verbalizer.limit_splits(train, test, 10)
        completed_train = {row["scenario_id"] for row in first_train}
        completed_test = {row["scenario_id"] for row in first_test}

        remaining_train = verbalizer.pending_scenarios(train, completed_train)
        remaining_test = verbalizer.pending_scenarios(test, completed_test)
        second_train, second_test = verbalizer.limit_splits(remaining_train, remaining_test, 10)

        self.assertEqual(len(second_train) + len(second_test), 10)
        self.assertFalse(completed_train & {row["scenario_id"] for row in second_train})
        self.assertFalse(completed_test & {row["scenario_id"] for row in second_test})


class BatchResumeTests(unittest.TestCase):
    def test_interrupted_batch_keeps_original_train_and_test_selection(self):
        rows = [
            scenario(f"SCN_{bucket}_{index:03}", bucket)
            for bucket in ("easy", "medium", "hard")
            for index in range(60)
        ]
        train, test = verbalizer.stratified_split(rows)
        fingerprint = verbalizer.dataset_fingerprint(rows)
        plan = verbalizer.create_batch_plan(
            train, test, 100, fingerprint, "gemini-3.5-flash-lite"
        )

        self.assertEqual(len(plan["train_scenario_ids"]), 80)
        self.assertEqual(len(plan["test_scenario_ids"]), 20)
        completed_train_ids = set(plan["train_scenario_ids"][:40])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.progress.json"
            verbalizer.save_batch_plan(path, plan)
            resumed_plan = verbalizer.load_batch_plan(
                path, train, test, fingerprint, "gemini-3.5-flash-lite", 100
            )

        self.assertIsNotNone(resumed_plan)
        remaining_train = verbalizer.pending_scenarios(
            verbalizer.batch_scenarios(train, resumed_plan["train_scenario_ids"]),
            completed_train_ids,
        )
        remaining_test = verbalizer.batch_scenarios(
            test, resumed_plan["test_scenario_ids"]
        )
        self.assertEqual(
            [row["scenario_id"] for row in remaining_train],
            plan["train_scenario_ids"][40:],
        )
        self.assertEqual(
            [row["scenario_id"] for row in remaining_test],
            plan["test_scenario_ids"],
        )

    def test_active_batch_requires_same_limit_on_resume(self):
        rows = [
            scenario(f"SCN_{bucket}_{index:03}", bucket)
            for bucket in ("easy", "medium", "hard")
            for index in range(10)
        ]
        train, test = verbalizer.stratified_split(rows)
        fingerprint = verbalizer.dataset_fingerprint(rows)
        plan = verbalizer.create_batch_plan(
            train, test, 10, fingerprint, "gemini-3.5-flash-lite"
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.progress.json"
            verbalizer.save_batch_plan(path, plan)
            with self.assertRaisesRegex(RuntimeError, "resume with the same value"):
                verbalizer.load_batch_plan(
                    path, train, test, fingerprint, "gemini-3.5-flash-lite", 100
                )

    def test_completed_batch_plan_allows_a_new_batch(self):
        rows = [
            scenario(f"SCN_{bucket}_{index:03}", bucket)
            for bucket in ("easy", "medium", "hard")
            for index in range(10)
        ]
        train, test = verbalizer.stratified_split(rows)
        fingerprint = verbalizer.dataset_fingerprint(rows)
        plan = verbalizer.create_batch_plan(
            train, test, 10, fingerprint, "gemini-3.5-flash-lite"
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.progress.json"
            verbalizer.save_batch_plan(path, plan)
            verbalizer.complete_batch_plan(path, plan)

            next_plan = verbalizer.load_batch_plan(
                path, train, test, fingerprint, "gemini-3.5-flash-lite", 10
            )

        self.assertIsNone(next_plan)


class OracleValidationTests(unittest.TestCase):
    def test_rejects_mismatched_best_plan_or_total(self):
        invalid = scenario()
        invalid["lowest_36m_tco_usd"] = 2620.0
        self.assertEqual(
            verbalizer.validate_oracle_scenario(invalid),
            "oracle_best_option_mismatch",
        )

    def test_rejects_incorrect_dollar_amount_even_below_fifty(self):
        row = scenario()
        self.assertEqual(
            verbalizer.numeric_guardrail_reason(
                "Choose Plan A at $2,260 over 36 months; it has a $35 fee.",
                row,
            ),
            "numeric_amount_mismatch",
        )

    def test_accepts_oracle_amounts_with_thousands_separators(self):
        self.assertIsNone(
            verbalizer.numeric_guardrail_reason(
                "Plan A is best at $2,260.00 over 36 months with a $100 credit.",
                scenario(),
            )
        )

    def test_accepts_valid_pairwise_step_up_deltas(self):
        row = scenario()
        row["oracle_tco_table"][1].update(
            {
                "monthly_plan_net": 65.0,
                "applied_credit": 515.0,
                "total_36m_tco": 2385.0,
            }
        )
        answer = (
            "Plan A is best at $2,260. The step-up adds $15 per month ($540 over 36 months), "
            "gains $415 in credit, and costs $125 more overall."
        )
        self.assertIsNone(verbalizer.numeric_guardrail_reason(answer, row))

    def test_schema_header_includes_seed_properties_and_relationships(self):
        for field in (
            "monthly_price_2_lines",
            "monthly_price_3_lines",
            "priority_data",
            "source_url",
            "min_lines",
            "STACKABLE_WITH",
        ):
            with self.subTest(field=field):
                self.assertIn(field, verbalizer.SCHEMA_HEADER)


class OutputPersistenceTests(unittest.TestCase):
    def test_gemini_teacher_call_requests_schema_constrained_json(self):
        response = SimpleNamespace(
            text='{"associate_query":"Question?","grounded_answer":"Answer."}'
        )
        client = SimpleNamespace(
            models=SimpleNamespace(generate_content=Mock(return_value=response))
        )

        result = verbalizer.call_teacher_llm(client, scenario())

        self.assertEqual(verbalizer.MODEL_NAME, "gemini-3.5-flash-lite")
        self.assertEqual(result["associate_query"], "Question?")
        call = client.models.generate_content.call_args
        self.assertEqual(call.kwargs["model"], "gemini-3.5-flash-lite")
        self.assertEqual(call.kwargs["config"]["response_mime_type"], "application/json")
        prompt = call.kwargs["contents"]
        self.assertIn('refer to "the customer", never "your phone"', prompt)
        self.assertIn("formatted as $X,XXX.XX", prompt)
        self.assertIn(
            'unless its applied_credit is strictly higher than the best plan\'s',
            prompt,
        )
        self.assertEqual(
            call.kwargs["config"]["response_schema"],
            verbalizer.TEACHER_RESPONSE_SCHEMA,
        )

    def test_teacher_call_parses_json_fenced_in_markdown(self):
        response = SimpleNamespace(
            text='```json\n{"associate_query":"Question?","grounded_answer":"Answer."}\n```'
        )
        client = SimpleNamespace(
            models=SimpleNamespace(generate_content=Mock(return_value=response))
        )

        result = verbalizer.call_teacher_llm(client, scenario())

        self.assertEqual(result["associate_query"], "Question?")
        self.assertEqual(result["grounded_answer"], "Answer.")

    def test_model_can_be_overridden_to_other_hosted_gemma(self):
        response = SimpleNamespace(
            text='{"associate_query":"Question?","grounded_answer":"Answer."}'
        )
        client = SimpleNamespace(
            models=SimpleNamespace(generate_content=Mock(return_value=response))
        )
        with patch.dict(os.environ, {"GEMMA_MODEL": "gemma-4-26b-a4b-it"}):
            verbalizer.call_teacher_llm(client, scenario())

        self.assertEqual(
            client.models.generate_content.call_args.kwargs["model"],
            "gemma-4-26b-a4b-it",
        )
        self.assertNotIn(
            "response_mime_type",
            client.models.generate_content.call_args.kwargs["config"],
        )

    def test_teacher_call_extracts_json_with_surrounding_text(self):
        response = SimpleNamespace(
            text='Here is the result:\n{"associate_query":"Question?","grounded_answer":"Answer."}'
        )
        client = SimpleNamespace(
            models=SimpleNamespace(generate_content=Mock(return_value=response))
        )

        result = verbalizer.call_teacher_llm(client, scenario())

        self.assertEqual(result["grounded_answer"], "Answer.")

    def test_teacher_call_rejects_non_json_response(self):
        response = SimpleNamespace(text="I could not produce the requested result.")
        client = SimpleNamespace(
            models=SimpleNamespace(generate_content=Mock(return_value=response))
        )

        with self.assertRaises(verbalizer.TeacherOutputError) as error:
            verbalizer.call_teacher_llm(client, scenario())

        self.assertEqual(error.exception.reason, "invalid_gemini_json")

    def test_api_error_saves_progress_and_resume_skips_completed_scenarios(self):
        first = scenario("SCN_1")
        second = scenario("SCN_2")
        third = scenario("SCN_3")
        good_response = {
            "associate_query": "Which plan costs less over three years?",
            "grounded_answer": "Plan A is best at $2,260 over 36 months.",
        }

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "train.jsonl"
            with patch.object(
                verbalizer,
                "call_teacher_llm",
                side_effect=[good_response, TimeoutError()],
            ) as first_run_call:
                sample_count, interrupted = verbalizer.process_split(
                    object(), "TEST", [first, second, third], output_path
                )

            self.assertTrue(interrupted)
            self.assertEqual(first_run_call.call_count, 2)
            self.assertEqual(sample_count, 2)
            self.assertEqual(verbalizer.validate_jsonl_output(output_path), 2)
            rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["messages"][0]["role"] for row in rows], ["system", "system"])
            checkpoint = json.loads(
                verbalizer.checkpoint_path(output_path).read_text(encoding="utf-8")
            )
            self.assertEqual(checkpoint["processed_scenario_ids"], ["SCN_1"])
            with output_path.open("ab") as output_file:
                output_file.write(b'{"uncommitted partial row"')

            with patch.object(
                verbalizer, "call_teacher_llm", return_value=good_response
            ) as resumed_call:
                sample_count, interrupted = verbalizer.process_split(
                    object(), "TEST", [first, second, third], output_path
                )

            self.assertFalse(interrupted)
            self.assertEqual(sample_count, 6)
            self.assertEqual(resumed_call.call_count, 2)
            self.assertEqual(
                [call.args[1]["scenario_id"] for call in resumed_call.call_args_list],
                ["SCN_2", "SCN_3"],
            )

    def test_ten_scenario_smoke_batch_writes_twenty_valid_samples(self):
        rows = [scenario(f"SCN_{index:02}") for index in range(10)]
        response = {
            "associate_query": "Which plan has the lowest 36-month cost?",
            "grounded_answer": "Plan A is best at $2,260 over 36 months.",
        }

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "train.jsonl"
            with patch.object(verbalizer, "call_teacher_llm", return_value=response) as mock_call:
                sample_count, interrupted = verbalizer.process_split(
                    object(), "TRAIN", rows, output_path
                )

            self.assertFalse(interrupted)
            self.assertEqual(mock_call.call_count, 10)
            self.assertEqual(sample_count, 20)
            self.assertEqual(verbalizer.validate_jsonl_output(output_path), 20)

    def test_dotenv_key_is_loaded_without_logging_it(self):
        with tempfile.TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            env_path.write_text("GEMINI_API_KEY=fake-test-key\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(verbalizer.load_gemini_api_key(env_path), "fake-test-key")
                self.assertEqual(os.environ["GEMINI_API_KEY"], "fake-test-key")

    def test_empty_legacy_checkpoint_migrates_for_selected_model(self):
        row = scenario()
        fingerprint = verbalizer.dataset_fingerprint([row])
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "train.jsonl"
            output_path.touch()
            verbalizer.checkpoint_path(output_path).write_text(
                json.dumps(
                    {
                        "version": verbalizer.CHECKPOINT_VERSION,
                        "split": "TRAIN",
                        "dataset_fingerprint": fingerprint,
                        "processed_scenario_ids": [],
                        "samples_written": 0,
                    }
                ),
                encoding="utf-8",
            )

            ids, sample_count = verbalizer.load_checkpoint(
                output_path, "TRAIN", fingerprint, "gemma-4-26b-a4b-it"
            )

            self.assertEqual(ids, set())
            self.assertEqual(sample_count, 0)
            checkpoint = json.loads(
                verbalizer.checkpoint_path(output_path).read_text(encoding="utf-8")
            )
            self.assertEqual(checkpoint["model_name"], "gemma-4-26b-a4b-it")

    def test_empty_checkpoint_can_switch_models(self):
        row = scenario()
        fingerprint = verbalizer.dataset_fingerprint([row])
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "train.jsonl"
            output_path.touch()
            verbalizer.save_checkpoint(
                output_path, "TRAIN", fingerprint, set(), 0, "gemini-2.5-flash-lite"
            )

            ids, sample_count = verbalizer.load_checkpoint(
                output_path, "TRAIN", fingerprint, "gemini-3.5-flash-lite"
            )

            self.assertEqual(ids, set())
            self.assertEqual(sample_count, 0)
            checkpoint = json.loads(
                verbalizer.checkpoint_path(output_path).read_text(encoding="utf-8")
            )
            self.assertEqual(checkpoint["model_name"], "gemini-3.5-flash-lite")

    def test_checkpoint_rejects_resuming_with_different_model(self):
        row = scenario()
        response = {
            "associate_query": "Which plan costs less over three years?",
            "grounded_answer": "Plan A is best at $2,260 over 36 months.",
        }
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "train.jsonl"
            with patch.dict(os.environ, {"GEMMA_MODEL": "gemma-4-31b-it"}), patch.object(
                verbalizer, "call_teacher_llm", return_value=response
            ):
                verbalizer.process_split(object(), "TRAIN", [row], output_path)

            with self.assertRaisesRegex(RuntimeError, "belongs to gemma-4-31b-it"):
                verbalizer.load_checkpoint(
                    output_path,
                    "TRAIN",
                    verbalizer.dataset_fingerprint([row]),
                    "gemma-4-26b-a4b-it",
                )

    def test_rate_limit_retries_with_longer_backoff(self):
        class RateLimitError(Exception):
            status_code = 429

        response = {
            "associate_query": "Which plan costs less over three years?",
            "grounded_answer": "Plan A is best at $2,260 over 36 months.",
        }
        with patch.object(
            verbalizer,
            "call_teacher_llm",
            side_effect=[RateLimitError(), response],
        ) as api_call, patch.object(verbalizer.time, "sleep") as sleep:
            result = verbalizer.call_teacher_llm_with_transient_error_retry(
                object(), scenario()
            )

        self.assertEqual(result, response)
        self.assertEqual(api_call.call_count, 2)
        sleep.assert_called_once_with(verbalizer.API_RATE_LIMIT_BACKOFF_SECONDS)

    def test_request_pacer_enforces_minimum_interval_between_calls(self):
        now = [100.0]

        def fake_sleep(delay):
            now[0] += delay

        with patch.object(verbalizer.time, "monotonic", side_effect=lambda: now[0]), patch.object(
            verbalizer.time, "sleep", side_effect=fake_sleep
        ) as sleep:
            pacer = verbalizer.RequestPacer()
            pacer.wait()
            now[0] += 1
            pacer.wait()

        sleep.assert_called_once_with(7)

    def test_server_error_retries_with_bounded_backoff(self):
        class ServerError(Exception):
            status_code = 503

        response = {
            "associate_query": "Which plan costs less over three years?",
            "grounded_answer": "Plan A is best at $2,260 over 36 months.",
        }
        with patch.object(
            verbalizer,
            "call_teacher_llm",
            side_effect=[ServerError(), response],
        ) as api_call, patch.object(verbalizer.time, "sleep") as sleep:
            result = verbalizer.call_teacher_llm_with_transient_error_retry(
                object(), scenario()
            )

        self.assertEqual(result, response)
        self.assertEqual(api_call.call_count, 2)
        sleep.assert_called_once_with(2)

    def test_persistent_server_error_stops_after_bounded_retries(self):
        class ServerError(Exception):
            status_code = 500

        with patch.object(
            verbalizer, "call_teacher_llm", side_effect=ServerError()
        ) as api_call, patch.object(verbalizer.time, "sleep") as sleep:
            with self.assertRaises(ServerError):
                verbalizer.call_teacher_llm_with_transient_error_retry(
                    object(), scenario()
                )

        self.assertEqual(api_call.call_count, 3)
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list],
            [verbalizer.API_RETRY_BACKOFF_SECONDS, verbalizer.API_RETRY_BACKOFF_SECONDS * 2],
        )
        self.assertEqual(verbalizer.api_error_reason(ServerError()), "server_error:500")

    def test_404_is_reported_as_model_unavailable(self):
        class NotFoundError(Exception):
            status_code = 404

        self.assertEqual(
            verbalizer.api_error_reason(NotFoundError()),
            "model_not_found_or_unavailable:404",
        )

    def test_invalid_jsonl_structure_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.jsonl"
            path.write_text('{"messages":[]}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                verbalizer.validate_jsonl_output(path)


if __name__ == "__main__":
    unittest.main()
