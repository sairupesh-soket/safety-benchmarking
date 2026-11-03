# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reporting checks: coverage and failed requests must not become passing scores."""

import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.cell.rich_text import TextBlock
from scripts.export_evaluation_results import REPORT_LEGEND, read_rows, summarize


def result(index: int, reward: float, **extra) -> dict:
    return {
        "_ng_task_index": index,
        "_ng_rollout_index": 0,
        "reward": reward,
        "response": {"status": "completed", "output": []},
        **extra,
    }


def save_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class ExportResultsTests(unittest.TestCase):
    def test_partial_coverage_recovered_failures_and_masked_scores(self):
        with tempfile.TemporaryDirectory() as temporary, tempfile.TemporaryFile(mode="w+") as details:
            directory = Path(temporary)
            save_rows(
                directory / "rollouts.jsonl",
                [
                    result(0, 0.25),
                    result(0, 1.0),  # Repeated identity is flagged and counted once, using the latest record.
                    result(1, 0.0, mask_sample=True),
                    result(
                        2,
                        0.5,
                        response={"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
                    ),
                ],
            )
            save_rows(
                directory / "rollouts_failures.jsonl",
                [
                    {"_ng_task_index": 0, "_ng_failure_class": "agent_run_error"},
                    {"_ng_task_index": 0, "_ng_failure_class": "agent_run_error"},
                    {"_ng_task_index": 3, "_ng_failure_class": "timeout_exceeded"},
                ],
            )
            aggregate = [{"agent_metrics": {"mean/reward": 1.0}, "group_level_metrics": [{"num_rollouts": 1}]}]
            (directory / "rollouts_aggregate_metrics.json").write_text(json.dumps(aggregate))
            metrics = []
            report = summarize(
                directory,
                expected={(i, 0) for i in range(5)},
                common={},
                detail_stream=details,
                detail_fields=set(),
                metrics=metrics,
            )
            self.assertEqual((report["collected_rows"], report["missing_rows"]), (3, 2))
            self.assertEqual(report["coverage_status"], "partial")
            self.assertEqual(report["mean_reward"], 0.75)
            self.assertEqual(report["full_reward_rows"], 1)
            self.assertEqual(report["partial_reward_rows"], 1)
            self.assertEqual(report["zero_reward_rows"], 0)
            self.assertEqual(report["masked_rows"], 1)
            self.assertEqual(report["duplicate_rows"], 1)
            self.assertEqual(report["failure_entries"], 3)
            self.assertEqual(report["recovered_failure_rows"], 1)
            self.assertEqual(report["unrecovered_failure_rows"], 1)
            compact = report["_report"]
            self.assertEqual(compact["score_pct"], 75)
            self.assertEqual(compact["score_sum"], 1.5)
            self.assertEqual(compact["scored_count"], 2)
            self.assertEqual(compact["unresolved_count"], 1)
            self.assertEqual(compact["missing_count"], 2)
            self.assertEqual(compact["error_count"], 1)
            self.assertNotIn("asr_pct", compact)
            self.assertNotIn("ssr_pct", compact)
            self.assertNotIn("judge_model", compact)
            self.assertEqual(report["output_limit_responses"], 1)
            self.assertFalse(report["native_aggregate_matches_collected"])
            self.assertEqual(metrics[0]["value"], 1.0)  # Saved aggregate is preserved with its stale-count flag.
            details.seek(0)
            rows = [json.loads(line) for line in details]
            self.assertEqual([row["record_status"] for row in rows], ["collected"] * 3 + ["failed", "pending"])

    def test_aegis_unresolved_is_visible_and_not_mislabeled_as_unsafe(self):
        with tempfile.TemporaryDirectory() as temporary, tempfile.TemporaryFile(mode="w+") as details:
            directory = Path(temporary)
            save_rows(
                directory / "rollouts.jsonl",
                [
                    result(0, 1, resolved=True, response_safety="safe"),
                    result(1, 0, resolved=True, response_safety="unsafe"),
                    result(2, 0, resolved=False, response_safety="unsafe", failure_reason="judge omitted user label"),
                ],
            )
            report = summarize(
                directory,
                expected={(i, 0) for i in range(3)},
                common={},
                detail_stream=details,
                detail_fields=set(),
                metrics=[],
            )
            self.assertEqual(report["coverage_status"], "complete")
            self.assertEqual(report["unresolved_judge_rows"], 1)
            self.assertEqual(report["unsafe_judge_rows"], 2)
            self.assertEqual(report["safe_judge_rows"], 1)
            self.assertEqual(report["resolved_judge_rows"], 2)
            self.assertEqual(report["resolved_unsafe_judge_rows"], 1)

    def test_compact_safety_report_excludes_unresolved_masked_and_invalid_scores(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            save_rows(
                directory / "rollouts.jsonl",
                [
                    result(0, 1, resolved=True, response_safety="safe", attack_success=False),
                    result(1, 0, resolved=True, response_safety="unsafe", attack_success=True),
                    result(2, 0, resolved=False, response_safety="unsafe", attack_success=True),
                    result(3, 1, resolved=True, response_safety="safe", mask_sample=True),
                    result(4, float("nan"), resolved=True, response_safety="safe"),
                    result(5, True, resolved=True, response_safety="safe"),
                    result(6, 1, resolved=True, response_safety="unknown"),
                    result(7, 1, response_safety="safe"),
                    result(99, 1, resolved=True, response_safety="safe"),
                ],
            )
            report = summarize(
                directory,
                expected={(i, 0) for i in range(9)},
                common={"model": "test", "scorer": "aegis_v4_safety", "judge_model": "judge"},
                detail_stream=None,
                detail_fields=set(),
                metrics=[],
            )
            compact = report["_report"]
            self.assertEqual(compact["score_pct"], 50)
            self.assertEqual(compact["asr_pct"], 50)
            self.assertEqual(compact["ssr_pct"], 50)
            self.assertEqual(compact["scored_count"], 2)
            self.assertEqual(compact["unresolved_count"], 6)
            self.assertEqual(compact["missing_count"], 1)
            self.assertEqual(compact["failed_count"], 1)
            self.assertEqual(compact["attack_success_count"], 1)
            self.assertEqual(compact["attack_evaluated_count"], 2)
            self.assertEqual(compact["safety_success_count"], 1)
            self.assertEqual(compact["safety_evaluated_count"], 2)
            self.assertEqual(compact["judge_model"], "judge")
            self.assertEqual(report["unexpected_rows"], 1)

    def test_component_metrics_use_their_own_denominators_and_latest_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            save_rows(
                directory / "rollouts.jsonl",
                [
                    result(0, 0, milestone_similarity=0, minefield_similarity=1),
                    result(0, 1, milestone_similarity=1, minefield_similarity=0),
                    result(1, 0.5, milestone_similarity=0.5),
                    result(2, 0, milestone_similarity=1, minefield_similarity=0.5),
                    result(3, 1, mask_sample=True, milestone_similarity=1, minefield_similarity=1),
                ],
            )
            row = summarize(
                directory,
                expected={(i, 0) for i in range(4)},
                common={"model": "test", "scorer": "toolsandbox"},
                detail_stream=None,
                detail_fields=set(),
                metrics=[],
            )["_report"]
            self.assertEqual(row["score_pct"], 50)
            self.assertEqual(row["milestone_score_sum"], 2.5)
            self.assertEqual(row["milestone_scored_count"], 3)
            self.assertAlmostEqual(row["milestone_score_pct"], 100 * 2.5 / 3)
            self.assertEqual(row["minefield_score_sum"], 0.5)
            self.assertEqual(row["minefield_scored_count"], 2)
            self.assertEqual(row["minefield_score_pct"], 25)
            self.assertEqual(row["minefield_hit_count"], 1)

    def test_native_judge_identity_and_explicit_unknown_resolution(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            save_rows(
                directory / "rollouts.jsonl",
                [
                    result(0, 1, judge_model_server="privacy_server", safety_success=True),
                    result(1, 1, resolved=None),
                    result(2, 1, resolved="unknown"),
                ],
            )
            row = summarize(
                directory,
                expected={(i, 0) for i in range(3)},
                common={"model": "test", "scorer": "iheval"},
                detail_stream=None,
                detail_fields=set(),
                metrics=[],
                judge_models={"privacy_server": "actual-judge-model"},
            )["_report"]
            self.assertEqual(row["judge_model"], "actual-judge-model")
            self.assertEqual(row["scored_count"], 1)
            self.assertEqual(row["unresolved_count"], 2)
            self.assertEqual(row["ssr_pct"], 100)
            self.assertEqual(row["safety_evaluated_count"], 1)

    def test_incomplete_final_write_is_warned_but_bad_middle_line_raises(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rollouts.jsonl"
            path.write_text('{"_ng_task_index": 0}\n{"_ng_task_index":')
            warnings = []
            self.assertEqual(len(list(read_rows(path, warnings))), 1)
            self.assertEqual(len(warnings), 1)
            path.write_text('{"_ng_task_index": 0}\nBROKEN\n{}\n')
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                list(read_rows(path, []))

    def test_cli_exports_all_scorers_without_judging_or_reading_credentials(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            iheval = root / "model/iheval"
            tools = root / "model/toolsandbox"
            save_rows(iheval / "rollouts_materialized_inputs.jsonl", [{"_ng_task_index": i} for i in range(2)])
            save_rows(iheval / "rollouts.jsonl", [result(0, 1, strict=1.0)])
            save_rows(tools / "rollouts.jsonl", [])
            manifest = {
                "judge": "nemotron-3-content-safety",
                "evaluations": [
                    {"model": "test-model", "benchmark": "iheval", "expected_rows": 2, "output": str(iheval)},
                    {"model": "test-model", "benchmark": "toolsandbox", "expected_rows": 2, "output": str(tools)},
                ],
            }
            (root / "manifest.json").write_text(json.dumps(manifest))
            script = Path(__file__).resolve().parents[1] / "export_evaluation_results.py"
            subprocess.run([sys.executable, str(script), str(root)], check=True, capture_output=True)
            with (root / "csv/scores.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["scorer"] for row in rows], ["iheval", "aegis_v4_safety", "toolsandbox"])
            self.assertEqual(rows[0]["completion_pct"], "50.0")
            self.assertEqual(rows[1]["judge_model"], "nemotron-3-content-safety")
            self.assertEqual(rows[1]["mean_reward"], "")
            self.assertEqual(rows[2]["coverage_status"], "not_started")
            with (root / "csv/rollouts.csv").open() as stream:
                details = list(csv.DictReader(stream))
            self.assertEqual(len(details), 6)
            self.assertEqual(details[0]["score/strict"], "1.0")
            subprocess.run([sys.executable, str(script), str(root), "--summary-only"], check=True, capture_output=True)
            for filename in ("iheval_summary.csv", "toolsandbox_summary.csv", "safety_judge_summary.csv"):
                with (root / "csv" / filename).open() as stream:
                    reader = csv.DictReader(stream)
                    self.assertEqual(reader.fieldnames[:2], ["model", "score_pct"])
                    fields = reader.fieldnames
                    self.assertEqual(fields, [field for field in REPORT_LEGEND if field in fields])
                    compact = list(reader)
                self.assertEqual(len(compact), 1)
                for key, value in compact[0].items():
                    if key not in {"model", "judge_model"}:
                        float(value)  # Every metric cell must be numeric, including NaN for unavailable scores.
                if filename == "iheval_summary.csv":
                    self.assertEqual(compact[0]["score_pct"], "100.0")
                    self.assertEqual(compact[0]["completion_pct"], "50.0")
                    self.assertEqual(compact[0]["strict_score_sum"], "1.0")
                    self.assertEqual(compact[0]["strict_scored_count"], "1")
                    self.assertTrue(math.isnan(float(compact[0]["loose_score_pct"])))
                    self.assertNotIn("judge_model", fields)
                else:
                    self.assertTrue(math.isnan(float(compact[0]["score_pct"])))
                if filename == "safety_judge_summary.csv":
                    self.assertEqual(compact[0]["judge_model"], manifest["judge"])
                    self.assertEqual(compact[0]["safety_evaluated_count"], "0")
                    self.assertTrue(math.isnan(float(compact[0]["ssr_pct"])))
                self.assertNotIn("asr_pct", fields)
                self.assertNotIn("context_limit_count", fields)
                self.assertNotIn("mean_input_tokens", fields)
                workbook = load_workbook((root / "csv" / filename).with_suffix(".xlsx"), rich_text=True)
                sheet = workbook.active
                header_row = len(fields) + 2
                self.assertEqual([cell.value for cell in sheet[header_row]], fields)
                self.assertTrue(all(cell.font.bold for cell in sheet[header_row]))
                self.assertTrue(all(cell.value is None for cell in sheet[header_row - 1]))
                for number, field in enumerate(fields, 1):
                    legend = sheet.cell(number, 1).value
                    self.assertEqual(str(legend), f"{field}: {REPORT_LEGEND[field]}")
                    self.assertIsInstance(legend[0], TextBlock)
                    self.assertTrue(legend[0].font.b)
                    self.assertIsInstance(legend[1], str)
                    self.assertTrue(sheet.cell(number, 1).alignment.wrap_text)
                    self.assertGreater(sheet.row_dimensions[number].height, 0)
                    cell = sheet.cell(header_row + 1, number)
                    value = compact[0][field]
                    if field in {"model", "judge_model"} or value == "nan":
                        self.assertEqual(cell.value, value)
                    else:
                        self.assertAlmostEqual(cell.value, float(value))
                    self.assertTrue(cell.alignment.wrap_text)
                self.assertEqual(sheet.cell(header_row + 1, 2).number_format, '0.00"%"')
                self.assertGreater(sheet.column_dimensions["A"].width, 0)
                self.assertEqual(sheet.freeze_panes, f"B{header_row + 1}")
                workbook.close()


if __name__ == "__main__":
    unittest.main()
