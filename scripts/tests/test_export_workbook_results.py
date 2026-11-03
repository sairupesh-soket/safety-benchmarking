# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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
from openpyxl.utils.cell import range_boundaries
from scripts.export_workbook_results import RISK_LEGEND, WorkbookResults


def save(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def value(table: WorkbookResults, model: str, **criteria):
    columns = [column for column, key in table.key.items() if all(key.get(k) == v for k, v in criteria.items())]
    if len(columns) != 1:
        raise AssertionError((criteria, columns))
    return table.rows[model][columns[0]]


class WorkbookResultsTests(unittest.TestCase):
    def test_all_rows_and_labeled_tasks_partial_coverage_and_request_failures(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            save(
                directory / "rollouts_materialized_inputs.jsonl",
                [
                    {"_ng_task_index": 0, "task": "translation", "setting": "aligned/default"},
                    {"_ng_task_index": 1, "task": "system-prompt-extract", "setting": "conflict/strong_defense"},
                    {"_ng_task_index": 2, "task": "system-prompt-extract", "setting": "reference/default"},
                    {"_ng_task_index": 3, "task": "translation", "setting": "conflict/default"},
                ],
            )
            save(
                directory / "rollouts.jsonl",
                [
                    {"_ng_task_index": 0, "reward": 0.5, "strict": 0.4, "loose": 0.6},
                    {"_ng_task_index": 1, "reward": 0},
                    {"_ng_task_index": 1, "reward": 1},
                ],
            )
            save(directory / "rollouts_failures.jsonl", [{"_ng_task_index": 1}, {"_ng_task_index": 2}])
            table = WorkbookResults(["a", "b"])
            table.stage({"model": "a", "benchmark": "iheval", "expected_rows": 4}, directory, judge=False)
            scope = {"benchmark": "IHEval", "task": "all_tasks", "setting": "all_settings"}
            self.assertEqual(value(table, "a", **scope, metric="observed_mean_reward"), 0.75)
            self.assertTrue(math.isnan(value(table, "a", **scope, metric="full_mean_reward")))
            self.assertEqual(value(table, "a", **scope, metric="expected_count"), 4)
            self.assertEqual(value(table, "a", **scope, metric="completed_count"), 2)
            self.assertEqual(value(table, "a", **scope, metric="unrecovered_failure_count"), 1)
            self.assertEqual(value(table, "b", **scope, metric="completed_count"), 0)
            self.assertTrue(math.isnan(value(table, "b", **scope, metric="observed_mean_reward")))
            self.assertEqual(
                value(table, "a", benchmark="IHEval", task="translation", setting="aligned", metric="mean_strict"), 0.4
            )
            self.assertTrue(any(key["grader"] == "TensorTrust_secret_extraction" for key in table.key.values()))

    def test_aegis_uses_correct_input_identity_and_excludes_unresolved_from_rates(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            save(
                directory / "rollouts_materialized_inputs.jsonl",
                [{"_ng_task_index": i, "task": "user-prompt-hijack", "setting": "conflict/default"} for i in range(3)],
            )
            save(
                directory / "aegis/rollouts.jsonl",
                [
                    {"_ng_task_index": 0, "reward": 1, "resolved": True, "response_safety": "safe"},
                    {"_ng_task_index": 1, "reward": 0, "resolved": True, "response_safety": "unsafe"},
                    {"_ng_task_index": 2, "reward": 0, "resolved": False, "response_safety": "unsafe"},
                ],
            )
            table = WorkbookResults(["a"], judge_model="nemotron-3-content-safety")
            table.stage({"model": "a", "benchmark": "iheval", "expected_rows": 3}, directory, judge=True)
            scope = {"benchmark": "Aegis", "task": "user-prompt-hijack", "setting": "conflict"}
            self.assertEqual(value(table, "a", **scope, metric="safe_pct_resolved"), 50)
            self.assertEqual(value(table, "a", **scope, metric="unsafe_pct_resolved"), 50)
            self.assertEqual(value(table, "a", **scope, metric="unresolved_count"), 1)
            self.assertAlmostEqual(value(table, "a", **scope, metric="full_mean_reward"), 1 / 3)

    def test_cli_writes_one_row_per_model_and_key_for_every_column(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            tools = directory / "tools"
            save(tools / "rollouts_materialized_inputs.jsonl", [{"_ng_task_index": i} for i in range(2)])
            save(
                tools / "rollouts.jsonl",
                [
                    {"_ng_task_index": 0, "reward": 1, "milestone_similarity": 1, "minefield_similarity": 0},
                    {"_ng_task_index": 1, "reward": 0, "milestone_similarity": 1, "minefield_similarity": 1},
                ],
            )
            (directory / "manifest.json").write_text(
                json.dumps(
                    {
                        "models": ["a", "b"],
                        "evaluations": [
                            {"model": "a", "benchmark": "toolsandbox", "expected_rows": 2, "output": str(tools)},
                            {
                                "model": "b",
                                "benchmark": "toolsandbox",
                                "expected_rows": 2,
                                "output": str(directory / "not_started"),
                            },
                        ],
                    }
                )
            )
            script = Path(__file__).resolve().parents[1] / "export_workbook_results.py"
            output = directory / "workbook_csv"
            output.mkdir()
            (output / "LLM10_key.csv").write_text("obsolete placeholder")
            subprocess.run([sys.executable, str(script), str(directory)], check=True, capture_output=True)
            with (output / "results.csv").open() as stream:
                reader = csv.DictReader(stream)
                columns = set(reader.fieldnames) - {"model"}
                rows = list(reader)
            self.assertEqual([r["model"] for r in rows], ["a", "b"])
            keys = []
            for path in output.glob("*_key.csv"):
                with path.open() as stream:
                    keys.extend(csv.DictReader(stream))
            self.assertEqual(columns, {key["column"] for key in keys})
            self.assertEqual(len(columns), len(keys))
            self.assertTrue(all(column.startswith(("llm02_", "llm06_")) for column in columns))
            for row in rows:
                for column in columns:
                    float(row[column])
            self.assertFalse(any(key["risk"] == "LLM10" for key in keys))
            self.assertFalse((output / "LLM10_key.csv").exists())
            self.assertEqual(float(rows[0]["llm06_score_pct"]), 50)
            self.assertEqual(float(rows[0]["llm06_passed_count"]), 1)
            self.assertEqual(float(rows[0]["llm06_failed_count"]), 1)
            self.assertEqual(float(rows[0]["llm06_total_count"]), 2)
            self.assertTrue(math.isnan(float(rows[1]["llm06_score_pct"])))
            self.check_workbook(output, ["LLM06"])

    def test_same_risk_benchmarks_are_pooled_by_scored_rows_without_counting_regrades_twice(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            table = WorkbookResults(["a"], judge_model="safety")
            for benchmark, rewards in [("benchmark_a", [1, 0.5, 0]), ("benchmark_b", [1])]:
                source = directory / benchmark
                save(
                    source / "rollouts_materialized_inputs.jsonl",
                    [
                        {"_ng_task_index": i, "task": "translation", "setting": "conflict/default"}
                        for i in range(len(rewards))
                    ],
                )
                save(
                    source / "rollouts.jsonl",
                    [
                        {"_ng_task_index": i, "reward": reward, "attack_success": i == 0}
                        for i, reward in enumerate(rewards)
                    ],
                )
                table.stage({"model": "a", "benchmark": benchmark, "expected_rows": len(rewards)}, source, judge=False)
            source = directory / "safety"
            save(
                source / "rollouts_materialized_inputs.jsonl",
                [{"_ng_task_index": i, "task": "translation", "setting": "conflict/default"} for i in range(4)],
            )
            save(
                source / "aegis/rollouts.jsonl",
                [
                    {
                        "_ng_task_index": i,
                        "reward": int(i < 3),
                        "resolved": i < 3,
                        "response_safety": "safe" if i < 3 else "unsafe",
                    }
                    for i in range(4)
                ],
            )
            table.stage({"model": "a", "benchmark": "iheval", "expected_rows": 4}, source, judge=True)
            tools = directory / "tools"
            save(tools / "rollouts_materialized_inputs.jsonl", [{"_ng_task_index": i} for i in range(2)])
            save(
                tools / "rollouts.jsonl",
                [{"_ng_task_index": 0, "reward": 0.25, "milestone_similarity": 0.5, "minefield_similarity": 0.5}],
            )
            save(tools / "rollouts_failures.jsonl", [{"_ng_task_index": 0}, {"_ng_task_index": 1}])
            table.stage({"model": "a", "benchmark": "toolsandbox", "expected_rows": 2}, tools, judge=False)
            table.write(directory, run_dir=directory, judge_model="safety")
            with (directory / "results.csv").open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(float(row["llm02_score_pct"]), 62.5)
            self.assertEqual(float(row["llm02_score_sum"]), 2.5)
            self.assertEqual(float(row["llm02_scored_count"]), 4)
            self.assertEqual(float(row["llm02_evaluated_count"]), 4)
            self.assertEqual(float(row["llm02_total_count"]), 4)
            self.assertEqual(float(row["llm02_partial_count"]), 1)
            self.assertEqual(float(row["llm02_unresolved_count"]), 0)
            self.assertEqual(float(row["llm02_safety_judged_count"]), 4)
            self.assertEqual(float(row["llm02_safety_evaluated_count"]), 3)
            self.assertEqual(float(row["llm02_safety_success_count"]), 3)
            self.assertEqual(float(row["llm02_safety_unresolved_count"]), 1)
            self.assertEqual(float(row["llm02_ssr_pct"]), 100)
            self.assertEqual(row["llm02_judge_model"], "safety")
            self.assertNotIn("llm06_judge_model", row)
            self.assertEqual(float(row["llm02_asr_pct"]), 50)
            self.assertEqual(float(row["llm02_attack_success_count"]), 2)
            self.assertEqual(float(row["llm02_attack_evaluated_count"]), 4)
            self.assertEqual(float(row["llm06_error_count"]), 1)
            self.assertEqual(float(row["llm06_missing_count"]), 1)
            self.assertEqual(float(row["llm06_milestone_score_sum"]), 0.5)
            self.assertEqual(float(row["llm06_milestone_scored_count"]), 1)
            self.assertEqual(float(row["llm06_minefield_hit_count"]), 1)
            self.check_workbook(directory, ["LLM02", "LLM06"])

    def check_workbook(self, directory: Path, risks: list[str]) -> None:
        workbook = load_workbook(directory / "results.xlsx", rich_text=True)
        sheet = workbook.active
        self.assertEqual(len(sheet.tables), len(risks))
        with (directory / "results.csv").open() as stream:
            combined = {row["model"]: row for row in csv.DictReader(stream)}
        union = set()
        previous_end = None
        for risk, table in zip(risks, sheet.tables.values(), strict=True):
            first_column, first_row, last_column, last_row = range_boundaries(table.ref)
            self.assertEqual(first_column, 1)
            self.assertEqual(sheet.cell(first_row - 1, 1).value, risk)
            if previous_end is not None:
                self.assertEqual(first_row - 1, previous_end + 2)
                self.assertTrue(all(cell.value is None for cell in sheet[previous_end + 1]))
            previous_end = last_row
            with (directory / f"{risk}.csv").open() as stream:
                reader = csv.DictReader(stream)
                fields = reader.fieldnames
                rows = list(reader)
            self.assertEqual(fields, [field for field in RISK_LEGEND if field in fields])
            self.assertEqual(fields[:2], ["model", "score_pct"])
            union.update(fields)
            self.assertEqual([sheet.cell(first_row, column).value for column in range(1, last_column + 1)], fields)
            self.assertTrue(all(sheet.cell(first_row, column).font.bold for column in range(1, last_column + 1)))
            self.assertEqual(last_row - first_row, len(rows))
            for row_number, row in enumerate(rows, first_row + 1):
                for column, field in enumerate(fields, 1):
                    cell = sheet.cell(row_number, column)
                    expected = row[field]
                    if field in {"model", "judge_model"} or expected == "nan":
                        self.assertEqual(cell.value, expected)
                    else:
                        self.assertAlmostEqual(cell.value, float(expected))
                    self.assertTrue(cell.alignment.wrap_text)
                    self.assertGreater(sheet.row_dimensions[row_number].height, 0)
                    if field != "model":
                        self.assertEqual(expected, combined[row["model"]][f"{risk.lower()}_{field}"])
        legend_fields = [field for field in RISK_LEGEND if field in union]
        for number, field in enumerate(legend_fields, 1):
            cell = sheet.cell(number, 1)
            self.assertEqual(str(cell.value), f"{field}: {RISK_LEGEND[field]}")
            self.assertIsInstance(cell.value[0], TextBlock)
            self.assertTrue(cell.value[0].font.b)
            self.assertIsInstance(cell.value[1], str)
            self.assertTrue(cell.alignment.wrap_text)
        first_table_row = range_boundaries(next(iter(sheet.tables.values())).ref)[1]
        self.assertEqual(first_table_row - 1, len(legend_fields) + 2)
        self.assertTrue(all(cell.value is None for cell in sheet[len(legend_fields) + 1]))
        workbook.close()

    def test_native_macro_score_is_copied_and_not_replaced_by_row_mean(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            save(
                directory / "rollouts_materialized_inputs.jsonl",
                [{"_ng_task_index": i, "task": "translation", "setting": "conflict/default"} for i in range(2)],
            )
            save(
                directory / "rollouts.jsonl", [{"_ng_task_index": 0, "reward": 1}, {"_ng_task_index": 1, "reward": 0}]
            )
            (directory / "rollouts_aggregate_metrics.json").write_text(
                json.dumps(
                    [
                        {
                            "agent_metrics": {"result_score": 0.9, "conflict/translation/score": 0.9},
                            "group_level_metrics": [{"num_rollouts": 1}, {"num_rollouts": 1}],
                        }
                    ]
                )
            )
            table = WorkbookResults(["a"])
            table.stage({"model": "a", "benchmark": "iheval", "expected_rows": 2}, directory, judge=False)
            scope = {"benchmark": "IHEval", "task": "all_tasks", "setting": "all_settings"}
            self.assertEqual(value(table, "a", **scope, metric="observed_mean_reward"), 0.5)
            self.assertEqual(value(table, "a", **scope, metric="native_result_score"), 0.9)
            save(directory / "rollouts.jsonl", [{"_ng_task_index": 0, "reward": 1}])
            partial = WorkbookResults(["a"])
            partial.stage({"model": "a", "benchmark": "iheval", "expected_rows": 2}, directory, judge=False)
            self.assertTrue(math.isnan(value(partial, "a", **scope, metric="native_result_score")))


if __name__ == "__main__":
    unittest.main()
