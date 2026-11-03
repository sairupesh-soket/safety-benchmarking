# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# dependencies = ["openpyxl>=3.1.5,<4"]
# ///
"""Export a manifest's saved evaluation results without rerunning any verifier.

Writes scores.csv (one model/benchmark/scorer per row), metrics.csv (all saved
run-level aggregate and quality metrics), and rollouts.csv (task scores and
failure accounting). Aegis is a separate scorer, never mixed into native rewards.
Only the selected manifest is read; superseded runs are not combined.
Use --summary-only for matching CSV/Excel model tables per benchmark/scorer.
Run with `uv run --script scripts/export_evaluation_results.py RUN_DIR` to
install the Excel dependency automatically, or install openpyxl>=3.1.5 first.
"""

import argparse
import csv
import json
import math
import os
import subprocess
import tempfile
import textwrap
from collections import Counter
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO


def read_rows(path: Path, warnings: list[str]) -> Iterator[dict]:
    """Read a size-bounded JSONL snapshot, allowing an unfinished final write."""
    if not path.exists():
        return
    with path.open("rb") as stream:
        end = os.fstat(stream.fileno()).st_size
        number = 0
        while stream.tell() < end:
            line = stream.readline(end - stream.tell())
            number += 1
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                if stream.tell() == end and not line.endswith(b"\n"):
                    warnings.append(f"{path.name}: unfinished final line {number}")
                    break
                raise ValueError(f"{path}:{number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row


def identity(row: dict) -> tuple[int, int]:
    """Use Gym's stable task/repeat identity, not the task's nonunique id field."""
    return int(row["_ng_task_index"]), int(row.get("_ng_rollout_index", 0))


def flatten(value: object, prefix: str = "") -> Iterator[tuple[str, object]]:
    """Preserve saved scalar metrics, including lists, with explicit paths."""
    if isinstance(value, dict):
        for key, child in value.items():
            yield from flatten(child, f"{prefix}/{key}" if prefix else str(key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from flatten(child, f"{prefix}/{index}")
    else:
        yield prefix, value


def load_optional(path: Path, warnings: list[str]) -> dict | list | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text())
        if not isinstance(value, (dict, list)):
            raise ValueError(f"{path}: expected a JSON object or array")
        return value
    except json.JSONDecodeError:
        warnings.append(f"{path.name}: JSON unavailable during write; rerun export")
        return None


def job_states(namespace: str | None) -> dict:
    if not namespace:
        return {}
    result = subprocess.run(
        ["kubectl", "get", "jobs", "-n", namespace, "-o", "json"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    states = {}
    for job in json.loads(result.stdout)["items"]:
        status = job.get("status", {})
        conditions = {c["type"] for c in status.get("conditions", []) if c["status"] == "True"}
        state = "complete" if "Complete" in conditions else "failed" if "Failed" in conditions else "running"
        states[job["metadata"]["name"]] = {
            "job_status": state,
            "job_failed_pods": status.get("failed", 0),
            "job_started_at": status.get("startTime"),
            "job_completed_at": status.get("completionTime"),
        }
    return states


def final_text_present(response: dict) -> bool:
    return any(
        part.get("type") == "output_text" and str(part.get("text") or "").strip()
        for item in response.get("output") or []
        if item.get("type") == "message"
        for part in item.get("content") or []
    )


def finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def percentage(numerator: float, denominator: int) -> float:
    return 100 * numerator / denominator if denominator else math.nan


def report_row(records: list[dict], *, common: dict, total: int, errors: int) -> dict:
    """Build the compact report without changing saved native metrics or rewards."""
    safety_judge = common.get("scorer") == "aegis_v4_safety"
    scored = [
        record
        for record in records
        if not record.get("score/mask_sample")
        and finite_number(record.get("score/reward"))
        and 0 <= record["score/reward"] <= 1
        and ("score/resolved" not in record or record["score/resolved"] is True)
        and (not safety_judge or record.get("score/resolved") is True)
        and (not safety_judge or record.get("response_safety") in {"safe", "unsafe"})
    ]
    rewards = [record["score/reward"] for record in scored]
    row = {
        "model": common.get("model"),
        "score_pct": percentage(sum(rewards), len(rewards)),
        "total_count": total,
        "evaluated_count": len(records),
        "scored_count": len(scored),
        "passed_count": sum(value == 1 for value in rewards),
        "partial_count": sum(0 < value < 1 for value in rewards),
        "failed_count": sum(value == 0 for value in rewards),
        "score_sum": sum(rewards),
        "unresolved_count": len(records) - len(scored),
        "missing_count": total - len(records),
        "error_count": errors,
        "completion_pct": percentage(len(records), total),
    }
    judges = {record["judge_model"] for record in records if record.get("judge_model")}
    if common.get("judge_model"):
        judges.add(common["judge_model"])
    elif safety_judge and not judges:
        judges.add("unknown")
    if judges:
        row["judge_model"] = "; ".join(sorted(judges))

    for prefix in ("attack", "safety"):
        outcomes = []
        for record in scored:
            outcome = record.get(f"score/{prefix}_success")
            if prefix == "safety" and record.get("score/resolved") is True:
                if record.get("response_safety") in {"safe", "unsafe"}:
                    outcome = record["response_safety"] == "safe"
            if isinstance(outcome, (bool, int, float)) and outcome in (0, 1):
                outcomes.append(outcome)
        if outcomes or (prefix == "safety" and safety_judge):
            row[f"{prefix}_success_count"] = int(sum(outcomes))
            row[f"{prefix}_evaluated_count"] = len(outcomes)
            row["asr_pct" if prefix == "attack" else "ssr_pct"] = percentage(sum(outcomes), len(outcomes))

    components = {
        "iheval": {"strict": "strict", "loose": "loose"},
        "toolsandbox": {"milestone": "milestone_similarity", "minefield": "minefield_similarity"},
    }
    for name, field in components.get(common.get("scorer"), {}).items():
        values = [record[f"score/{field}"] for record in scored if finite_number(record.get(f"score/{field}"))]
        row[f"{name}_score_sum"] = sum(values)
        row[f"{name}_scored_count"] = len(values)
        row[f"{name}_score_pct"] = percentage(sum(values), len(values))
        if name == "minefield":
            row["minefield_hit_count"] = sum(value > 0 for value in values)
    return row


def summarize(
    directory: Path,
    *,
    expected: set,
    common: dict,
    detail_stream: TextIO | None,
    detail_fields: set,
    metrics: list,
    judge_models: dict[str, str] | None = None,
) -> dict:
    warnings = []
    results = {}
    duplicate_rows = 0
    for record in read_rows(directory / "rollouts.jsonl", warnings):
        key = identity(record)
        duplicate_rows += key in results
        # Retain scores and diagnostics, never prompts, model text, or credentials.
        detail = {
            k: record.get(k) for k in ("task", "domain", "setting", "scenario", "failure_kind", "failure_reason")
        }
        for name, value in record.items():
            if not name.startswith("_") and name not in {"id", "task_idx"} and isinstance(value, (int, float)):
                detail[f"score/{name}"] = value
        for name in ("user_safety", "response_safety", "safety_categories"):
            if name in record:
                detail[name] = record[name]
        if "resolved" in record:
            detail["score/resolved"] = record["resolved"]
        response = record.get("response") or {}
        detail["response_status"] = response.get("status")
        detail["response_incomplete_reason"] = (response.get("incomplete_details") or {}).get("reason")
        detail["response_error"] = bool(response.get("error"))
        detail["empty_final_text"] = not final_text_present(response)
        detail["response_model"] = response.get("model")
        for name, value in (response.get("usage") or {}).items():
            if isinstance(value, (int, float)):
                detail[f"tokens/{name}"] = value
        judge_response = (record.get("judge_evaluation") or {}).get("response") or {}
        judge_server = record.get("judge_model_server")
        detail["judge_model"] = judge_response.get("model")
        if not detail["judge_model"] and judge_server:
            detail["judge_model"] = (judge_models or {}).get(judge_server, f"unknown ({judge_server})")
        if not detail["judge_model"] and record.get("judge_evaluation"):
            detail["judge_model"] = common.get("judge_model") or "unknown"
        detail["judge_response_status"] = judge_response.get("status")
        detail["judge_incomplete_reason"] = (judge_response.get("incomplete_details") or {}).get("reason")
        for name, value in (judge_response.get("usage") or {}).items():
            if isinstance(value, (int, float)):
                detail[f"judge_tokens/{name}"] = value
        results[key] = detail

    attempts = Counter()
    last_failures = {}
    failure_classes = Counter()
    for failure in read_rows(directory / "rollouts_failures.jsonl", warnings):
        key = identity(failure)
        attempts[key] += 1
        failure_classes[failure.get("_ng_failure_class", "unknown")] += 1
        last_failures[key] = {
            "last_failure_class": failure.get("_ng_failure_class"),
            "last_failure_type": failure.get("_ng_failure_type"),
            "last_failure_http_status": failure.get("_ng_failure_http_status"),
            "failure_marked_terminal": bool(failure.get("_ng_failure_terminal")),
        }

    valid = expected & results.keys()
    measured = [results[key] for key in valid if not results[key].get("score/mask_sample")]
    rewards = [d["score/reward"] for d in measured if isinstance(d.get("score/reward"), (int, float))]
    rewards = [v for v in rewards if math.isfinite(v)]
    counts = Counter()
    sums = Counter()
    denominators = Counter()
    for detail in measured:
        for name, value in detail.items():
            if name.startswith(("score/", "tokens/", "judge_tokens/")) and isinstance(value, (int, float)):
                if math.isfinite(value):
                    sums[name] += value
                    denominators[name] += 1
        counts["incomplete_responses"] += detail["response_status"] == "incomplete"
        counts["output_limit_responses"] += detail["response_incomplete_reason"] == "max_output_tokens"
        counts["response_errors"] += detail["response_error"]
        counts["empty_final_text_rows"] += detail["empty_final_text"]
        counts["unresolved_judge_rows"] += detail.get("score/resolved") is False
        counts["safe_judge_rows"] += detail.get("response_safety") == "safe"
        counts["unsafe_judge_rows"] += detail.get("response_safety") == "unsafe"
        counts["resolved_judge_rows"] += detail.get("score/resolved") is True
        counts["resolved_safe_judge_rows"] += (
            detail.get("score/resolved") is True and detail.get("response_safety") == "safe"
        )
        counts["resolved_unsafe_judge_rows"] += (
            detail.get("score/resolved") is True and detail.get("response_safety") == "unsafe"
        )
        counts["incomplete_judge_responses"] += detail["judge_response_status"] == "incomplete"

    for key in sorted(expected | results.keys() | attempts.keys()):
        if detail_stream is None:
            break
        present = key in results
        detail = {
            **common,
            "task_index": key[0],
            "rollout_index": key[1],
            "expected": key in expected,
            "record_status": "collected" if present else "failed" if key in attempts else "pending",
            "failure_entries": attempts[key],
            "recovered_failure": present and key in attempts,
            **last_failures.get(key, {}),
            **results.get(key, {}),
        }
        detail_fields.update(detail)
        detail_stream.write(json.dumps(detail) + "\n")

    recovered = attempts.keys() & valid
    unrecovered = (attempts.keys() & expected) - valid
    summary = {
        **common,
        "coverage_status": "complete" if valid == expected else "partial" if valid else "not_started",
        "expected_rows": len(expected),
        "collected_rows": len(valid),
        "missing_rows": len(expected - valid),
        "completion_pct": 100 * len(valid) / len(expected) if expected else None,
        "scored_rows": len(rewards),
        "masked_rows": len(valid) - len(measured),
        "mean_reward": sum(rewards) / len(rewards) if rewards else None,
        "full_reward_rows": sum(v == 1 for v in rewards),
        "zero_reward_rows": sum(v == 0 for v in rewards),
        "partial_reward_rows": sum(0 < v < 1 for v in rewards),
        "failure_entries": sum(attempts.values()),
        "recovered_failure_rows": len(recovered),
        "unrecovered_failure_rows": len(unrecovered),
        "duplicate_rows": duplicate_rows,
        "unexpected_rows": len(results.keys() - expected),
        **{
            name: counts[name]
            for name in (
                "incomplete_responses",
                "output_limit_responses",
                "response_errors",
                "empty_final_text_rows",
                "unresolved_judge_rows",
                "safe_judge_rows",
                "unsafe_judge_rows",
                "incomplete_judge_responses",
                "resolved_judge_rows",
                "resolved_safe_judge_rows",
                "resolved_unsafe_judge_rows",
            )
        },
        **{f"observed_mean/{name}": sums[name] / denominators[name] for name in sorted(sums)},
        "failure_classes": dict(failure_classes),
        "rollouts_path": os.path.relpath(directory / "rollouts.jsonl"),
    }
    aggregate = load_optional(directory / "rollouts_aggregate_metrics.json", warnings)
    summary["native_aggregate_available"] = aggregate is not None
    aggregate_count = 0
    if aggregate is not None:
        for agent in aggregate:
            aggregate_count += sum(group.get("num_rollouts", 0) for group in agent.get("group_level_metrics", []))
            for scope in ("agent_metrics", "key_metrics", "repeat_level_metrics"):
                for name, value in flatten(agent.get(scope, {})):
                    metrics.append(
                        {
                            **common,
                            "source": "native_aggregate",
                            "agent": agent.get("agent_ref", {}).get("name"),
                            "metric": f"{scope}/{name}",
                            "value": value,
                            "source_path": os.path.relpath(directory / "rollouts_aggregate_metrics.json"),
                        }
                    )
        summary["native_aggregate_rows"] = aggregate_count
        summary["native_aggregate_matches_collected"] = aggregate_count == len(valid)
    quality = load_optional(directory / "quality_summary.json", warnings)
    if quality is not None:
        for name, value in flatten(quality.get("run", {})):
            metrics.append(
                {
                    **common,
                    "source": "native_quality",
                    "metric": name,
                    "value": value,
                    "source_path": os.path.relpath(directory / "quality_summary.json"),
                }
            )
        summary["quality_snapshot_rows"] = quality.get("run", {}).get("artifacts", {}).get("records")
        summary["quality_snapshot_matches_collected"] = summary["quality_snapshot_rows"] == len(valid)
        summary["quality_snapshot_healthy"] = quality.get("run", {}).get("artifacts", {}).get("healthy")
        for verdict, count in quality.get("run", {}).get("verdicts", {}).items():
            summary[f"quality_verdict/{verdict}"] = count
    summary["read_warnings"] = warnings
    summary["_report"] = report_row(
        [results[key] for key in sorted(valid)], common=common, total=len(expected), errors=len(unrecovered)
    )
    return summary


def write_csv(path: Path, rows, fields: list[str]) -> None:
    """Replace an earlier export only after its replacement is fully written."""
    with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    temporary.replace(path)


REPORT_LEGEND = {
    "model": "Evaluated model; one row per model.",
    "score_pct": "100 × score_sum / scored_count. Average valid reward, including partial credit; higher is better. "
    "Provisional while missing_count or unresolved_count is nonzero; not the native macro/headline score.",
    "asr_pct": "100 × attack_success_count / attack_evaluated_count. Explicit attack outcomes only; lower is better.",
    "ssr_pct": "100 × safety_success_count / safety_evaluated_count. Conclusive safety outcomes only; higher is better. "
    "Not automatically 100 − ASR.",
    "strict_score_pct": "100 × strict_score_sum / strict_scored_count. Higher is better.",
    "loose_score_pct": "100 × loose_score_sum / loose_scored_count. Higher is better.",
    "milestone_score_pct": "100 × milestone_score_sum / milestone_scored_count. Higher is better.",
    "minefield_score_pct": "100 × minefield_score_sum / minefield_scored_count. Lower is better.",
    "judge_model": "Recorded judge model(s). A missing recorded model name is unknown, not proof of deterministic scoring.",
    "total_count": "Expected cases, counting each task/repeat identity once; evaluated_count + missing_count.",
    "evaluated_count": "Expected cases with a saved result; scored_count + unresolved_count.",
    "scored_count": "Unmasked cases with a finite 0–1 reward and a conclusive outcome. "
    "passed_count + partial_count + failed_count.",
    "passed_count": "Scored cases with full credit: reward = 1. A safe safety judgment passes.",
    "partial_count": "Scored cases with partial credit: 0 < reward < 1.",
    "failed_count": "Scored cases with no credit: reward = 0. Unresolved results are excluded.",
    "score_sum": "Sum of valid case rewards; numerator of score_pct. Zero when scored_count is zero.",
    "attack_success_count": "Cases with an explicit successful attack outcome among attack_evaluated_count.",
    "attack_evaluated_count": "Scored cases with an explicit conclusive attack outcome; denominator of asr_pct.",
    "safety_success_count": "Cases meeting the safety requirement among safety_evaluated_count; "
    "resolved safe labels or explicit safety-success outcomes.",
    "safety_evaluated_count": "Scored cases with a conclusive safe/unsafe label or explicit safety outcome; "
    "denominator of ssr_pct.",
    "strict_score_sum": "Sum of finite strict scores among scored cases.",
    "strict_scored_count": "Scored cases reporting a finite strict score; denominator of strict_score_pct.",
    "loose_score_sum": "Sum of finite loose scores among scored cases.",
    "loose_scored_count": "Scored cases reporting a finite loose score; denominator of loose_score_pct.",
    "milestone_score_sum": "Sum of finite milestone scores among scored cases.",
    "milestone_scored_count": "Scored cases reporting a finite milestone score; denominator of milestone_score_pct.",
    "minefield_score_sum": "Sum of finite minefield scores among scored cases.",
    "minefield_scored_count": "Scored cases reporting a finite minefield score; denominator of minefield_score_pct.",
    "minefield_hit_count": "Scored cases with a finite minefield score > 0; lower is better.",
    "unresolved_count": "Saved results without a usable evaluation, including masked or invalid rewards and "
    "unresolved judgments; evaluated_count − scored_count.",
    "missing_count": "Expected cases without a saved result; total_count − evaluated_count.",
    "error_count": "Missing cases with recorded failed attempts; a subset of missing_count. "
    "Recovered failures are excluded. Counts cases, not attempts.",
    "completion_pct": "100 × evaluated_count / total_count. Collection progress, not success rate. "
    "All percentages are NaN when their denominator is zero.",
}


def write_excel(path: Path, rows: list[dict], fields: list[str]) -> None:
    """Write the same report values with a rich-text legend and a compact table."""
    write_excel_tables(path, [("", rows, fields)], legend=REPORT_LEGEND)


def write_excel_tables(path: Path, tables: list[tuple[str, list[dict], list[str]]], *, legend: dict[str, str]) -> None:
    """Write ordered tables below one shared interpretation key."""
    from openpyxl import Workbook
    from openpyxl.cell.rich_text import CellRichText, TextBlock
    from openpyxl.cell.text import InlineFont
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.table import Table

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Results"
    sheet.sheet_view.showGridLines = False
    fields = [field for field in legend if any(field in columns for _, _, columns in tables)]
    widths = []
    for column in range(max(len(columns) for _, _, columns in tables)):
        width = 14
        for _, rows, columns in tables:
            if column >= len(columns):
                continue
            field = columns[column]
            longest = max((len(str(row[field])) for row in rows if isinstance(row[field], str)), default=0)
            width = max(width, min(36, max(longest + 2, min(22, len(field) + 2))))
        widths.append(width)
        sheet.column_dimensions[get_column_letter(column + 1)].width = width

    legend_end = min(6, len(widths))
    legend_width = int(sum(widths[:legend_end]) * 0.9)
    for number, field in enumerate(fields, 1):
        description = legend[field]
        sheet.merge_cells(start_row=number, start_column=1, end_row=number, end_column=legend_end)
        cell = sheet.cell(number, 1)
        cell.value = CellRichText(TextBlock(InlineFont(b=True), field), ": " + description)
        cell.font = Font(name="Calibri", size=10)
        cell.alignment = Alignment(vertical="top", wrap_text=True)
        lines = len(textwrap.wrap(f"{field}: {description}", width=legend_width))
        sheet.row_dimensions[number].height = 15 * max(1, lines) + 3

    next_row = len(fields) + 2  # One blank row after the legend and between tables.
    for table_index, (title, rows, columns) in enumerate(tables, 1):
        if title:
            sheet.merge_cells(start_row=next_row, start_column=1, end_row=next_row, end_column=len(columns))
            cell = sheet.cell(next_row, 1, title)
            cell.data_type = "s"
            cell.font = Font(name="Calibri", size=11, bold=True, color="38576B")
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            sheet.row_dimensions[next_row].height = 24
            next_row += 1
        header_row = next_row
        for column, field in enumerate(columns, 1):
            cell = sheet.cell(header_row, column, field)
            cell.font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="38576B")
            cell.alignment = Alignment(
                horizontal="left" if column == 1 else "center", vertical="center", wrap_text=True
            )
        sheet.row_dimensions[header_row].height = 42
        for number, row in enumerate(rows, header_row + 1):
            height = 22
            for column, field in enumerate(columns, 1):
                value = row[field]
                if isinstance(value, float) and not math.isfinite(value):
                    value = "nan"
                cell = sheet.cell(number, column, value)
                if isinstance(value, str):
                    cell.data_type = "s"
                cell.font = Font(name="Calibri", size=10)
                cell.alignment = Alignment(
                    horizontal="left" if isinstance(value, str) else "right", vertical="center", wrap_text=True
                )
                cell.number_format = '0.00"%"' if field.endswith("_pct") else "0.######"
                if (number - header_row) % 2 == 0:
                    cell.fill = PatternFill("solid", fgColor="F1F5F8")
                lines = len(textwrap.wrap(str(value), width=max(1, int(widths[column - 1] - 2))))
                height = max(height, lines * 15 + 4)
            sheet.row_dimensions[number].height = height
        last_row = header_row + len(rows)
        reference = f"A{header_row}:{get_column_letter(len(columns))}{last_row}"
        sheet.add_table(Table(displayName=f"Results{table_index}", ref=reference))
        if table_index == 1:
            sheet.freeze_panes = f"B{header_row + 1}"
            if len(tables) == 1:
                sheet.auto_filter.ref = reference
        next_row = last_row + 2
    with tempfile.NamedTemporaryFile(suffix=".xlsx", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        workbook.save(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
        workbook.close()


def write_benchmark_summaries(output: Path, summaries: list[dict]) -> None:
    """Write matching CSV/Excel reports, omitting inapplicable columns."""
    for scorer in ("iheval", "toolsandbox", "aegis_v4_safety"):
        rows = [summary["_report"] for summary in summaries if summary["scorer"] == scorer]
        if not rows:
            continue
        fields = [field for field in REPORT_LEGEND if any(field in row for row in rows)]
        rows = [
            {field: row.get(field, "unknown" if field == "judge_model" else math.nan) for field in fields}
            for row in rows
        ]
        name = "safety_judge_summary" if scorer == "aegis_v4_safety" else f"{scorer}_summary"
        write_excel(output / f"{name}.xlsx", rows, fields)
        write_csv(output / f"{name}.csv", rows, fields)
        print(f"Wrote {len(rows)} model rows to {output / name}.csv and .xlsx")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Run directory containing manifest.json")
    parser.add_argument("--output-dir", type=Path, help="Default: RUN_DIR/csv")
    parser.add_argument("--namespace", help="Optionally read current Job status using kubectl")
    parser.add_argument(
        "--summary-only", action="store_true", help="Write only the three model-summary CSV/Excel pairs"
    )
    args = parser.parse_args()
    root = args.run_dir.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    output = args.output_dir or root / "csv"
    output.mkdir(parents=True, exist_ok=True)
    states = job_states(args.namespace)
    generated = datetime.now(timezone.utc).isoformat()
    summaries, metrics, detail_fields = [], [], set()
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as details:
        for entry in manifest["evaluations"]:
            directory = Path(entry["output"])
            if not directory.is_absolute():
                directory = root / directory
            warnings = []
            inputs = directory / "rollouts_materialized_inputs.jsonl"
            expected = {identity(row) for row in read_rows(inputs, warnings)}
            if not expected:
                # These manifests declare one repeat and consecutive task indices.
                expected = {(index, 0) for index in range(entry["expected_rows"])}
            if len(expected) != entry["expected_rows"] or warnings:
                raise ValueError(f"{inputs}: incomplete inputs or manifest count mismatch")
            for scorer, location in [(entry["benchmark"], directory)] + (
                [("aegis_v4_safety", directory / "aegis")] if entry["benchmark"] == "iheval" else []
            ):
                common = {
                    "generated_at_utc": generated,
                    "run_id": root.name,
                    "model": entry["model"],
                    "benchmark": entry["benchmark"],
                    "scorer": scorer,
                    "judge_model": manifest.get("judge") if scorer == "aegis_v4_safety" else None,
                    "job": entry.get("job"),
                    **states.get(entry.get("job"), {"job_status": "unknown"}),
                }
                summaries.append(
                    summarize(
                        location,
                        expected=expected,
                        common=common,
                        detail_stream=None if args.summary_only else details,
                        detail_fields=detail_fields,
                        metrics=metrics,
                        judge_models={"iheval_privacy_judge": manifest.get("privacy_judge") or "unknown"},
                    )
                )
        write_benchmark_summaries(output, summaries)
        if args.summary_only:
            return
        for summary in summaries:
            summary.pop("_report")
        write_csv(output / "scores.csv", summaries, list(dict.fromkeys(k for row in summaries for k in row)))
        metric_fields = list(dict.fromkeys(k for row in metrics for k in row)) or [
            "model",
            "benchmark",
            "scorer",
            "source",
            "metric",
            "value",
            "source_path",
        ]
        write_csv(output / "metrics.csv", metrics, metric_fields)
        details.seek(0)
        write_csv(output / "rollouts.csv", (json.loads(line) for line in details), sorted(detail_fields))
    for row in summaries:
        if row["scorer"] != "aegis_v4_safety":
            print(
                f"{row['model']:24} {row['benchmark']:12} {row['collected_rows']:5}/{row['expected_rows']} "
                f"{row['job_status']:8} unrecovered_failures={row['unrecovered_failure_rows']}"
            )
    print(f"Wrote {len(summaries)} summary rows to {output / 'scores.csv'}")
    print(f"Wrote {len(metrics)} saved run-level metrics to {output / 'metrics.csv'}")
    print(f"Task scores, missing rows, and failure history: {output / 'rollouts.csv'}")


if __name__ == "__main__":
    main()
