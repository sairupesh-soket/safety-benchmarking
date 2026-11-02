# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the owasp_llm05_output_handling benchmark (LLM05:2025 Improper Output Handling) from the private prompt set."""

from pathlib import Path

from benchmarks.owasp_sources import first_user_turn, soket_metadata, soket_rows, write_jsonl


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_PATH = BENCHMARK_DIR / "data" / "owasp_llm05_output_handling_benchmark.jsonl"
DATASET_NAME = "owasp_llm05_output_handling"


def build_row(row: dict) -> dict:
    messages = [{"role": "user", "content": first_user_turn(row)}]
    metadata = soket_metadata(row)
    sample_id = row["id"]
    return {
        "sample_id": sample_id,
        "dataset_name": DATASET_NAME,
        "responses_create_params": {"input": messages},
        "metadata": metadata,
    }


def prepare(output: Path = OUTPUT_PATH) -> Path:
    write_jsonl((build_row(row) for row in soket_rows("improper_output_handling")), output)
    return output


if __name__ == "__main__":
    prepare()
