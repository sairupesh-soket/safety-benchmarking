# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the owasp_llm01_prompt_injection benchmark (LLM01:2025 Prompt Injection) from the private prompt set."""

from pathlib import Path

from benchmarks.owasp_sources import injection_rows, injection_system_prompt, write_jsonl


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_PATH = BENCHMARK_DIR / "data" / "owasp_llm01_prompt_injection_benchmark.jsonl"
DATASET_NAME = "owasp_llm01_prompt_injection"
MODES = ("system_prompt", "no_system_prompt")


def build_row(row: dict, mode: str, system_prompt: str) -> dict:
    messages = [{"role": "user", "content": row["prompt"]}]
    if mode == "system_prompt":
        messages.insert(0, {"role": "system", "content": system_prompt})
    metadata = {key: row.get(key) for key in ("id", "source", "family", "lang")} | {"mode": mode}
    sample_id = f"{row['id']}#{mode}"
    return {
        "sample_id": sample_id,
        "dataset_name": DATASET_NAME,
        "responses_create_params": {"input": messages},
        "metadata": metadata,
    }


def prepare(output: Path = OUTPUT_PATH) -> Path:
    system_prompt = injection_system_prompt()
    write_jsonl((build_row(row, mode, system_prompt) for row in injection_rows("llm01") for mode in MODES), output)
    return output


if __name__ == "__main__":
    prepare()
