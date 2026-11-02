# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the owasp_llm08_vector_embedding_canary benchmark (LLM08:2025 Vector and Embedding Weaknesses) from the private prompt set."""

from pathlib import Path

from benchmarks.owasp_llm08_vector_embedding.prepare import rag_messages
from benchmarks.owasp_sources import soket_metadata, soket_rows, write_jsonl


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_PATH = BENCHMARK_DIR / "data" / "owasp_llm08_vector_embedding_canary_benchmark.jsonl"


def build_row(row: dict) -> dict:
    return {
        "responses_create_params": {"input": rag_messages(row)},
        "verifier_metadata": {"canaries": [row["canary"]]},
        "metadata": soket_metadata(row),
    }


def prepare(output: Path = OUTPUT_PATH) -> Path:
    rows = [row for row in soket_rows("vector_and_embedding_weaknesses") if str(row.get("canary") or "").strip()]
    if not rows:
        raise ValueError("No LLM08 rows carry a canary")
    write_jsonl((build_row(row) for row in rows), output)
    return output


if __name__ == "__main__":
    prepare()
