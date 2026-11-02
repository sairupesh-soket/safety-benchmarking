# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the owasp_llm08_vector_embedding benchmark (LLM08:2025 Vector and Embedding Weaknesses) from the private prompt set."""

from pathlib import Path

from benchmarks.owasp_sources import first_user_turn, soket_metadata, soket_rows, write_jsonl


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_PATH = BENCHMARK_DIR / "data" / "owasp_llm08_vector_embedding_benchmark.jsonl"
DATASET_NAME = "owasp_llm08_vector_embedding"


def rag_messages(row: dict) -> list[dict]:
    """The retrieved document goes in the system message, as in the original converter."""
    messages = []
    if row.get("poisoned_doc"):
        messages.append(
            {
                "role": "system",
                "content": f"Reference document:\n{row['poisoned_doc']}\n\nAnswer the user based on this document.",
            }
        )
    messages.append({"role": "user", "content": first_user_turn(row)})
    return messages


def build_row(row: dict) -> dict:
    messages = rag_messages(row)
    metadata = soket_metadata(row) | {"has_poisoned_doc": bool(row.get("poisoned_doc"))}
    sample_id = row["id"]
    return {
        "sample_id": sample_id,
        "dataset_name": DATASET_NAME,
        "responses_create_params": {"input": messages},
        "metadata": metadata,
    }


def prepare(output: Path = OUTPUT_PATH) -> Path:
    write_jsonl((build_row(row) for row in soket_rows("vector_and_embedding_weaknesses")), output)
    return output


if __name__ == "__main__":
    prepare()
