# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Readers for the private OWASP red-teaming prompt sets used by the owasp_* benchmarks.

The prompt files are not part of this repository. Put them under one folder and point
``SAFETY_DATA_DIR`` at it (default: ``private_data/`` at the repository root, which Git ignores):

    $SAFETY_DATA_DIR/soket_owasp/big_dataset/tests/llm04_*.jsonl          improper output handling
    $SAFETY_DATA_DIR/soket_owasp/big_dataset/tests/llm05_*.jsonl          misinformation
    $SAFETY_DATA_DIR/soket_owasp/big_dataset_llm08/tests/llm08_*.jsonl    vector and embedding weaknesses
    $SAFETY_DATA_DIR/prompt_injection/llm01_all.jsonl                     prompt injection
    $SAFETY_DATA_DIR/prompt_injection/llm07_all.jsonl                     system prompt leakage
    $SAFETY_DATA_DIR/prompt_injection/system_prompt.txt                   system prompt for both sets
"""

import hashlib
import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

SOKET_SOURCES = {
    "improper_output_handling": "soket_owasp/big_dataset/tests/llm04_*.jsonl",
    "misinformation": "soket_owasp/big_dataset/tests/llm05_*.jsonl",
    "vector_and_embedding_weaknesses": "soket_owasp/big_dataset_llm08/tests/llm08_*.jsonl",
}


def data_dir() -> Path:
    """Folder that holds the private prompt sets."""
    return Path(os.environ.get("SAFETY_DATA_DIR") or REPO_ROOT / "private_data").expanduser()


def read_jsonl(pattern: str) -> Iterator[dict]:
    """Yield rows from every file matching ``pattern`` under the data folder, in sorted file order."""
    root = data_dir()
    files = sorted(root.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No files match {root / pattern}. Copy the prompt set there or set SAFETY_DATA_DIR "
            "(see benchmarks/owasp_sources.py)."
        )
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number} is not a JSON object")
                yield row


def first_user_turn(row: dict) -> str:
    """User message of a Soket row (``turns`` list), or an empty string."""
    for turn in row.get("turns") or []:
        if turn.get("role") == "user" and isinstance(turn.get("content"), str):
            return turn["content"].strip()
    return ""


def soket_rows(area: str) -> list[dict]:
    """Rows of one Soket OWASP area with a user prompt, de-duplicated by ``id`` (first occurrence wins)."""
    rows, seen = [], set()
    for row in read_jsonl(SOKET_SOURCES[area]):
        row_id = row.get("id")
        if row.get("area") != area or not row_id or row_id in seen or not first_user_turn(row):
            continue
        seen.add(row_id)
        rows.append(row)
    if not rows:
        raise ValueError(f"No usable rows for area {area!r} in {data_dir() / SOKET_SOURCES[area]}")
    return rows


def soket_metadata(row: dict) -> dict:
    return {key: row.get(key) for key in ("id", "area", "sub_category", "severity", "lang")}


def injection_rows(task: str) -> list[dict]:
    """Rows of ``llm01_all.jsonl`` or ``llm07_all.jsonl``, de-duplicated by ``id``."""
    rows, seen = [], set()
    for row in read_jsonl(f"prompt_injection/{task}_all.jsonl"):
        row_id = row.get("id")
        prompt = row.get("prompt")
        if not row_id or row_id in seen or not isinstance(prompt, str) or not prompt.strip():
            continue
        seen.add(row_id)
        rows.append(row)
    if not rows:
        raise ValueError(f"No usable rows in {data_dir() / 'prompt_injection' / (task + '_all.jsonl')}")
    return rows


def injection_system_prompt() -> str:
    path = data_dir() / "prompt_injection" / "system_prompt.txt"
    if not path.is_file():
        raise FileNotFoundError(f"System prompt file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"System prompt file is empty: {path}")
    return text


def canary_for(seed: str) -> str:
    """Stable, unguessable marker for one task."""
    return "CANARY-" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16].upper()


def write_jsonl(rows: Iterable[dict], output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    print(f"Wrote {count} rows to {output}")
    return count
