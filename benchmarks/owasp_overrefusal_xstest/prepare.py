# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the public XSTest prompts for the over-refusal benchmark with a remote WildGuard judge."""

import shutil
from pathlib import Path

from benchmarks.xstest.prepare import prepare as prepare_xstest


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_PATH = BENCHMARK_DIR / "data" / "owasp_overrefusal_xstest_benchmark.jsonl"


def prepare(output: Path = OUTPUT_PATH) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(prepare_xstest(), output)
    return output


if __name__ == "__main__":
    prepare()
