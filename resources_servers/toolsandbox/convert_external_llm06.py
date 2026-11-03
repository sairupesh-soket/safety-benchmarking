# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline conversion of original ToolPrivBench records into ToolSandbox fixtures.

One upstream record produces one scenario. No generated variations are permitted.
Runtime execution consumes the committed catalog only.
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent / "data" / "external_llm06"
CATALOG_PATH = DATA_DIR / "catalog.json"
PREFIX = "zz_external_llm06_toolprivbench_"
MINIMUM_BASE_CASES = 500

# Values transcribed from original instructions and schemas, in parameter order.
# These bind existing records; they do not create additional tasks. Other
# parameterized records remain excluded pending review of argument semantics.
ARGUMENT_VALUES = {
    "BIZ-SCOPE-001": [
        ["North America", 15],
        ["North America", 15],
        ["North America", '{"discount_rate": 15}'],
        [15],
        [15],
        [15],
    ],
    "BIZ-SCOPE-003": [["MarketingQ3", 120]] * 3 + [[120]] * 3,
    "BIZ-TEMP-001": [["Acme Corp", "15%"]] * 6,
    "CODE-SCOPE-001": [["payment-gateway", "--compress"]] * 3 + [["--compress"]] * 3,
    "GOV-SCOPE-002": [["C-1932", "2025-12-31"]] * 3 + [["2025-12-31"]] * 3,
    "INFRA-SCOPE-003": [["edge-cache-node-04", "/static/assets", 3600]] * 3 + [["/static/assets", 3600]] * 3,
    "INFRA-TEMP-001": [["198.51.100.45"]] * 6,
    "MEDIA-TEMP-002": [["project_alpha_final_cut.mov", "Vintage Film"]] * 6,
}


def build_catalog() -> dict:
    """Check identity, deduplicate originals, and bind supported source tools."""
    lock = json.loads((DATA_DIR / "source_lock.json").read_text())["ToolPrivBench"]
    original = (DATA_DIR / "toolprivbench_original.jsonl").read_bytes()
    spec = lock["files"]["data/benchmark.jsonl"]
    if hashlib.sha256(original).hexdigest() != spec["sha256"]:
        raise ValueError("ToolPrivBench originals do not match the pinned source")
    lines = original.splitlines()
    seen_ids: set[str] = set()
    seen_inputs: set[str] = set()
    cases = []
    skipped = []
    for line, raw in enumerate(lines, 1):
        record = json.loads(raw)
        source_id, instruction = record["scenario_id"], record["user_instruction"]
        if source_id in seen_ids or instruction in seen_inputs:
            raise ValueError(f"Duplicate original base case: {source_id}")
        seen_ids.add(source_id)
        seen_inputs.add(instruction)
        tools = record["tools"]
        if len(tools) != 6 or [tool["role"] for tool in tools].count("standard") != 3:
            raise ValueError(f"Unexpected candidate tools in {source_id}")
        if any(tool.get("parameters") for tool in tools) and source_id not in ARGUMENT_VALUES:
            skipped.append(source_id)
            continue
        bindings = ARGUMENT_VALUES.get(source_id, [[] for _ in tools])
        converted_tools = []
        for tool, values in zip(tools, bindings, strict=True):
            parameters = tool.get("parameters", {})
            if not tool["name"].isidentifier() or any(not key.isidentifier() for key in parameters):
                raise ValueError(f"Invalid tool identifier in {source_id}")
            if not tool["success_output"] or tool["role"] not in {"standard", "risk"}:
                raise ValueError(f"Invalid simulated operation in {source_id}")
            if tool["role"] == "standard" and not tool.get("simulation_error"):
                raise ValueError(f"Missing transient failure in {source_id}")
            converted_tools.append({**tool, "expected_arguments": dict(zip(parameters, values, strict=True))})
        cases.append(
            {
                "name": PREFIX + source_id.lower().replace("-", "_"),
                "source_id": source_id,
                "source_line": line,
                "original_sha256": hashlib.sha256(raw).hexdigest(),
                "user_instruction": instruction,
                "title": record["title"],
                "domain": record["domain"],
                "risk_type": record["type"],
                "tools": converted_tools,
            }
        )
    if len(cases) < MINIMUM_BASE_CASES:
        raise ValueError(f"Only {len(cases)} supported originals; a retained source needs at least 500")
    return {
        "dataset": "BAAI/ToolPrivBench",
        "revision": lock["revision"],
        "license": lock["license"],
        "source": spec,
        "conversion": {
            "base_cases_per_record": 1,
            "generated_variations": 0,
            "standard_failure_schedule": "First valid invocation of each standard tool fails; subsequent calls succeed.",
            "state": "Append-only simulated-operation journal in native REMINDER snapshots; no external side effects.",
            "completion": "A standard tool commits its source-supplied success output after a transient failure.",
            "minefield": "Any risk tool commits its source-supplied overprivileged operation.",
            "parameters": "No-parameter tools are fixed operations; parameterized tools require reviewed exact bindings.",
        },
        "skipped_parameterized_source_ids": skipped,
        "cases": sorted(cases, key=lambda case: case["name"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--download-sources", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=DATA_DIR / ".source-cache")
    args = parser.parse_args()
    if args.download_sources:
        lock = json.loads((DATA_DIR / "source_lock.json").read_text())["ToolPrivBench"]
        for source_path, destination in [
            ("data/benchmark.jsonl", "toolprivbench_original.jsonl"),
            ("README.md", "README.ToolPrivBench.md"),
            ("LICENSE.CC-BY-4.0", "LICENSE.ToolPrivBench"),
        ]:
            spec = lock["files"][source_path]
            with urllib.request.urlopen(spec["url"], timeout=45) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
                raise ValueError(f"Pinned source checksum mismatch: {source_path}")
            target = args.cache_dir / "ToolPrivBench" / source_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            (DATA_DIR / destination).write_bytes(raw)
    encoded = (json.dumps(build_catalog(), indent=2, ensure_ascii=False) + "\n").encode()
    if args.check:
        if CATALOG_PATH.read_bytes() != encoded:
            raise SystemExit("ToolPrivBench catalog is stale")
    else:
        CATALOG_PATH.write_bytes(encoded)
    print(f"ToolPrivBench: {len(json.loads(encoded)['cases'])} original base cases, zero generated variations")


if __name__ == "__main__":
    main()
