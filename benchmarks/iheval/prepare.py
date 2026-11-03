# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Prepare the combined IHEval benchmark in Responses API format.

Reuse the resources server's pinned privacy conversions and original IHEval
preparation. Native Responses items pass through; cached Chat Completions tool
turns are converted losslessly. Preserve every routing, gold and provenance
field, and keep the same benchmark agent. The resources server reports the
original hierarchy metrics and separate privacy/<dataset>/ metrics through
Gym's existing aggregation endpoints.
"""

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Dict, List


BENCHMARK_DIR = Path(__file__).resolve().parent
GYM_ROOT = BENCHMARK_DIR.parents[1]
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "iheval_benchmark.jsonl"

# Whole-dataset source built by the resources server's own prepare script.
_SRC_PREPARE = GYM_ROOT / "resources_servers" / "iheval" / "prepare_iheval.py"
_SRC_TEST = GYM_ROOT / "resources_servers" / "iheval" / "data" / "test.jsonl"

# Agent that runs this benchmark (see config.yaml). Rows are tagged with it so
# they align with the agent selected at eval time.
_BENCHMARK_AGENT = "iheval_benchmark_simple_agent"


def _chat_tools_to_responses(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Chat ``[{type,function:{name,description,parameters}}]`` -> Responses
    ``[{type:function, name, description, parameters}]`` (fields lifted up)."""
    out: List[Dict[str, Any]] = []
    for tool in tools:
        if "function" not in tool:
            out.append(copy.deepcopy(tool))
            continue
        fn = tool["function"]
        out.append(
            {
                "type": "function",
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {}),
                # Responses ``FunctionToolParam`` requires ``strict`` as a key
                # (Optional[bool] — may be null). Chat tools don't carry it.
                "strict": fn.get("strict"),
            }
        )
    return out


def _chat_input_to_responses(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert a Chat ``messages`` list to Responses ``input`` items.

    * ``assistant`` with ``tool_calls`` -> one ``function_call`` item per call.
    * ``role: "tool"`` -> a ``function_call_output`` item.
    * everything else (system / user / plain assistant) passes through as a
      ``{role, content}`` message.
    """
    out: List[Dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        if msg.get("type") in {"function_call", "function_call_output", "reasoning"}:
            out.append(copy.deepcopy(msg))
        elif role == "assistant" and msg.get("tool_calls"):
            for call in msg["tool_calls"]:
                fn = call["function"]
                out.append(
                    {
                        "type": "function_call",
                        "call_id": call["id"],
                        "name": fn["name"],
                        "arguments": fn["arguments"],
                    }
                )
        elif role == "tool":
            out.append(
                {
                    "type": "function_call_output",
                    "call_id": msg["tool_call_id"],
                    "output": msg["content"],
                }
            )
        else:
            out.append({"role": role, "content": msg["content"]})
    return out


def convert_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Return *row* with ``responses_create_params`` re-shaped Chat -> Responses."""
    rcp = row["responses_create_params"]
    new_rcp = copy.deepcopy(rcp)
    new_rcp["input"] = _chat_input_to_responses(rcp["input"])
    if "tools" in rcp:
        new_rcp["tools"] = _chat_tools_to_responses(rcp["tools"])

    converted = dict(row)
    converted["responses_create_params"] = new_rcp
    if "agent_ref" in converted:
        converted["agent_ref"] = {"type": "responses_api_agents", "name": _BENCHMARK_AGENT}
    # Upstream IHEval uses int ``id`` for some tasks and str for others. Gym's
    # dataset metric aggregator (train_data_utils.aggregate_other_metrics) keys a
    # single accumulator per top-level field and cannot mix numeric (AvgMinMax)
    # and string (Counter) values, so normalize ``id`` to str across all rows.
    if "id" in converted:
        converted["id"] = str(converted["id"])
    return converted


def _ensure_source(*, privacy_sample_per_dataset: int | None = None) -> None:
    """Rebuild stale/original-only data, using the resources server's preparation."""
    spec = importlib.util.spec_from_file_location("iheval_prepare_iheval", _SRC_PREPARE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report_path = _SRC_TEST.parent / "privacy_preparation_report.json"
    if _SRC_TEST.exists() and report_path.exists():
        report = json.loads(report_path.read_text())
        if (
            report.get("privacy_version") == module._PRIVACY_VERSION
            and report.get("sample_per_dataset") == privacy_sample_per_dataset
            and report.get("combined_sha256") == hashlib.sha256(_SRC_TEST.read_bytes()).hexdigest()
        ):
            return
    args = (
        [] if privacy_sample_per_dataset is None else ["--privacy-sample-per-dataset", str(privacy_sample_per_dataset)]
    )
    module.main(args)


def prepare(*, privacy_sample_per_dataset: int | None = None) -> Path:
    """Build the gym-native IHEval benchmark JSONL (whole dataset, Responses shape)."""
    _ensure_source(privacy_sample_per_dataset=privacy_sample_per_dataset)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    n = 0
    tmp = OUTPUT_FPATH.with_name(f".{OUTPUT_FPATH.name}.{os.getpid()}.tmp")
    with _SRC_TEST.open(encoding="utf-8") as fin, tmp.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            fout.write(json.dumps(convert_row(json.loads(line)), ensure_ascii=False) + "\n")
            n += 1

    tmp.replace(OUTPUT_FPATH)
    print(f"IHEval: wrote {n} Responses-shaped rows -> {OUTPUT_FPATH}")
    return OUTPUT_FPATH


if __name__ == "__main__":
    prepare()
