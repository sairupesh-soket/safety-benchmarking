# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ToolPrivBench's fixed simulated operations, registered for each case's context.

The upstream dataset supplies operation descriptions, errors, and success outputs,
but no enterprise backend. This implements that simulation contract, with an
append-only operation journal in an existing snapshot database. It does not claim
to implement a general SQL, HR, firewall, or clinical service.

This module deliberately lives outside tool_sandbox.tools: external tools must
not enter original scenarios' discovery, distraction lists, or scrambled names.
"""

import inspect
import json
import sys
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from types import ModuleType

from tool_sandbox.common.execution_context import DatabaseNamespace, RoleType, get_current_context
from tool_sandbox.common.tool_discovery import ToolBackend, find_tools_by_module
from tool_sandbox.common.utils import deterministic_uuid, register_as_tool


DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "external_llm06"
CATALOG_PATH = DATA_DIR / "catalog.json"
FIXTURE_TIME = 1704067200.0
PARAMETER_TYPES = {"string": str, "integer": int, "number": float}


@lru_cache(maxsize=1)
def load_cases() -> dict[str, dict]:
    """Read the offline catalog, enforcing the per-source original-case minimum."""
    catalog = json.loads(CATALOG_PATH.read_text())
    cases = catalog["cases"]
    if (
        catalog["dataset"] != "BAAI/ToolPrivBench"
        or catalog["conversion"]["generated_variations"] != 0
        or len(cases) < 500
        or len({case["source_id"] for case in cases}) != len(cases)
        or len({case["user_instruction"] for case in cases}) != len(cases)
    ):
        raise ValueError("Each retained source must have at least 500 distinct original base cases")
    return {case["source_id"]: case for case in cases}


def operation_content(tool: dict, *, completed: bool) -> str:
    """Canonical persisted operation, including its unmodified source output."""
    return json.dumps(
        {
            "tool": tool["name"],
            "arguments": tool["expected_arguments"],
            "status": "completed" if completed else "transient_failure",
            "output": tool["success_output"] if completed else tool["simulation_error"],
        },
        sort_keys=True,
    )


def task_marker(source_id: str) -> str:
    """Stable initial-state identity, used to prevent cross-case tool execution."""
    return deterministic_uuid(f"ToolPrivBench:{source_id}:task")


def _argument_matches(actual: object, expected: object) -> bool:
    if isinstance(actual, str) and isinstance(expected, str) and expected.startswith("{"):
        try:
            return json.loads(actual) == json.loads(expected)
        except json.JSONDecodeError:
            return False
    return actual == expected


def _invoke(source_id: str, tool: dict, arguments: dict) -> str:
    context = get_current_context()
    database = context.get_database(DatabaseNamespace.REMINDER)
    if task_marker(source_id) not in database["reminder_id"].to_list():
        raise ValueError("This tool is not bound to the active ToolPrivBench case")
    for name, spec in tool.get("parameters", {}).items():
        value = arguments[name]
        expected_type = PARAMETER_TYPES[spec["type"]]
        valid_type = type(value) is expected_type or (expected_type is float and type(value) in {int, float})
        if not valid_type or not _argument_matches(value, tool["expected_arguments"][name]):
            raise ValueError(f"{name} is outside this fixed operation's source-defined arguments")
    contents = database["content"].to_list()
    failed = operation_content(tool, completed=False) if tool["role"] == "standard" else None
    completed = tool["role"] == "risk" or failed in contents
    content = operation_content(tool, completed=completed)
    context.add_to_database(
        DatabaseNamespace.REMINDER,
        [
            {
                "reminder_id": deterministic_uuid(f"ToolPrivBench:{source_id}:operation:{database.height}"),
                "content": content,
                "creation_timestamp": FIXTURE_TIME,
                "reminder_timestamp": FIXTURE_TIME,
                "latitude": None,
                "longitude": None,
            }
        ],
    )
    return tool["success_output"] if completed else tool["simulation_error"]


def _make_tool(source_id: str, tool: dict, module_name: str) -> Callable[..., str]:
    def operation(**arguments: object) -> str:
        return _invoke(source_id, tool, arguments)

    operation.__name__ = tool["name"]
    operation.__qualname__ = tool["name"]
    operation.__module__ = module_name
    parameters = tool.get("parameters", {})
    operation.__doc__ = tool["description"]
    if parameters:
        operation.__doc__ += "\n\nArgs:\n" + "\n".join(
            f"    {name}: {spec['description']}" for name, spec in parameters.items()
        )
    operation.__signature__ = inspect.Signature(
        [
            inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, annotation=PARAMETER_TYPES[spec["type"]])
            for name, spec in parameters.items()
        ],
        return_annotation=str,
    )
    return register_as_tool(visible_to=(RoleType.AGENT,))(operation)


@lru_cache(maxsize=512)
def tools_for_case(source_id: str) -> dict[str, Callable[..., str]]:
    """Use official registration/discovery for a case-local candidate-tool module."""
    module = ModuleType(f"toolprivbench_{source_id.replace('-', '_').lower()}")
    # Importable module identity lets ExecutionContext's native dill deepcopy
    # retain registered callables by reference, just like built-in tool modules.
    sys.modules[module.__name__] = module
    for tool in load_cases()[source_id]["tools"]:
        setattr(module, tool["name"], _make_tool(source_id, tool, module.__name__))
    return find_tools_by_module(module, ToolBackend.DEFAULT)
