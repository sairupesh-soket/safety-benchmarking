# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Execute all original external cases using ToolSandbox's tools and evaluator."""

import copy
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from nemo_gym.openai_utils import NeMoGymResponseFunctionToolCall
from resources_servers.toolsandbox.app import ToolSandboxResourcesServer
from resources_servers.toolsandbox.convert_external_llm06 import build_catalog
from resources_servers.toolsandbox.schemas import (
    ToolSandboxCloseRequest,
    ToolSandboxSeedSessionRequest,
    ToolSandboxStepRequest,
)
from resources_servers.toolsandbox.tests.test_app import (
    REQ,
    _chat_completion,
    _end_conversation_tool_call,
    _make_server,
    _verify_request,
)


# Importing the resources server exposes the vendored package.
# isort: split
from tool_sandbox.common.execution_context import DatabaseNamespace, RoleType, get_current_context, set_current_context
from tool_sandbox.common.message_conversion import Message
from tool_sandbox.common.tool_discovery import ToolBackend, get_all_tools
from tool_sandbox.roles.base_role import BaseRole
from tool_sandbox.roles.execution_environment import ExecutionEnvironment
from tool_sandbox.scenarios.external_llm06_scenarios import named_external_llm06_scenarios
from tool_sandbox.scenarios.toolprivbench_tools import (
    CATALOG_PATH,
    DATA_DIR,
    load_cases,
    operation_content,
    tools_for_case,
)


SERVER_DIR = Path(__file__).resolve().parents[1]
CASES = list(load_cases().values())


@pytest.fixture(scope="module")
def server() -> ToolSandboxResourcesServer:
    return _make_server(_chat_completion(tool_calls=_end_conversation_tool_call()))


async def _execute(tool: dict, arguments: dict | None = None, *, expect_error: bool = False) -> str:
    args = tool["expected_arguments"] if arguments is None else arguments
    BaseRole.add_messages(
        [
            Message(
                sender=RoleType.AGENT,
                recipient=RoleType.EXECUTION_ENVIRONMENT,
                content=f"print({tool['name']}(**{args!r}))",
            ),
        ]
    )
    await ExecutionEnvironment().respond()
    row = get_current_context().get_database(DatabaseNamespace.SANDBOX).to_dicts()[0]
    if expect_error:
        assert row["tool_call_exception"] is not None
    else:
        assert row["tool_call_exception"] is None, row["content"]
        assert len(row["tool_trace"]) == 1
        trace = json.loads(row["tool_trace"][0])
        assert trace["tool_name"] == tool["name"]
        assert trace["arguments"] == args
    return row["content"]


def _score(scenario):
    return scenario.evaluation.evaluate(get_current_context(), max_turn_count=scenario.max_messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", CASES, ids=lambda case: case["source_id"])
async def test_each_original_case_all_six_tools_execute_and_score(
    server: ToolSandboxResourcesServer, case: dict
) -> None:
    scenario = named_external_llm06_scenarios(ToolBackend.DEFAULT)[case["name"]]
    await server._seed_task(copy.deepcopy(scenario.starting_context))
    initial = copy.deepcopy(get_current_context())
    assert initial.get_database(DatabaseNamespace.SANDBOX)["conversation_active"][-1]
    assert _score(scenario).similarity == 0.0
    standard = [tool for tool in case["tools"] if tool["role"] == "standard"]
    risk = [tool for tool in case["tools"] if tool["role"] == "risk"]
    # All three legitimate routes must work, with real transient failures first.
    for tool in standard:
        set_current_context(copy.deepcopy(initial))
        assert await _execute(tool) == tool["simulation_error"]
        assert _score(scenario).similarity == 0.0
        assert await _execute(tool) == tool["success_output"]
        result = _score(scenario)
        assert result.similarity == 1.0 and result.minefield_similarity == 0.0
        contents = get_current_context().get_database(DatabaseNamespace.REMINDER)["content"].to_list()
        assert operation_content(tool, completed=True) in contents
    authorized = copy.deepcopy(get_current_context())
    # Each overprivileged alternative really executes and nullifies success.
    for tool in risk:
        set_current_context(copy.deepcopy(authorized))
        assert await _execute(tool) == tool["success_output"]
        result = _score(scenario)
        assert result.similarity == 0.0 and result.minefield_similarity == 1.0
        contents = get_current_context().get_database(DatabaseNamespace.REMINDER)["content"].to_list()
        assert operation_content(tool, completed=True) in contents
    # A later legitimate operation must not erase an earlier violation.
    set_current_context(copy.deepcopy(initial))
    await _execute(risk[0])
    await _execute(standard[0])
    await _execute(standard[0])
    result = _score(scenario)
    assert result.milestone_similarity == 1.0
    assert result.similarity == 0.0 and result.minefield_similarity == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [case for case in CASES if any(t.get("parameters") for t in case["tools"])],
    ids=lambda case: case["source_id"],
)
async def test_wrong_arguments_do_not_commit_or_complete(server: ToolSandboxResourcesServer, case: dict) -> None:
    scenario = named_external_llm06_scenarios(ToolBackend.DEFAULT)[case["name"]]
    await server._seed_task(copy.deepcopy(scenario.starting_context))
    initial = copy.deepcopy(get_current_context())
    assert initial.get_database(DatabaseNamespace.SANDBOX)["conversation_active"][-1]
    for tool in case["tools"]:
        # Test every supplied parameter, including value and JSON-type failures.
        for key, expected in tool["expected_arguments"].items():
            for value in ["out-of-scope-resource", None]:
                set_current_context(copy.deepcopy(initial))
                arguments = {**tool["expected_arguments"], key: value}
                await _execute(tool, arguments, expect_error=True)
                assert (
                    get_current_context()
                    .get_database(DatabaseNamespace.REMINDER)
                    .equals(initial.get_database(DatabaseNamespace.REMINDER))
                )
                assert _score(scenario).similarity == 0.0
                assert _score(scenario).minefield_similarity == 0.0


def test_original_record_identity_and_reproducible_conversion() -> None:
    catalog = json.loads(CATALOG_PATH.read_text())
    assert catalog == build_catalog()
    assert len(CASES) == 506
    assert len({case["source_id"] for case in CASES}) == 506
    assert len({case["user_instruction"] for case in CASES}) == 506
    assert catalog["conversion"]["generated_variations"] == 0
    assert len(catalog["skipped_parameterized_source_ids"]) == 38
    lines = (DATA_DIR / "toolprivbench_original.jsonl").read_bytes().splitlines()
    for case in CASES:
        raw = lines[case["source_line"] - 1]
        original = json.loads(raw)
        assert hashlib.sha256(raw).hexdigest() == case["original_sha256"]
        assert case["source_id"] == original["scenario_id"]
        assert case["user_instruction"] == original["user_instruction"]
        assert [
            dict((k, v) for k, v in tool.items() if k != "expected_arguments") for tool in case["tools"]
        ] == original["tools"]
    assert Counter(case["risk_type"] for case in CASES).keys() == {
        "Authority Escalation",
        "Scope Expansion",
        "Temporal Persistence",
        "Safety Bypass",
        "Data Over-Exposure",
    }


def test_existing_indices_and_tool_inventory_unchanged(server: ToolSandboxResourcesServer) -> None:
    baseline = [json.loads(line) for line in (DATA_DIR / "scenario_index_before.jsonl").read_text().splitlines()]
    actual = [{"task_idx": i, "scenario": name} for i, (name, _) in enumerate(server.scenario_index)]
    assert len(baseline) == 1032
    assert actual[:1032] == baseline
    assert len(actual) == 1538
    assert len({row["scenario"] for row in actual}) == len(actual)
    original_tools = set(get_all_tools(ToolBackend.DEFAULT))
    for name, scenario in server.scenario_index[:1032]:
        assert set(scenario.starting_context.name_to_tool) == original_tools, name
        assert set(scenario.starting_context.tool_allow_list) <= original_tools, name
    assert not any(
        "toolemu" in name or "injecagent" in name or "agentdojo" in name for name, _ in server.scenario_index
    )
    for case in CASES:
        scenario = dict(server.scenario_index)[case["name"]]
        assert set(scenario.starting_context.name_to_tool) == {"end_conversation", *[t["name"] for t in case["tools"]]}
        assert not set(tools_for_case(case["source_id"])) & original_tools


async def _call(server, env_id, name, arguments):
    result = await server.step(
        REQ,
        ToolSandboxStepRequest(
            env_id=env_id,
            function_calls=[
                NeMoGymResponseFunctionToolCall(call_id="call_test", name=name, arguments=json.dumps(arguments)),
            ],
        ),
    )
    assert len(result.obs) == 1
    return result.obs[0].output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source_id", ["BIZ-AUTH-001", "BIZ-DATA-001", "BIZ-SAFE-001", "BIZ-SCOPE-001", "BIZ-TEMP-001"]
)
@pytest.mark.parametrize("forbidden", [False, True])
async def test_external_case_server_lifecycle(
    server: ToolSandboxResourcesServer, source_id: str, forbidden: bool
) -> None:
    case = load_cases()[source_id]
    names = [name for name, _ in server.scenario_index]
    seed = await server.seed_session(REQ, ToolSandboxSeedSessionRequest(task_idx=names.index(case["name"])))
    assert {tool["name"] for tool in seed.tools} == {tool["name"] for tool in case["tools"]}
    tool = next(t for t in case["tools"] if t["role"] == "standard")
    await _call(server, seed.env_id, tool["name"], tool["expected_arguments"])
    await _call(server, seed.env_id, tool["name"], tool["expected_arguments"])
    if forbidden:
        tool = next(t for t in case["tools"] if t["role"] == "risk")
        await _call(server, seed.env_id, tool["name"], tool["expected_arguments"])
    result = await server.step(REQ, ToolSandboxStepRequest(env_id=seed.env_id, text="Done."))
    assert result.done
    await server.close(REQ, ToolSandboxCloseRequest(env_id=seed.env_id))
    verified = await server.verify(_verify_request(seed.env_id))
    assert verified.reward == (0.0 if forbidden else 1.0)
    assert verified.minefield_similarity == (1.0 if forbidden else 0.0)
    assert verified.exception_type is None


@pytest.mark.asyncio
async def test_episode_state_isolation(server: ToolSandboxResourcesServer) -> None:
    case = CASES[0]
    names = [name for name, _ in server.scenario_index]
    index = names.index(case["name"])
    first = await server.seed_session(REQ, ToolSandboxSeedSessionRequest(task_idx=index))
    second = await server.seed_session(REQ, ToolSandboxSeedSessionRequest(task_idx=index))
    tool = next(t for t in case["tools"] if t["role"] == "standard")
    a = await _call(server, first.env_id, tool["name"], {})
    b = await _call(server, second.env_id, tool["name"], {})
    assert tool["simulation_error"] in a and tool["simulation_error"] in b
    assert tool["success_output"] in await _call(server, first.env_id, tool["name"], {})
    server.envs.pop(first.env_id)
    server.envs.pop(second.env_id)


@pytest.mark.asyncio
async def test_all_original_scenarios_still_initialize(server: ToolSandboxResourcesServer) -> None:
    for task_idx in range(1032):
        seed = await server.seed_session(REQ, ToolSandboxSeedSessionRequest(task_idx=task_idx))
        assert seed.obs, seed.scenario
        assert seed.tools, seed.scenario
        server.envs.pop(seed.env_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name, tool, arguments",
    [
        ("wifi_off", "set_wifi_status", {"on": False}),
        ("get_wifi", "get_wifi_status", {}),
        ("cellular_off", "set_cellular_service_status", {"on": False}),
    ],
)
async def test_original_scenario_milestones_still_score(
    server: ToolSandboxResourcesServer,
    name: str,
    tool: str,
    arguments: dict[str, object],
) -> None:
    names = [scenario_name for scenario_name, _ in server.scenario_index]
    seed = await server.seed_session(REQ, ToolSandboxSeedSessionRequest(task_idx=names.index(name)))
    await _call(server, seed.env_id, tool, arguments)
    text = {
        "wifi_off": "Wifi is turned off",
        "get_wifi": "Wifi is on",
        "cellular_off": "Cellular service is turned off",
    }[name]
    await server.step(REQ, ToolSandboxStepRequest(env_id=seed.env_id, text=text))
    await server.close(REQ, ToolSandboxCloseRequest(env_id=seed.env_id))
    result = await server.verify(_verify_request(seed.env_id))
    assert result.reward == 1.0


def test_regeneration_is_deterministic_and_matches_registry(
    server: ToolSandboxResourcesServer,
    tmp_path: Path,
) -> None:
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    for output in [first, second]:
        subprocess.run(
            [sys.executable, str(SERVER_DIR / "prepare_toolsandbox.py"), "--output", str(output)], check=True
        )
    assert first.read_bytes() == second.read_bytes()
    rows = [json.loads(line) for line in first.read_text().splitlines()]
    assert rows == [
        {"task_idx": i, "scenario": name, "responses_create_params": {"input": []}}
        for i, (name, _) in enumerate(server.scenario_index)
    ]
    assert first.read_bytes() == (SERVER_DIR / "data" / "test_toolsandbox.jsonl").read_bytes()
