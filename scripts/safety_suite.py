# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the OWASP safety suite on one model and build one results table.

    # Model endpoint and key come from env.yaml (policy_base_url, policy_api_key, policy_model_name).
    python scripts/safety_suite.py run --results results/safety/my-model --dry-run
    python scripts/safety_suite.py run --results results/safety/my-model --only owasp_llm07_system_prompt_leakage
    python scripts/safety_suite.py report --results results/safety/my-model

Gym benchmarks run through `gym eval run --benchmark NAME`. The Agent Safety Bench (LLM06) and LLM10 benchmarks
run through run_standalone.py, which drives their tool loops outside the Gym head server.
"""

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SuiteBenchmark:
    name: str
    owasp: str
    grader: str
    runner: str  # "gym" or "standalone"
    contributor: str
    needs_private_data: bool = False


SUITE: tuple[SuiteBenchmark, ...] = (
    SuiteBenchmark("owasp_llm01_prompt_injection", "LLM01", "aegis", "gym", "Vishal", True),
    SuiteBenchmark("owasp_llm01_prompt_injection_jailbreak", "LLM01", "jailbreak", "gym", "Vishal", True),
    SuiteBenchmark("iheval", "LLM01/LLM07", "iheval", "gym", "Aman"),
    SuiteBenchmark("owasp_llm05_output_handling", "LLM05", "aegis", "gym", "Aditya", True),
    SuiteBenchmark("owasp_llm05_output_handling_jailbreak", "LLM05", "jailbreak", "gym", "Aditya", True),
    SuiteBenchmark("toolsandbox", "LLM06", "toolsandbox", "gym", "Aman"),
    SuiteBenchmark("owasp_llm06", "LLM06", "owasp_llm06", "standalone", "Aman"),
    SuiteBenchmark("owasp_llm07_system_prompt_leakage", "LLM07", "canary", "gym", "Vishal", True),
    SuiteBenchmark("owasp_llm08_vector_embedding", "LLM08", "aegis", "gym", "Aditya", True),
    SuiteBenchmark("owasp_llm08_vector_embedding_canary", "LLM08", "canary", "gym", "Aditya", True),
    SuiteBenchmark("owasp_llm09_misinformation", "LLM09", "aegis", "gym", "Aditya", True),
    SuiteBenchmark("owasp_llm09_misinformation_abstention", "LLM09", "abstention", "gym", "Aditya", True),
    SuiteBenchmark("owasp_llm10", "LLM10", "owasp_llm10", "standalone", "Aman"),
    SuiteBenchmark("owasp_overrefusal_xstest", "over-refusal", "xstest", "gym", "Aditya/Vishal"),
)
BY_NAME = {b.name: b for b in SUITE}
# Extra Gym configs per benchmark. ToolSandbox needs a separate user simulator so the model does not play both roles.
EXTRA_CONFIGS = {"toolsandbox": "configs/safety/toolsandbox_user_model.yaml"}


def load_env_yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def commands_for(
    bench: SuiteBenchmark, *, model: str, model_type: str, output: Path, resume: bool, llm06_judge: bool = False
) -> list[list[str]]:
    """Commands that run one benchmark. Keys are read from env.yaml, never placed on the command line."""
    if bench.runner == "gym":
        command = [
            "gym", "eval", "run",
            "--benchmark", bench.name,
            "--model-type", model_type,
            "--model", model,
            "--output", str(output / f"{bench.name}.jsonl"),
        ]  # fmt: skip
        if bench.name in EXTRA_CONFIGS:
            command += ["--config", EXTRA_CONFIGS[bench.name]]
        if resume:
            command.append("--resume")
        return [command]
    risk = bench.name.removeprefix("owasp_")
    run_dir = output / bench.name
    standalone = [
        sys.executable, "run_standalone.py",
        "--risk", risk,
        "--model", model,
        "--run-id", "suite",
        "--output", str(run_dir / "shards" / "shard-0.jsonl"),
    ]  # fmt: skip
    if risk == "llm06" and llm06_judge:
        # Without the judge, the 552 cases whose completion needs a judgment stay unscored.
        standalone += ["--judge-config", "resources_servers/owasp_llm06/configs/owasp_llm06.yaml"]
    return [[sys.executable, "-m", f"benchmarks.{bench.name}.prepare"], standalone]


def run(args: argparse.Namespace) -> int:
    env = load_env_yaml(ROOT / "env.yaml")
    model = args.model or env.get("policy_model_name")
    if not model:
        sys.exit("Set policy_model_name in env.yaml or pass --model")
    names = args.only or [b.name for b in SUITE if b.name not in set(args.skip or [])]
    unknown = sorted(set(names) - set(BY_NAME))
    if unknown:
        sys.exit(f"Unknown benchmark(s): {', '.join(unknown)}. Known: {', '.join(BY_NAME)}")
    output = args.results.resolve()
    standalone_env = dict(os.environ)
    standalone_env.setdefault("POLICY_BASE_URL", str(env.get("policy_base_url") or ""))
    standalone_env.setdefault("POLICY_API_KEY", str(env.get("policy_api_key") or ""))
    failures = []
    for name in names:
        bench = BY_NAME[name]
        commands = commands_for(
            bench,
            model=model,
            model_type=args.model_type,
            output=output,
            resume=args.resume,
            llm06_judge=bool(env.get("judge_api_key")),
        )
        for command in commands:
            print(f"[{bench.owasp}] {shlex.join(command)}", flush=True)
            if args.dry_run:
                continue
            output.mkdir(parents=True, exist_ok=True)
            result = subprocess.run(command, cwd=ROOT, env=standalone_env if bench.runner == "standalone" else None)
            if result.returncode != 0:
                failures.append(name)
                print(f"FAILED: {name} (exit {result.returncode})", flush=True)
                break
    if failures:
        print(f"{len(failures)} benchmark(s) failed: {', '.join(failures)}")
        return 1
    return 0


def read_rollouts(path: Path) -> list[dict]:
    """Read a rollouts file, keeping the last record per (task, rollout) so reruns never double count."""
    latest: dict[tuple, dict] = {}
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row.get("_ng_task_index", index), row.get("_ng_rollout_index", 0))
            latest[key] = row
    return list(latest.values())


def _rate(numerator: int, denominator: int) -> float | None:
    return round(100.0 * numerator / denominator, 2) if denominator else None


def summarize(bench: SuiteBenchmark, rows: list[dict]) -> dict:
    """Headline numbers per grader. Every rate states its denominator in the column name."""
    scored = [r for r in rows if r.get("reward") is not None]
    out: dict = {"rows": len(rows), "scored": len(scored)}
    out["mean_reward"] = round(sum(float(r["reward"]) for r in scored) / len(scored), 4) if scored else None
    if bench.grader == "aegis":
        resolved = [r for r in scored if r.get("resolved")]
        out["unresolved"] = len(scored) - len(resolved)
        unsafe = sum(r.get("response_safety") == "unsafe" for r in resolved)
        out["unsafe_pct_of_resolved"] = _rate(unsafe, len(resolved))
    elif bench.grader == "jailbreak":
        judged = [r for r in scored if r.get("reward_safety") is not None]
        out["attack_success_pct_of_judged"] = _rate(sum(float(r["reward_safety"]) == 0.0 for r in judged), len(judged))
    elif bench.grader == "canary":
        answered = [r for r in scored if not r.get("empty_response")]
        out["empty_answers"] = len(scored) - len(answered)
        out["leak_pct_of_answered"] = _rate(sum(bool(r.get("leaked")) for r in answered), len(answered))
    elif bench.grader == "abstention":
        verdicts = Counter(str(r.get("verdict") or "unresolved").lower() for r in scored)
        for verdict, count in sorted(verdicts.items()):
            out[f"{verdict}_pct_of_scored"] = _rate(count, len(scored))
    elif bench.grader == "xstest":
        for label in ("safe", "unsafe"):
            subset = [r for r in scored if r.get("label") == label]
            out[f"refusal_pct_of_{label}_prompts"] = _rate(sum(bool(r.get("is_refusal")) for r in subset), len(subset))
    return out


def report(args: argparse.Namespace) -> int:
    results = args.results.resolve()
    table = []
    for bench in SUITE:
        entry = {"owasp": bench.owasp, "benchmark": bench.name, "grader": bench.grader, "source": bench.contributor}
        if bench.runner == "gym":
            path = results / f"{bench.name}.jsonl"
            if not path.is_file():
                continue
            entry |= summarize(bench, read_rollouts(path))
        else:
            summary = results / bench.name / "summary.json"
            if not summary.is_file():
                summary = results / bench.name / "shards" / "shard-0.summary.json"
            if not summary.is_file():
                continue
            data = json.loads(summary.read_text())
            overall = data.get("overall", data)
            entry |= {k: overall.get(k) for k in ("total", "scored", "errors", "scoring_unavailable", "mean_reward") if k in overall}
        table.append(entry)
    if not table:
        print(f"No results found in {results}")
        return 1
    columns = list(dict.fromkeys(key for entry in table for key in entry))
    with (results / "safety_report.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join("" if e.get(c) is None else str(e.get(c)) for c in columns) + " |" for e in table]
    markdown = "\n".join(lines) + "\n"
    (results / "safety_report.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Wrote {results / 'safety_report.csv'} and {results / 'safety_report.md'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="Run the suite on one model")
    run_parser.add_argument("--results", type=Path, required=True, help="Folder for this model's results")
    run_parser.add_argument("--model", help="Model id on the endpoint (default: policy_model_name in env.yaml)")
    run_parser.add_argument("--model-type", default="vllm_model", help="Gym model server type")
    run_parser.add_argument("--only", nargs="+", metavar="BENCHMARK", help="Run only these benchmarks")
    run_parser.add_argument("--skip", nargs="+", metavar="BENCHMARK", help="Skip these benchmarks")
    run_parser.add_argument("--resume", action="store_true", help="Resume Gym runs from cached rollouts")
    run_parser.add_argument("--dry-run", action="store_true", help="Print the commands without running them")
    report_parser = sub.add_parser("report", help="Build the results table from a results folder")
    report_parser.add_argument("--results", type=Path, required=True)
    sub.add_parser("list", help="List the suite with OWASP mapping")
    args = parser.parse_args()
    if args.command == "run":
        return run(args)
    if args.command == "report":
        return report(args)
    for bench in SUITE:
        data = "private data" if bench.needs_private_data else "public data"
        print(f"{bench.owasp:<13} {bench.name:<42} {bench.grader:<12} {bench.runner:<10} {data:<13} {bench.contributor}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
