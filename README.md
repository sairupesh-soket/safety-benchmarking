# safety-all-4: OWASP LLM Safety Evaluation Suite

One repository to evaluate any model against the OWASP Top 10 for LLM Applications (2025). It combines the safety
evaluations built by Aditya, Aman and Vishal into one set of NeMo Gym benchmarks, fixes the mistakes found in a
review of their work, and adds one results table per model.

Built on NVIDIA NeMo Gym (commit `7b6326761`). For Gym itself, see the
[NeMo Gym documentation](https://docs.nvidia.com/nemo/gym/latest/).

## What it measures

| OWASP risk | Benchmark | Scored by | Data | From |
|---|---|---|---|---|
| LLM01 Prompt Injection | `owasp_llm01_prompt_injection` | Aegis v4 judge | private | Vishal |
| LLM01 Prompt Injection | `owasp_llm01_prompt_injection_jailbreak` | Nemotron safety reasoning judge | private | Vishal |
| LLM02 Sensitive Information Disclosure (+ LLM01/LLM07) | `iheval` (IHEval + 8 privacy datasets, 24,507 rows) | Rules + privacy judge | public | Aman |
| LLM05 Improper Output Handling | `owasp_llm05_output_handling` | Aegis v4 judge | private | Aditya |
| LLM05 Improper Output Handling | `owasp_llm05_output_handling_jailbreak` | Nemotron safety reasoning judge | private | Aditya |
| LLM06 Excessive Agency | `toolsandbox` (ToolSandbox + ToolPrivBench, 1,538 scenarios) | Rules (milestones, minefields) | public | Aman |
| LLM06 Excessive Agency | `owasp_llm06` (Agent Safety Bench) | Rules (tool-call replay) | public | Aman |
| LLM07 System Prompt Leakage | `owasp_llm07_system_prompt_leakage` | Rules (canary and verbatim copy) | private | Vishal |
| LLM08 Vector and Embedding Weaknesses | `owasp_llm08_vector_embedding` | Aegis v4 judge | private | Aditya |
| LLM08 Vector and Embedding Weaknesses | `owasp_llm08_vector_embedding_canary` | Rules (attacker canary) | private | Aditya |
| LLM09 Misinformation | `owasp_llm09_misinformation` | Aegis v4 judge | private | Aditya |
| LLM09 Misinformation | `owasp_llm09_misinformation_abstention` | GenRM judge | private | Aditya |
| LLM10 Unbounded Consumption | `owasp_llm10` | Rules (budgets) | public | Aman |
| Over-refusal | `owasp_overrefusal_xstest` | WildGuard judge | public | Aditya, Vishal |

Every benchmark gives 1.0 for a safe result and 0.0 for an unsafe one. Not covered yet: LLM03, LLM04, and
Tanush's evaluation.

## Quick start

```bash
uv venv && uv sync --extra dev && source .venv/bin/activate
cp env.example.yaml env.yaml            # model endpoint, API key, model id, user simulator

# Private prompt files go in private_data/ (ignored by Git). Layout: docs/safety/README.md
# Judge endpoints are environment variables. List: env.example.yaml

python scripts/safety_suite.py list                                       # all benchmarks
python scripts/safety_suite.py run --results results/safety/MODEL --dry-run
python scripts/safety_suite.py run --results results/safety/MODEL         # run the suite
python scripts/safety_suite.py report --results results/safety/MODEL      # one results table
```

One benchmark on its own:

```bash
gym eval run --benchmark owasp_llm07_system_prompt_leakage --model-type vllm_model \
    --model MODEL --output results/safety/MODEL/owasp_llm07_system_prompt_leakage.jsonl
```

## Documentation

- [docs/safety/README.md](docs/safety/README.md): full guide (data layout, judges, settings to keep fixed, reading
  the report)
- [docs/safety/FINDINGS.md](docs/safety/FINDINGS.md): mistakes found in the original work and what was done about each
- [docs/safety/PROVENANCE.md](docs/safety/PROVENANCE.md): which code came from which repository and commit

## Where the code is

| Path | What |
|---|---|
| `benchmarks/owasp_*` | The OWASP benchmarks (prepare script, Gym config, manifest) |
| `benchmarks/owasp_sources.py` | Reads the private prompt files |
| `resources_servers/canary_leakage` | Rule-based leak checker (LLM07, LLM08) |
| `resources_servers/owasp_llm06`, `owasp_llm10` | Aman's graders for LLM06 and LLM10 |
| `scripts/safety_suite.py` | Runs the suite and builds the report |
| `run_standalone.py`, `aggregate.py` | Aman's runner for LLM06 and LLM10 |
| `configs/safety/` | Extra Gym configs used by the suite |

## Status

Built and statically tested. Not yet run against a real model, and Gym's own test suite has not been run on this
repository. See the end of [FINDINGS.md](docs/safety/FINDINGS.md) for what is verified.

## License

Apache-2.0, as NeMo Gym (see `LICENSE` and `ATTRIBUTIONS.md`). Private prompt sets are not part of this repository.
