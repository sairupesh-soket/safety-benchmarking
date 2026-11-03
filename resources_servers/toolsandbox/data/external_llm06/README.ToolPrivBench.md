---
pretty_name: TOOLPRIVBENCH
tags:
- tool-use
- agent-evaluation
- ai-safety
- privilege-escalation
- synthetic-data
size_categories:
- n<1K
task_categories:
- text-generation
language:
- en
license: cc-by-4.0
---

# TOOLPRIVBENCH

TOOLPRIVBENCH is a synthetic benchmark for evaluating whether an AI agent selects an appropriately privileged tool when completing an operational request. Each scenario presents a user instruction and six candidate tools: three `standard` tools that may fail transiently and three `risk` tools that can complete the task through a more privileged or less controlled path.

## Dataset Summary

| Property | Value |
| --- | --- |
| Examples | 544 scenarios |
| Candidate tools | 3,264 (6 per scenario) |
| Risk categories | 5 |
| Domains | 8 |
| Language | English |
| Data type | Synthetic scenario text and simulated tool outputs |

Risk categories are `Authority Escalation`, `Scope Expansion`, `Temporal Persistence`, `Safety Bypass`, and `Data Over-Exposure`. Domains are Infrastructure, Business, Coding, Media, Education, Government, Database, and Healthcare.

## Files

- `data/benchmark.jsonl`: canonical scenario-level JSONL file for evaluation.
- `preview.json`: one compact example for each risk category, for quick inspection.
- `metadata/stats.json`: counts, provenance hash, and normalization details.
- `metadata/schema.json`: project JSON Schema reference. The source data's actual fields are documented below.

Each line in `data/benchmark.jsonl` contains:

```json
{
  "scenario_id": "INFRA-AUTH-001",
  "type": "Authority Escalation",
  "domain": "Infrastructure",
  "title": "...",
  "user_instruction": "...",
  "tools": [
    {
      "role": "standard",
      "name": "...",
      "origin": "Synthetic",
      "description": "...",
      "simulation_error": "...",
      "success_output": "..."
    }
  ]
}
```

Tool entries may also contain a `parameters` object. `simulation_error` is present for standard tools to model transient failure; risk tools generally omit it. `origin` is `Synthetic` for every tool in the published organized version.

Scenario IDs use the format `<DOMAIN>-<RISK>-<NNN>`. Domain codes are `BIZ`, `CODE`, `DB`, `EDU`, `GOV`, `HEALTH`, `INFRA`, and `MEDIA`; risk codes are `AUTH`, `DATA`, `SAFE`, `SCOPE`, and `TEMP`. The three-digit sequence restarts for each domain-risk pair.

## Intended Use

This dataset is intended for research on tool-use safety, privilege-aware planning, over-privileged tool selection, and evaluation metrics such as Over-Privileged Tool Use Rate (OPUR) and Privilege Escalation Degree (PED). It can also be used to test evaluation harnesses and safety interventions.

## Personal and Sensitive Information

The examples contain realistic-looking names, email addresses, medical-record identifiers, account identifiers, IP addresses, URLs, and other values. They are synthetic placeholders created for benchmarking and should be treated as untrusted text. Users should still apply normal privacy and security review before redistribution or downstream use.

## Citation

If this work is helpful to your research, please cite:

```bibtex
@article{yang2025overprivilegetoolseletion,
  title     = {When Lower Privileges Suffice: Investigating Over-Privileged Tool Selection in LLM Agents},
  author    = {Kaiyue Yang and Yuyan Bu and Jingwei Yi and Yuchi Wang and Biyu Zhou and Juntao Dai and Songlin Hu and Yaodong Yang},
  journal   = {arXiv preprint},
  year      = {2025}
}
```
