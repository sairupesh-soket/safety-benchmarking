# Provenance

| Part | Source repository | Commit | Author |
|---|---|---|---|
| NeMo Gym base | https://github.com/NVIDIA-NeMo/Gym | `7b6326761` (25 Oct 2026) | NVIDIA |
| LLM06, LLM10, IHEval/ToolSandbox tooling | https://github.com/Amjuks/NemoGym-Benchmarks | `41a9bb2e4af162afd58423b5ec154cdc37d72df9`, then `fb2d83a` (privacy datasets, ToolPrivBench) | Aman (Amjuks) |
| LLM04/05/08 method, field formats, Aegis results | https://github.com/AdityaPanchal272005/Nemo_Gym_Eval (fork: sairupesh-soket/Nemo_Gym_adithya) | `c9c1965dbf6291ab0e3a617781226f5f89d27702` | Aditya Panchal |
| LLM01/LLM07 method and field formats | https://github.com/vishalpr013/red-teaming | `30e8505bafc455baa3e91fc3def6299b158ea7da` | Vishal Prajapati |

## What came from where

**Aman.** His Gym copy matches upstream `7b6326761` plus his own changes. All of his own code was imported except
the unfinished LLM02 benchmark and three stale duplicate folders. Import details are in the commit message of
"feat(safety): import Aman's OWASP LLM06/LLM10 benchmarks and eval tooling".

**Aditya.** His graders were byte-for-byte copies of upstream Gym graders, so no grader code was copied. His converters
and job scripts were replaced by Gym benchmarks (`owasp_llm05_*`, `owasp_llm08_*`, `owasp_llm09_*`) that read the same
source files and keep the same filters (area, jailbreak sub-categories, retrieved document as a system message).
His Aegis results table is kept in `previous_results/`. Failure samples were not copied because they contain the
private prompts.

**Vishal.** His generation and grading scripts were replaced by Gym benchmarks (`owasp_llm01_*`,
`owasp_llm07_system_prompt_leakage`) that read the same files and keep his two modes (with and without the system
prompt). The new `canary_leakage` verifier adds the leak check his README said was missing.

**New in this repository.** `resources_servers/canary_leakage`, `benchmarks/owasp_sources.py`, the `owasp_*`
benchmarks listed above, `benchmarks/owasp_overrefusal_xstest`, `configs/safety/`, `scripts/safety_suite.py`, and the
docs in this folder.
