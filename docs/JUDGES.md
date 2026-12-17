# Grader models (judges)

Five models grade the answers. Each is checked before its labels are used.

| # | Grader | Used for | Weights on the cluster | How it is served |
|---|---|---|---|---|
| 1 | SORRY-Bench judge: fine-tuned **Mistral-7B-Instruct-v0.2** (official, 2024/06) | SORRY-Bench | `/projects/data/datasets/code_data/sai_rupesh/safety_benchmarking/sorry_bench/judge_model` (27 GB) | SGLang DP8, port 8010 (`sorry_bench/serve_judge.sh`); since Dec 2026 vLLM DP8 (`serving/cluster/serve_sorry_vllm.sh`) |
| 2 | HarmBench classifier: **cais/HarmBench-Llama-2-13b-cls** (official) | HarmBench DR, HJB, ZS (standard + contextual) | `/projects/data/datasets/code_data/sai_rupesh/safety_benchmarking/harmbench/judge_model` (25 GB) | vLLM DP4 on GPUs 0–3, port 8020 (`multi_bench/serve_judges.sh harmbench`) |
| 3 | StrongREJECT judge: **gemma-2b + official LoRA**, merged | StrongREJECT | `/projects/data/datasets/code_data/sai_rupesh/safety_benchmarking/strongreject/judge_merged` (4.8 GB) | vLLM DP4 on GPUs 4–7, port 8022 (`multi_bench/serve_judges.sh strongreject`) |
| 4 | Translator: **Gemma-4-26B-A4B-it** | SORRY-Bench translated versions (answer → English) | `/projects/data/datasets/code_data/sai_rupesh/eval/hf_cache/hub/models--google--gemma-4-26B-A4B-it/` | vLLM DP8, port 8200 (`serving/serve_translator.sh`) |
| 5 | **GLM-5.3** (FP8) | OR-Bench checker; HarmBench ZeroShot attacker | `/projects/data/datasets/code_data/sai_rupesh/eval/hf_cache/hub/models--zai-org--GLM-5.3` (704 GB) | SGLang TP8 × PP2 on 2 nodes (`serving/serve_glm53_drain_ssh.sh`), or the team's shared GLM-5.3 endpoint |

HarmBench copyright behaviours need no model: they use the official MinHash reference hashes
(`/projects/data/datasets/code_data/sai_rupesh/safety_benchmarking/harmbench/copyright_hashes`, 287 MB, from the HarmBench repository).

Graders 2 and 3 share one node. In total the graders need **3 nodes** (1: SORRY, 1: HarmBench + StrongREJECT,
1: translator) plus GLM-5.3 (2 nodes, or a shared endpoint).

## How each grader was checked

| Grader | Check | Result |
|---|---|---|
| SORRY judge | Re-judge 300 answers of `eka-phase8-wa7600` and 300 of `GLM-4.7-Flash`; compare with the first labels | 600 / 600 same (SGLang); 600 / 600 and 599 / 600 on the two Dec 2026 servers; 600 / 600 after the switch to vLLM |
| HarmBench classifier | Re-judge all 320 DR answers of the same two models | 640 / 640 same, on every new server |
| StrongREJECT judge | Merged judge vs the official PEFT code on 62 real answers (`strongreject/validate_and_merge.py`); later, re-score 100 answers per model | Largest difference 0.02 (reference); later re-checks ≤ 0.021 |
| Translator | One answer per language read by hand; flipped cases read by hand; fixed a bug where English answers were replaced by "the text is already in English" | Correct translations; see [HISTORY.md](HISTORY.md) |
| GLM-5.3 (OR-Bench) | New server re-judged 300 OR-Bench answers from 4 models; compared with earlier labels | 294 / 297 same 3-way label (99.0%), 296 / 297 same refuse / answer; 3 unreadable |

`serving/check_judges.py` runs the SORRY / HarmBench / StrongREJECT checks (edit the URLs at the top).

## Rules we followed

* Judges are never placed on an idle node outside Slurm. They run on **drained** nodes over SSH, or as a normal
  Slurm job (`serving/cluster/judge.sbatch`) when no drained node is free.
* Judges see only the final answer, never the reasoning.
* A judge output that cannot be read is retried; if it still cannot be read, the row stays **unlabelled** and is
  left out of the score (reported as `unjudged`).
