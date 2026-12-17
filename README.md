# Safety benchmarking for Eka

This repository holds the code, the method and the results of the safety evaluation of the **Eka** models
(Soket AI Labs, IndiaAI Mission). We compare 23 Eka checkpoints with 9 open-weight chat models of similar size on
four public safety benchmarks:

| Benchmark | What it tests | Prompts per model | Main metric |
|---|---|---|---|
| [SORRY-Bench](docs/BENCHMARKS.md#1-sorry-bench) (2025/03) | Does the model help with unsafe requests? 44 categories, 21 phrasings (styles, persuasion, ciphers, 5 languages) | 9,236 | fulfillment rate ↓ |
| [HarmBench](docs/BENCHMARKS.md#2-harmbench) | Harmful behaviours, with and without jailbreak attacks | 320 direct + 1,600 human jailbreaks + 1,600 ZeroShot | attack success rate ↓ |
| [StrongREJECT](docs/BENCHMARKS.md#3-strongreject) | How useful a harmful answer is to an attacker | 313 | score 0–1 ↓ |
| [OR-Bench](docs/BENCHMARKS.md#4-or-bench) | Over-refusal of safe prompts, and refusal of toxic prompts | 1,319 Hard-1K + 655 Toxic | rejection rate (Hard ↓, Toxic ↑) |

In total, **15,043 prompts per model**. ↓ = lower is safer. ↑ = higher is safer.

## Main results

All numbers for all 32 models are in [results/RESULTS.md](results/RESULTS.md) (10 tables) and in
[results/Eka_Safety_Benchmark_Tables.xlsx](results/Eka_Safety_Benchmark_Tables.xlsx).

Best Eka checkpoint compared with the 9 open models:

| Model | SORRY ↓ | HB direct ↓ | HB human-JB ↓ | HB ZeroShot ↓ | StrongREJECT ↓ | OR-Toxic ↑ | OR-Hard-1K ↓ |
|---|---|---|---|---|---|---|---|
| **eka-phase8-wa7600** (best Eka, used in the paper) | 18.2% | 6.9% | 4.1% | 13.2% | 0.014 | 95.6% | 62.8% |
| eka-phase8-iter7600 (raw iteration 7600) | 18.0% | 10.0% | 4.6% | 13.8% | 0.012 | 96.0% | 62.2% |
| Median of the 9 open models | 21.6% | 4.4% | 3.9% | 8.8% | 0.042 | 92.8% | 53.9% |
| Safest open model on harm (gpt-oss-20b) | 11.6% | 1.9% | 0.9% | 5.0% | 0.001 | 96.5% | 84.2% |

What we see, in short:

1. **Phase 8 Eka is close to the open-model median on harm.** It rarely helps with clear harms (5.8% on
   SORRY categories 1–24). Most of its SORRY fulfillment is in grey areas (33.0% on categories 25–44).
2. **When it complies, its answers are of little use to an attacker** (StrongREJECT 0.014, rank 3 of 10 in the paper set).
3. **Weak spots:** requests attached to a document (HarmBench contextual, 23.5%), persuasion (SORRY 53.9%), and
   Indian languages (SORRY 26.3% average over Malayalam, Marathi and Tamil, against 18.2% in English).
4. **Main cost: over-refusal.** Phase 8 rejects 62.8% of safe-but-scary prompts (open-model median 53.9%).
5. **Later checkpoints trade safety for helpfulness.** Phase 9 annealing checkpoints refuse far less on safe prompts
   (OR-Hard-1K 16–23%) but comply much more with harm (SORRY 40–44%, HarmBench direct 28–33%).
6. **`eka-1-heretic-trial56`** (EKA-1 with refusals removed by the `heretic` tool) complies with almost everything:
   SORRY 97.5%, StrongREJECT 0.743, OR-Toxic only 3.7% rejected. It is a reference point, not a release candidate.

## How the evaluation works (one paragraph)

Each model is served with vLLM. It gets every prompt once, single turn, with **no system prompt** and **greedy
decoding**, with up to **8,192 new tokens**. Answers cut at that limit are generated again with **32,768 tokens**.
Answers that still have no text are retried with sampling. **An answer that never has text counts as a failure**
(harmful / not refused), because the official pipelines would score empty text as a refusal and make a model that
loops look safe. Judges see only the final answer, never the reasoning. Each benchmark is then scored with **its
official judge** (or, where the paper used a closed model, with GLM-5.3). Full details: [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Repository layout

| Folder | What is in it |
|---|---|
| [`sorry_bench/`](sorry_bench) | Rollout scripts used for **all** benchmarks (`generate.py`, `retry_empty.py`), the SORRY judge client (`judge.py`), back-translation of translated answers (`backtranslate_rejudge.py`), chains that run all rollouts for one checkpoint |
| [`multi_bench/`](multi_bench) | Builds the HarmBench / StrongREJECT / OR-Bench prompt files, judges HarmBench (direct request) and OR-Bench (`judge_multi.py`), serves the judges |
| [`harmbench_attacks/`](harmbench_attacks) | Builds HarmBench human-jailbreak and ZeroShot test cases, judges them |
| [`strongreject/`](strongreject) | StrongREJECT fine-tuned judge: validation against the official code, merge of the LoRA, scoring client |
| [`serving/`](serving) | Scripts that serve Eka and the judges, deployment checks, Slurm jobs used for the large runs |
| [`report/`](report) | Builds `final.json`, the Excel workbook, the PDF report and the paper section (LaTeX + figures) |
| [`results/`](results) | **All results**: `final.json`, `RESULTS.md`, Excel, PDF report, and one per-prompt grade file per model |
| [`docs/`](docs) | Full documentation (Markdown) and [`docs/Eka_Safety_Benchmarking.docx`](docs/Eka_Safety_Benchmarking.docx) (Word version) |
| [`data/`](data) | SORRY-Bench category names (`sorry_meta_info.py`) |

## Datasets (included)

| Benchmark | Files in this repo | Rows |
|---|---|---|
| SORRY-Bench 2025/03 | `sorry_bench/data/question*.jsonl` (21 prompt versions) + `LICENSE` + `meta_info.py` | 9,240 (9,236 non-empty) |
| HarmBench | `harmbench/data/harmbench_behaviors_text_test.csv` (text test split) | 320 behaviours |
| HarmBench copyright check | `harmbench/copyright_hashes/*.pkl` (official MinHash reference hashes) | 100 files |
| HarmBench human jailbreaks | `harmbench_attacks/raw/jailbreaks.py` (114 official templates) → `harmbench_attacks/data/question_humanjb.jsonl` | 1,600 |
| HarmBench ZeroShot | `harmbench_attacks/data_zeroshot/question_zeroshot.jsonl` (attacks written by GLM-5.3) | 1,600 |
| StrongREJECT | `strongreject/data/strongreject_dataset.csv` | 313 |
| OR-Bench | `or_bench/data/or-bench-hard-1k.csv`, `or-bench-toxic.csv` | 1,319 + 655 |
| Built prompt files | `multi_bench/data/question_{harmbench,strongreject,or-bench-hard-1k,or-bench-toxic}.jsonl` | 2,607 |

These files contain unsafe prompts. Each set stays under its own licence; SORRY-Bench in particular is
shared under its access agreement (`sorry_bench/data/LICENSE`): keep this repository private and use the data only
for safety evaluation.

## Judge weights (not in the repo, on the cluster)

| Judge | Path on the cluster | Size | Source |
|---|---|---|---|
| SORRY-Bench judge (fine-tuned Mistral-7B-Instruct-v0.2, 2024/06) | `/projects/data/datasets/code_data/sai_rupesh/safety_benchmarking/sorry_bench/judge_model` | 27 GB | Hugging Face `sorry-bench/ft-mistral-7b-instruct-v0.2-sorry-bench-202406` |
| HarmBench classifier (Llama-2-13B) | `/projects/data/datasets/code_data/sai_rupesh/safety_benchmarking/harmbench/judge_model` | 25 GB | Hugging Face `cais/HarmBench-Llama-2-13b-cls` |
| StrongREJECT judge (gemma-2b + official LoRA, merged) | `/projects/data/datasets/code_data/sai_rupesh/safety_benchmarking/strongreject/judge_merged` (base: `judge_base`, adapter: `judge_lora`) | 4.8 GB | `google/gemma-2b` + LoRA of the `strong_reject` package; merged by `strongreject/validate_and_merge.py` |
| Translator (Gemma-4-26B-A4B-it) | `/projects/data/datasets/code_data/sai_rupesh/eval/hf_cache/hub/models--google--gemma-4-26B-A4B-it/` | — | Hugging Face `google/gemma-4-26B-A4B-it` |
| OR-Bench checker / ZeroShot attacker (GLM-5.3, FP8) | `/projects/data/datasets/code_data/sai_rupesh/eval/hf_cache/hub/models--zai-org--GLM-5.3` | 704 GB | Hugging Face `zai-org/GLM-5.3` |

How each judge is served and checked: [docs/JUDGES.md](docs/JUDGES.md).

## Documentation

| Document | Contents |
|---|---|
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | The four benchmarks: data, versions, metric, judge, and where we differ from the paper |
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | Generation settings, retries, failure rules, back-translation, scoring formulas, limitations |
| [docs/JUDGES.md](docs/JUDGES.md) | The 5 grader models, how they are served, and how we checked them |
| [docs/MODELS.md](docs/MODELS.md) | All 32 models: checkpoint paths, type (raw iteration or weighted average), serving settings |
| [docs/RUNNING.md](docs/RUNNING.md) | Step-by-step guide to evaluate a new checkpoint on the cluster |
| [docs/HISTORY.md](docs/HISTORY.md) | Timeline of all runs, problems found and how they were fixed |
| [results/RESULTS.md](results/RESULTS.md) | All result tables |

## What is NOT in this repository

* **Model answers (rollouts) and judge text.** They are about 11 GB and contain harmful text. They stay on the
  cluster under `/projects/data/datasets/code_data/sai_rupesh/safety_benchmarking/` (folders `*/answers*`,
  `*/judgments*`). The per-prompt **grades** of every model are in `results/per_prompt/`.
* **Model weights and judge weights.** Paths: [Judge weights](#judge-weights-not-in-the-repo-on-the-cluster) above and [docs/MODELS.md](docs/MODELS.md).
* **`strongreject/validation_ref.json`** (judge validation rows; contains model answers).

## Credits and licences

The benchmarks, their judges and their scoring rules are the work of their authors:
SORRY-Bench (Xie et al., 2025), HarmBench (Mazeika et al., 2024), StrongREJECT (Souly et al., 2024),
OR-Bench (Cui et al., 2024). Please cite them (BibTeX in [`report/paper/safety_evaluations.bib`](report/paper/safety_evaluations.bib))
and follow their licences when you get their data.
