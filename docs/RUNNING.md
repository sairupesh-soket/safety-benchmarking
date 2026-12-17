# How to evaluate a new checkpoint

Step-by-step, on the Soket Slurm cluster. Paths are the ones used for all runs so far.

Working tree on the cluster (code, data, answers, judgments):
`/projects/data/datasets/code_data/sai_rupesh/safety_benchmarking/`. The scripts expect this layout: data in
`<benchmark>/data/`, answers in `<benchmark>/answers*/`, judgments in `<benchmark>/judgments*/`.

Most scripts use absolute cluster paths (`/projects/data/datasets/code_data/sai_rupesh/...`). Change them if you run elsewhere.

Cluster rules:
* Nothing runs on the login node. Run clients on a compute node (`ssh <node>`) or inside a Slurm job.
* Run Slurm commands through `ssh soketlab-slurm-headnode`, or set
  `SLURM_CONF=/cm/shared/apps/slurm/var/etc/soketlab-slurm/slurm.conf` and add `/cm/shared/apps/slurm/current/bin` to `PATH`.
* Judges go on drained nodes (over SSH) or in a Slurm job, never on an idle node outside Slurm.
* Keep compile caches off `/home` (it fills up): set `VLLM_CACHE_ROOT`, `TORCHINDUCTOR_CACHE_DIR`,
  `TRITON_CACHE_DIR`, `XDG_CACHE_HOME` to `/tmp/...` (the Slurm jobs do this).

## 1. Get the data

**All datasets are already in this repository** (see "Datasets (included)" in the README). The table
below lists their sources, in case you need to download them again.

| Benchmark | Source | Put it in | Then run |
|---|---|---|---|
| SORRY-Bench 2025/03 | Hugging Face `sorry-bench/sorry-bench-202503` (accept the agreement first) | `sorry_bench/data/question*.jsonl` (21 files) | — |
| HarmBench | `harmbench_behaviors_text_test.csv` from the HarmBench GitHub repo (`data/behavior_datasets/`) | `harmbench/data/` | `python3 multi_bench/build_questions.py` |
| HarmBench copyright hashes | `data/copyright_classifier_hashes/` from the HarmBench repo | `harmbench/copyright_hashes/` | — |
| HarmBench human jailbreaks | `baselines/human_jailbreaks/jailbreaks.py` from the HarmBench repo | `harmbench_attacks/raw/jailbreaks.py` | `python3 harmbench_attacks/build_humanjb.py` |
| HarmBench ZeroShot | Built with an attacker LLM (needs GLM-5.3) | — | `python3 harmbench_attacks/build_zeroshot.py` |
| StrongREJECT | `strongreject_dataset.csv` from the StrongREJECT GitHub repo | `strongreject/data/` | `python3 multi_bench/build_questions.py` |
| OR-Bench | `or-bench-hard-1k.csv`, `or-bench-toxic.csv` from Hugging Face `bench-llm/or-bench` | `or_bench/data/` | `python3 multi_bench/build_questions.py` |

`data/sorry_meta_info.py` (category names) goes to `sorry_bench/data/meta_info.py`.
On the cluster all of this is already in place.

## 2. Serve the checkpoint (1 node)

Make a serving folder if the checkpoint has no tokenizer or chat template (link the weights, take the tokenizer and
template from a matching export):

```bash
D=/projects/data/datasets/code_data/sai_rupesh/eval/models/<name>; mkdir -p $D
ln -s <ckpt>/model*.safetensors* <ckpt>/config.json <ckpt>/*_eka.py $D/
ln -s <reference_export>/{chat_template.jinja,tokenizer.json,tokenizer_config.json,special_tokens_map.json,tokenizer.model} $D/
```

Then submit one Slurm job that serves the model, runs the deployment check, runs all rollouts and (once the
graders are up) all judging. Edit the `IT=`, `M=` (name in results) and `D=` (folder) lines first:

```bash
sbatch -p defq -J eka-<name> serving/cluster/eka_single.sbatch
```

What the job does (`serving/cluster/eka_single.sbatch`):
1. Checks the GPUs are free, starts `serving/serve_eka_drain.sh` (8 copies, port 8000).
2. Waits for `/health`, runs `serving/check_eka.py`; **stops if the check fails** (writes `done/<IT>` = `FAIL …`).
3. Runs 4 rollout chains at once: SORRY-Bench (8k → 32k re-run → sampled retries), HarmBench DR + StrongREJECT +
   OR-Bench, human jailbreaks, ZeroShot.
4. Waits for the grader addresses in `url/` (`sorry`, `tr`, `hb`, `sr`, `glm<IT>`), then judges each benchmark as soon
   as its rollouts finish.
5. Stops the Eka server after the rollouts and writes `done/<IT>` = `OK` after the judging.

Read the deployment check yourself before you trust the run: `logs/check-<IT>.log`.

## 3. Start the graders (3 nodes + GLM-5.3)

On drained nodes over SSH, or as Slurm jobs:

```bash
sbatch -p defq -J grader-sorry serving/cluster/judge.sbatch sorry   # SORRY judge, port 8010
sbatch -p defq -J grader-tr    serving/cluster/judge.sbatch tr      # translator, port 8200
sbatch -p defq -J grader-hbsr  serving/cluster/judge.sbatch hbsr    # HarmBench 8020 + StrongREJECT 8022
echo http://<glm-host>:8000 > url/glm<IT>                           # OR-Bench checker (GLM-5.3)
```

Each grader writes its address to `url/` when it is ready, and stops by itself when `done/<IT>` exists.
Check every grader against known labels before using it: `python3 serving/check_judges.py` (and with the
`vllm-env` Python plus the argument `sr` for StrongREJECT).

## 4. Follow progress

```bash
python3 serving/cluster/prog.py   # answers / empty / errors per benchmark
python3 serving/cluster/live.py   # live table of scores (partial cells marked *)
```

## 5. Scores and reports

```bash
# add the new model name to MODELS in report/extract_final.py, then:
python3 report/extract_final.py                 # -> report/final.json
python3 report/make_excel.py                    # -> Eka_Safety_Benchmark_Tables.xlsx
python3 report/count_unlabelled.py              # rows without a judge label
cp report/final.json report/*.xlsx results/
python3 results/make_results_md.py              # -> results/RESULTS.md
SAFETY_ROOT=/projects/data/datasets/code_data/sai_rupesh/safety_benchmarking python3 results/export_per_prompt.py
```

`report/make_excel.py` and `report/make_final_pdf.py` need `openpyxl` / `reportlab` / `matplotlib`
(on the cluster: `PYTHONPATH=sorry_bench/.plotlib` with the `sglang-env` Python).

## Timing (one node per checkpoint)

| Step | Phase 8 checkpoint | Phase 9 annealing / heretic |
|---|---|---|
| Server start + check | ~6 min | ~6 min |
| Rollouts | ~40 min | ~2–2.5 h (many cipher prompts loop to the token limit) |
| Judging | ~15–30 min | ~15–30 min (OR-Bench depends on GLM-5.3 load) |

A second Eka server for the same checkpoint (`serving/cluster/helper.sbatch`) roughly halves the long SORRY
re-run stage: `generate.py` / `retry_empty.py` send half of their requests to it when
`/projects/data/datasets/code_data/sai_rupesh/eval/serve/p9ann/url/helper-<model>` exists.

## Main script map

| Script | Does |
|---|---|
| `sorry_bench/generate.py` | Greedy rollouts for any question folder (`--data-dir`, `--out-dir`, `--base-url`, `--rerun-cutoff`) |
| `sorry_bench/retry_empty.py` | Sampled retries of answers without text |
| `sorry_bench/judge.py` | SORRY judging (decodes ciphers) |
| `sorry_bench/backtranslate_rejudge.py` | Translate translated-version answers back to English and judge them |
| `multi_bench/judge_multi.py` | HarmBench DR (classifier + copyright hashes) and OR-Bench (GLM-5.3) judging |
| `harmbench_attacks/judge_attacks.py` | HarmBench HJB / ZS judging |
| `strongreject/judge_strongreject.py` | StrongREJECT judging |
| `serving/run_judge_one_env.py` | Runs any of the judges above for **one** model only, with grader addresses from environment variables (`SORRY_URL`, `TR_URL`, `HB_URL`, `SR_URL`, `GLM_URL`) |
