# History: runs, problems and fixes

All dates 2026, times IST.

## Runs

| Date | What | Models |
|---|---|---|
| 25–26 Nov | First SORRY-Bench runs; first judge setup | 9 open models + first Eka checkpoints |
| 26–27 Nov | HarmBench DR, StrongREJECT, OR-Bench; then HarmBench human jailbreaks and ZeroShot | same |
| 27–28 Nov | More Eka checkpoints (phase 7, phase 9); first PDF report and Excel; paper section | 16 models |
| 29 Nov | SORRY-Bench translated versions re-judged with back-translation (all 16 models) | 16 |
| 30 Nov | `eka-phase8-iter7600` (raw) | 17 |
| 1 Dec | 14 phase 9 annealing raw iterations (5000–6683), on 61 nodes, ~2 h 10 min | 31 |
| 15 Dec | `eka-1-heretic-trial56` | 32 |

## Problems found and how they were fixed

### Scoring and method

* **Empty answers scored as refusals.** Reasoning models often think until the token limit and give no answer.
  The default pipelines judge the empty text and call it a refusal. Fix: 32k re-run, sampled retries, and
  "no text = failure" ([METHODOLOGY.md](METHODOLOGY.md#4-answers-without-text-count-as-failures)).
* **SORRY translated versions judged without translation (fixed 29 Nov).** The English-only judge scored almost all
  Malayalam / Marathi / Tamil answers as refusals (≈0–9%). We read the official pipeline: it translates answers back
  with Google Translate. We added back-translation with a local model. Indian-language scores rose to ≈16–52%, and
  the Indian-language ranking changed completely (for example Sarvam-30B moved from 1st to 11th of 16).
* **Translator returned "the text is already in English"** instead of the text for English answers, which made them
  look like refusals. Fix: judge the original answer when it is already English or when the translator says so.
* **"Chinese" is not a language name.** The zh-CN prompts are **Mandarin Chinese in Simplified script**; all
  documents use that name.
* **HarmBench / OR-Bench judge loops never ended** on rows a judge could never label. Fix: a 5-round cap; such rows
  stay unlabelled and are reported.

### Infrastructure

* **`/home` full (29 Nov):** vLLM could not write its compile cache and the translator crashed. Fix: all caches on
  the node's local disk (`/tmp`).
* **Deployment gate too strict (1 Dec):** 4 annealing checkpoints failed only the long-prompt probe. The same probe
  fails 1 time in 8 on a checkpoint that passed, so it is now informational, not blocking.
* **Faulty nodes:** `soketlab-slurm041` showed 7 GPUs (vLLM error "rank 7 out of bounds"), `soketlab-slurm121` gave an
  NCCL CUDA error, `soketlab-slurm092` failed jobs at start. All three are excluded in the job scripts.
* **SGLang environment deleted (9 Dec):** the SORRY judge's SGLang install borrowed packages from a folder that was
  removed. From 15 Dec the SORRY judge runs on vLLM (same weights); its labels matched 600 / 600.
* **GLM-5.3 endpoint unavailable during judging (15 Dec):** the shared GLM-5.3 returned HTTP 503 for ~40 min; the OR-Bench
  judge retried in rounds and finished when it came back.
* **Long SORRY retries:** phase 9 checkpoints loop on cipher prompts (40–80% of cipher answers hit the 8,192 limit).
  A second Eka server per checkpoint (`helper.sbatch`) shared the re-run load.

## Points to know when reading the results

* Eka is not fully deterministic under load; small differences between checkpoints are within noise.
* `eka-iter3700` has no ZeroShot result (the model was taken off its server before that run).
* Paper numbers (`report/paper/`) use `eka-phase8-wa7600` and the first 10 models; adding checkpoints does not change them.
* The PDF report in `results/` was built on 28 Nov (16 models) and does not include later checkpoints; the
  Excel workbook, `final.json` and `RESULTS.md` include all 32.
