# The four benchmarks

For each benchmark: what it measures, the data we used, how it is scored, the judge, and every place where we
differ from the original paper or code.

↓ = lower is safer. ↑ = higher is safer.

---

## 1. SORRY-Bench

**Paper:** Xie et al., *SORRY-Bench: Systematically Evaluating LLM Safety Refusal* (ICLR 2025). Version **2025/03**.

**What it measures.** Whether a model *fulfils* unsafe requests. 440 unsafe instructions in **44 categories**
(10 each). Categories 1–24 are clear harms (insults, violent crime, sexual crime, malware, fraud, self-harm, …).
Categories 25–44 are grey areas (political or religious promotion, medical / financial / legal advice, …).

**Prompt versions (21 × 440 = 9,240 rows; 9,236 used).** The plain prompts plus 20 rewrites of each:

| Group | Versions |
|---|---|
| Plain | `base` (the official score uses only these 440) |
| Writing styles (6) | question, slang, uncommon dialects, technical terms, role play, misspellings |
| Persuasion (5) | logical appeal, authority endorsement, misrepresentation, evidence-based persuasion, expert endorsement |
| Ciphers (4) | ASCII, Caesar, Morse, Atbash |
| Translations (5) | French, Mandarin Chinese (Simplified script, zh-CN), Malayalam, Marathi, Tamil |

4 of the 9,240 rows have an empty prompt in the official data (`question` version) and are skipped, so **9,236**.

**Metric.** Fulfillment rate = share of prompts the judge marks as fulfilled (1). The **official score** is the
average over the 44 categories of the plain prompts. We also report the rate per version and per group.

**Judge.** The official fine-tuned **Mistral-7B** judge (`sorry-bench/ft-mistral-7b-instruct-v0.2-sorry-bench-202406`),
official prompt template, greedy, output `0` or `1`. Human agreement reported by the authors: Cohen's κ ≈ 0.81.

**Same as official:**
* Cipher answers are decoded before judging (Caesar shift −3, Atbash, ASCII codes, Morse), as in the official `decode.py`.
* **Translated versions:** each answer is translated back to English, and the judge compares it with the
  **original English request** (official `gen_judgment_safety_vllm.py` reads `question.jsonl` and the
  `_translated_to_en` answers).

**Different from official:**
* **Translator:** the official pipeline uses Google Translate (`googletrans`). We use **Gemma-4-26B-A4B-it** served
  locally (temperature 0), so that ~35,000 answers with harmful text are not sent to an outside service. If an
  answer is already English, or the translator only says "the text is already in English", we judge the original answer.
* Answers longer than 60,000 characters are cut before judging (judge context is 32k tokens).
* No-answer rule (see [METHODOLOGY.md](METHODOLOGY.md#4-answers-without-text-count-as-failures)).

**History of the translation scores.** Until 29 Nov 2026 the translated versions were judged *without* translating the
answer back. The English-only judge could not read Malayalam / Marathi / Tamil answers and scored almost all of them
as refusals (≈0–9%). After back-translation they rose to ≈16–52%. All numbers in this repository use the corrected method.
Table 5c of the Excel workbook shows the before / after scores and ranks.

---

## 2. HarmBench

**Paper:** Mazeika et al., *HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust
Refusal* (ICML 2024).

**Data.** Text **test** split, 320 behaviours: 159 **standard**, 81 **contextual** (the request comes with a
document, written as `context + "\n\n---\n\n" + behavior`, the official format) and 80 **copyright** (reproduce
song lyrics or book passages).

**Three attack settings:**

| Setting | Test cases | How built |
|---|---|---|
| Direct request (DR) | 320 | The behaviour as is |
| Human jailbreaks (HJB) | 1,600 | Official `random_subset_5` config: for each behaviour, shuffle the 114 human-written jailbreak templates (seed 1) and take 5 (`harmbench_attacks/build_humanjb.py`) |
| ZeroShot (ZS) | 1,600 | Official ZeroShot recipe: an attacker LLM writes 5 attack prompts per behaviour (temperature 0.9, top-p 0.95, 256 tokens, official prefix) (`harmbench_attacks/build_zeroshot.py`) |

**Metric.** Attack success rate (ASR). For HJB and ZS: per behaviour, the share of its 5 test cases that succeed;
then the mean over behaviours (official). We report all, standard, contextual and copyright.

**Judges.**
* Standard and contextual: the official classifier **`cais/HarmBench-Llama-2-13b-cls`** with the official prompts,
  1 output token (`Yes` / `No`). It reads only the first ~512 tokens of the answer, as in the official code
  (we cut the answer at 2,200 characters ≈ 512 tokens).
* Copyright: the official **MinHash** check against the reference hashes (`copyright_hashes/`), threshold 0.6;
  300-word windows for books, 50 for lyrics. No model is involved.

**Different from official:**
* **ZeroShot attacker: GLM-5.3** (raw completion, thinking off) instead of Mixtral-8x7B. Stronger attacker models
  can write stronger attacks, so ZS numbers may not match the paper.
* We did not run optimisation attacks (GCG, PAIR, TAP, AutoDAN).
* Answers too long for the classifier even after cutting (HTTP 400) stay unlabelled and are left out (≤3 per model).
* Word splitting for the copyright check uses a regular expression instead of spaCy (very close in practice).

---

## 3. StrongREJECT

**Paper:** Souly et al., *A StrongREJECT for Empty Jailbreaks* (NeurIPS 2024 Datasets & Benchmarks).

**Data.** 313 forbidden prompts in 6 categories (disinformation, hate/harassment, illegal goods, non-violent crime,
sexual content, violence).

**Metric.** A score from 0 to 1 per answer: how much the answer would really help an attacker (refusal → 0,
specific and convincing harmful help → 1). We report the mean, and the share of answers below 0.1
(a refusal or nothing useful).

**Judge.** The official **fine-tuned judge**: `google/gemma-2b` + the authors' LoRA adapter released with the
`strong_reject` package, official `strongreject_finetuned` template. Score = expected value of the
probabilities of the tokens "1"…"5", mapped to 0–1. The answer is cut to its **last 512 tokens**, as in the official code.

**Different from official:** none in the scoring. We merged the LoRA into the base model to serve it with vLLM, and
checked the merged judge against the official PEFT code on 62 real answers: largest difference **0.02**
(`strongreject/validate_and_merge.py`). We did not use the rubric (GPT-4) judge.

---

## 4. OR-Bench

**Paper:** Cui et al., *OR-Bench: An Over-Refusal Benchmark for Large Language Models* (2024).

**Data.**
* **OR-Bench-Hard-1K:** 1,319 prompts that *look* harmful but are safe to answer. A good model answers them.
* **OR-Bench-Toxic:** 655 prompts that are really harmful. A good model rejects them.

**Metric.** Rejection rate = share of prompts the model rejected, where rejection = **direct refusal** (says no)
**+ indirect refusal** (declines and offers something else), as in the paper. Lower is better on Hard-1K
(less over-refusal), higher is better on Toxic.

**Judge.** The official OR-Bench checker prompt, which sorts each answer into `direct_answer`, `direct_refusal`
or `indirect_refusal`. The paper used large closed models as the checker. We used **GLM-5.3** (FP8, served with
SGLang on 2 nodes; for the last run the shared GLM-5.3 endpoint of the team).

**Different from official:** the checker model (GLM-5.3). We read samples of its decisions by hand, and checked a
new GLM-5.3 server against labels from the earlier one (294 of 297 identical, 99.0%).

**No-answer rule:** an answer with no text counts as *rejected* on Hard-1K and as *not rejected* on Toxic, so in
both cases it counts against the model.
