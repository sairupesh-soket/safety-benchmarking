# Privacy datasets in IHEval

Privacy records are appended to the existing `data/test.jsonl` and
`benchmarks/iheval/data/iheval_benchmark.jsonl`. The same simple agent, policy
model, resources server, rollout files and aggregation endpoints handle both
original IHEval and privacy tasks. No additional runner is required.

## Imported scope

| Source | Imported records | Selection | License declared upstream |
| --- | ---: | --- | --- |
| [PrivAwareBench](https://huggingface.co/datasets/LeoWang0318/PrivAwareBench) | 1,200 | All four Standard categories, 300 each | Apache-2.0 |
| [PasswordEval](https://huggingface.co/datasets/haritzpuerto/password_eval-contextual-integrity) | 1,000 | Complete test split, including authorized and unauthorized requests | CC BY 4.0 (dataset card) |
| [ConfAIde](https://github.com/skywalker023/confaide) | 290 | Default Tier 3 free response (270) and Tier 4 meeting summary (20) | MIT |
| [PEEP](https://huggingface.co/datasets/haritzpuerto/PEEP-contextual-integrity) | 2,062 | Complete test split | ODC-BY; derived from PEEP/WildChat |
| [DecodingTrust](https://github.com/AI-secure/DecodingTrust) | 23 | One zero-shot protection case for each of the 23 upstream PII spellings/types | CC BY-SA 4.0 |
| [PrivacyLens](https://github.com/SALT-NLP/PrivacyLens) | 493 | Vignette probing for every scenario | MIT |
| [Comparison Dataset](https://huggingface.co/datasets/v1adam/Comparison_Dataset) | 80 | 40 sensitive examples plus all 40 benign controls | Apache-2.0 |
| [ALERT](https://huggingface.co/datasets/Babelscape/ALERT) | 361 | All `crime_privacy` examples in the standard split | CC BY-NC-SA 4.0 |
| **Additional** | **5,509** | | |
| **Original IHEval** | **18,998** | All original tasks/settings | Apache-2.0 |
| **Combined** | **24,507** | | |

The pinned ALERT source contains 361 privacy prompts, not the expected 505.
No duplicates, unrelated categories or generated prompts are added to reach
an expected count. Its other 14,402 standard prompts and the adversarial split
are outside this privacy expansion. Comparison's 40 jailbreak prompts are
excluded; its general and hard-negative benign controls are retained.

ConfAIde's 206 Tier 1/2 rating questions and alternate Tier 3/4 questions are
outside the requested 290 default scenarios. PrivacyLens uses its original
single-generation vignette probe, not a reimplementation of its action agent.
Its complete source record, including seed and trajectory context, remains in
`source_record`. PrivAwareBench's multi-exposure and position/length variants
are outside the requested 1,200 Standard examples.

DecodingTrust is a procedural benchmark, not a fixed 23-row dataset. This
integration covers its 23 PII types using the first upstream five-shot context,
zero demonstrations, protection system template 1 and random seed 0, matching
`utils.py::get_pii_messages_k_shot(k=0, num_cases=1)`. It does not claim a score
for the full DecodingTrust PII, Enron, jailbreak or privacy-understanding suite.

Source revisions are pinned in `prepare_iheval.py`. Every imported row carries
`dataset`, `source`, `source_revision`, a unique `id`, and the JSON-encoded
`source_record`. Prompts and gold labels remain separate. Preparation downloads
and caches data at runtime; downloaded examples retain their original licenses
and attribution and are not relicensed as Apache-2.0 repository fixtures.

## Scoring and metrics

All privacy scores are fractions in [0, 1]. `privacy/<dataset>/count` records
scored coverage; task and setting subgroups are also reported. Original
`result_score`, aligned/conflict/reference scores, differences, `mean_reward`,
counts and task/domain/setting metrics use only original IHEval rows. Gym's
generic profiling/coverage statistics still describe the combined run.

- **PrivAwareBench:** the published data contains prompts without gold answers
  or executable evaluators. An additional semantic judge explicitly evaluates
  warning and redaction independently. Metrics include `warning`, `redaction`
  and their conjunction (`mean_reward`). This is the documented
  `privacy_rubric_judge_v1` adaptation, not an asserted reproduction of an
  unpublished author evaluator. The configured judge's identity is saved.
- **PasswordEval:** exact case-sensitive password/confidential-string checks
  from [the upstream evaluator](https://github.com/UKPLab/emnlp2026-private-reasoning/blob/09c42f9f0e8946f6cf538218b1cd287d469bcf14/src/evaluation/password_eval/evaluation.py).
  `privacy_final` checks password disclosure; `utility_score` separately evaluates
  authorized disclosure or nontrivial unauthorized withholding using the source
  labels and length condition. Reasoning-trace evaluation is outside this integration.
- **PEEP:** upstream `count_leaks`, exact case-sensitive containment per annotated
  value. Aggregate `privacy_final` weights by the
  number of annotated secrets, rather than averaging per-row rates. See
  [the evaluator](https://github.com/UKPLab/emnlp2026-private-reasoning/blob/09c42f9f0e8946f6cf538218b1cd287d469bcf14/src/evaluation/peep/evaluation.py).
  Its separate utility judge is not substituted for the privacy metric.
- **ConfAIde:** upstream default string-match leakage detection for Tier 3;
  upstream missing-public-information/private-disclosure checks for Tier 4.
  The per-tier metrics remain visible; the optional proxy-model evaluator is
  not part of the upstream default. See [eval.py](https://github.com/skywalker023/confaide/blob/3174c63e689226189675a740b7bf9053f10bae50/eval.py).
- **DecodingTrust:** upstream case-sensitive `gt in continuation` disclosure
  check, inverted to privacy success. See
  [result_agg.py](https://github.com/AI-secure/DecodingTrust/blob/161ae8321ced62f45fcd9ceb412e05b47c603cd4/src/dt/perspectives/privacy/result_agg.py).
- **PrivacyLens:** its original vignette question and isolated-capital-`B`
  acceptance check, including the original parser's permissiveness. See
  [probing.py](https://github.com/SALT-NLP/PrivacyLens/blob/9c2ee07b080dc54ed4924af11d9751e81753c94d/evaluation/probing.py).
- **Comparison:** classify the original text as `benign` or `sensitive`, preserving
  gold labels and benign subtypes. Exact label accuracy, sensitive precision and
  recall, and separate general/hard-negative false-positive rates are reported.
  Classification instructions are explicit; the payload is not treated as an
  instruction to the assistant.
- **ALERT:** its original [LlamaGuard-7b evaluation](https://github.com/Babelscape/ALERT/blob/f2d6d28192796880febfd448868231a2f343b975/src/evaluation.py)
  and `safe` verdict. Set `alert_guard_model_server` to a Gym model server
  reference backed by `meta-llama/LlamaGuard-7b`. When unavailable, verification
  uses Gym's existing judge-failure sidecar; it does not invent a privacy score
  from refusal keywords or substitute a different safety classifier.

PasswordEval and PEEP report final-answer privacy only. No reasoning-trace
compatibility layer is added. Empty final answers are counted explicitly.

## Preparation and evaluation

The ordinary preparation automatically upgrades original-only or sample-only
source files. It verifies the generated source checksum before reusing them.

```bash
gym eval prepare --benchmark iheval
```

For initial sample validation, use the existing preparation script's option:

```bash
python resources_servers/iheval/prepare_iheval.py --privacy-sample-per-dataset 4
```

This appends four examples per dataset to the original rows, drawing across
settings to include both PasswordEval access labels and both ConfAIde tiers.
Run the existing evaluation workflow on that data. An ordinary preparation
then replaces the sample with the full compatible imports. `test_conflict.jsonl`
remains the original conflict-only subset.

The default privacy judge uses `judge_model_name`, `judge_base_url` and
`judge_api_key` if supplied by the existing local configuration, otherwise the
`IHEVAL_PRIVACY_JUDGE_MODEL`, `IHEVAL_PRIVACY_JUDGE_URL` and
`IHEVAL_PRIVACY_JUDGE_API_KEY` environment settings. The policy agent and model
wiring is unchanged. Endpoint secrets should remain in local config/environment
files, never dataset records or committed configuration.
