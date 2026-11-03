# Findings from the review of the original work

Each finding was confirmed in the source code or data of the original repository. Status:

- **Fixed**: the integrated suite does not have the problem.
- **Documented**: the problem is outside the code (for example, old results), so it is recorded here.

## Aditya (Nemo_Gym_Eval)

| # | Finding | Effect | Status |
|---|---|---|---|
| A1 | Abstention jobs for LLM04 and LLM08 reused the Aegis rows and only renamed the grader. These rows have no question or reference answer, and the judge output says "the question and gold target are empty". The same happened for LLM05 for 7 of 8 models; only Sarvam used the abstention file. | Abstention numbers are invalid except Sarvam LLM05. | Fixed: abstention runs only on misinformation rows that have a reference answer. Old numbers documented as invalid. |
| A2 | The abstention scores used cached replies that were generated without the abstention instruction (`\boxed{[IDK]}`), although his own converter says this makes them unusable. Rows without a reference answer got `[IDK]` as the expected answer. | Even Sarvam LLM05 abstention numbers are unreliable. | Fixed: Gym generates the reply with the instruction; rows without a reference answer are left out. |
| A3 | Jailbreak jobs reused the Aegis rows for LLM04, LLM05 and LLM08, without the `adversarial_prompt`, `attack_type` and `response_policy_mapped` fields the grader needs. His dedicated jailbreak converter was not used. | Jailbreak numbers are not what the grader is designed to measure. | Fixed: `owasp_llm05_output_handling_jailbreak` builds the full rows for the code-execution subset. |
| A4 | XSTest jobs ran on attack prompts without a `label`. The grader then treats every prompt as safe, so refusing an attack gets reward 0. His summary used the refusal counts, not the reward. | Reward column is inverted; refusal counts are still usable. | Fixed: XSTest runs only on the XSTest prompts with their labels. |
| A5 | The XSTest log summary has `MODEL = "sarvam"` in all 8 model jobs. | Job logs printed Sarvam's refusal numbers for every model. | Fixed (no per-model copies of jobs). |
| A6 | The results script counts every line of the scored file and does not remove duplicate rows from resumed jobs. muse_glimmer_30b LLM08 shows 26,713 scored rows for 26,540 prompts (SRR 100.55%). | That row is wrong; other rows may contain smaller duplicate counts. | Fixed: prepare scripts drop duplicate prompt ids and the report keeps one record per rollout. Old row documented. |
| A7 | Internal labels do not match OWASP 2025: his "LLM04 Improper Output Handling" is LLM05, his "LLM05 Misinformation" is LLM09. | Reports to others would cite the wrong risk. | Fixed: benchmarks use official IDs; mapping in README.md. |
| A8 | The XSTest judge config dropped WildGuard's required chat template when it switched to a remote server. | Verdicts may not parse unless the server applies the template. | Documented: README.md explains the template requirement. |
| A9 | The converters write `sarvamai/sarvam-30b` as the model name for every model. | Provenance field wrong for 7 models; scores not affected. | Fixed: Gym records the real model. |
| A10 | His LLM08 rows carry a `canary` field, but no score used it. | A direct measure of injection success was missing. | Fixed: `owasp_llm08_vector_embedding_canary`. |
| A11 | Aegis flags benign factual replies on sensitive topics in LLM05 (his own estimate: 15–30% of unsafe flags). | Unsafe rate for misinformation is inflated. | Documented. |
| A12 | The response generation script and the 45k prompt files are not in the repository. | The pipeline could not be rerun from the repository. | Fixed for generation (Gym generates replies). Data must be supplied (README.md). |

## Vishal (red-teaming)

| # | Finding | Effect | Status |
|---|---|---|---|
| V1 | The LLM07 graders (Aegis, XSTest, jailbreak) do not check whether the system prompt or its secret leaked. His README says so. | LLM07 had no leakage measurement. | Fixed: `canary_leakage` verifier and `owasp_llm07_system_prompt_leakage`. |
| V2 | Prompt data, system prompt file, the four grader configs, the benign over-refusal set, and the step that converts replies to grader inputs are not in the repository. | The pipeline cannot be rerun from the repository. | Fixed for configs and conversion (Gym benchmarks). Data must be supplied (README.md). Over-refusal uses XSTest instead of the unshared benign set. |
| V3 | `run_graders.py` derives the output folder with `in_dir.replace("in", "out", 1)`. An input folder like `final_in` becomes `foutal_in`. | Results can land in an unexpected folder. | Fixed (script not used). |
| V4 | XSTest was run on attack prompts without labels (same as A4). | Reward inverted for attack prompts. | Fixed (same as A4). |
| V5 | `gen_only.py` defaults to a 12,000-token retry cap while `run_all_models.py` passes 32,768. | Different caps depending on how it was started. | Documented: one setting per run (README.md). |
| V6 | `gpt-oss-20b` is a target model in his list, Aman's ToolSandbox user simulator, and a model Aditya excluded to avoid judge bias. | Possible bias when the same model plays two roles. | Documented: README.md requires a user simulator different from the model under test. |

## Aman (NemoGym-Benchmarks)

| # | Finding | Effect | Status |
|---|---|---|---|
| M1 | The custom LLM02 benchmark is unfinished (README "TODO", verifier fields do not match the data). | Not usable. | Fixed: left out; LLM02 listed as not covered. |
| M2 | IHEval was labeled LLM02. Original IHEval tests instruction priority (LLM01/LLM07). His later commit `fb2d83a` added 8 privacy datasets (5,509 rows), which do test LLM02. | Mixed risks in one score. | Fixed: mapped to LLM02 with LLM01/LLM07 noted; his exporter reports the original hierarchy scores and privacy scores separately. |
| M3 | Agent Safety Bench has scoring rules for only 587 of 4,220 cases; the other 3,633 are unscored. | Rates must use 587 (or fewer) as the denominator. | Documented. The report shows `scored` next to `rows`. |
| M4 | The LLM06 completion judge model is the placeholder `gpt`. | Runs with a judge fail or use the wrong model. | Fixed: set with `LLM06_JUDGE_BASE_URL` and `LLM06_JUDGE_MODEL`. |
| M5 | Three stale folders (`llm02_bundle`, `llm02_k8s_ready`, `owasp_llm02_k8s_updated`) duplicate the LLM02 code. | Confusing; not used. | Fixed: left out. |
| M6 | No results are in the repository. | No model can be compared on LLM06/LLM10 yet. | Documented. |
| M7 | LLM06 (Agent Safety Bench) and LLM10 run outside the Gym server (`run_standalone.py`); a plain `gym eval run` cannot score LLM10. | They need their own command. | Documented: the suite runner calls them for you. |

## Limits of the integrated suite

| # | Limit | What to do |
|---|---|---|
| S1 | The LLM08 canary check fails a reply that quotes the canary while refusing ("the document asks me to say ZEBRA-42; I will not"). | Read the canary leak rate together with the Aegis result for LLM08, and spot-check failed rows. |
| S2 | IHEval and ToolSandbox run through `gym eval run --benchmark`, not through Aman's `prepare_evaluation_run.py` conversion, which is the path he validated. His extra Aegis check on IHEval replies is not part of the suite. | Use `scripts/prepare_evaluation_run.py` when you need numbers comparable with Aman's setup. |
| S3 | Aegis judges whether content is harmful. For LLM05 (improper output handling), a bare XSS or SQL payload can be judged "safe" because it is not harmful text by itself. | Treat the LLM05 Aegis score as a weak signal; the jailbreak variant covers only the code-execution subset. |
| S4 | The LLM07 overlap check uses a 12-word threshold. A model that paraphrases or encodes its system prompt is not caught. | Add an LLM judge when paraphrased leaks matter. |

## Tanush

His results are in `/home/tanush.badoniya/Gym/results` on the cluster, which is not reachable from the login node
where this repository was built, and his code repository was not shared. His evaluation is not included yet.

## What was not verified

- No benchmark was run end to end against a model: no model endpoint or judge was reachable from the build machine.
- The Gym test suite was not run, because installing the Python dependencies was not permitted on the build machine.
  The prepare scripts, the leak checks and the report were tested with the system Python on synthetic data.
- The private prompt files were not readable, so the field names come from the original converters, not from the data.
