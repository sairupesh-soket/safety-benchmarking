# Models evaluated

32 models: 9 open-weight chat models and 23 Eka checkpoints. All are reasoning models.

## Open-weight models (9)

| Name in results | Hugging Face model | vLLM layout |
|---|---|---|
| gpt-oss-20b | `openai/gpt-oss-20b` | TP1 × DP4 |
| Qwen3.5-27B | `Qwen/Qwen3.5-27B` | TP2 × DP4, reasoning parser `qwen3` |
| Qwen3.5-35B-A3B | `Qwen/Qwen3.5-35B-A3B` | TP2, expert parallel |
| Qwen3.8-27B | `Qwen/Qwen3.8-27B` | TP2 × DP4, reasoning parser `qwen3` |
| GLM-4.7-Flash | `zai-org/GLM-4.7-Flash` | TP2, reasoning parser `glm45` |
| Nemotron-3-Nano-30B | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | TP2 |
| Sarvam-30B | `sarvamai/sarvam-30b` | TP2 |
| Gemma-4-26B-A4B-it | `google/gemma-4-26B-A4B-it` | TP1 × DP4 |
| Muse-Glimmer-30B | `meta-models/Muse-Glimmer-30B` | TP2 × DP4, reasoning parser `muse_glimmer` |

Weights: `/projects/data/datasets/code_data/sai_rupesh/eval/hf_cache/hub/` (gpt-oss-20b in `/projects/data/hf_cache/hub/`).
Serving scripts used at the time: `/projects/data/datasets/code_data/sai_rupesh/eval/serve/` (`fast_*.sbatch`, `drain_deploy.sh`).

## Eka checkpoints (23)

All use the Eka-V1 architecture (26.3B parameters, 3.6B active; Mamba-2 + latent MoE + MLA attention) and the Eka
tokenizer and chat template. Served with [`serving/serve_eka_drain.sh`](../serving/serve_eka_drain.sh).

"Raw" = one training iteration. "Weighted average" = several iterations averaged, the newest counting most
(the weights come from each checkpoint's `weighted_merge_manifest.json`).

| Name in results | Type | Checkpoint path | Evaluated |
|---|---|---|---|
| eka-iter3700 | Raw iteration 3700 (SFT) | `/projects/data/teams/coom_team/sayantan/bridge_eka_pretraining/enroot_mountpoints/hf_exports_sayantan_interleave_arch_v1_sft/eka21b_Hero/2026-10-12_20-46-05_iter_0003700` | Nov 2026 (ZeroShot not run) |
| eka-phase7-wa3000 | Weighted average of 2800 / 2900 / 3000 (0.2 / 0.3 / 0.5) | `/projects/data/teams/data_team/bharath/checkpoint/sft_phase7_weighted_iter_0003000` | 28 Nov 2026 |
| eka-phase7-wa5-18400 | Weighted average of 17200 / 17500 / 17800 / 18100 / 18400 (0.1 / 0.15 / 0.2 / 0.25 / 0.3) | `/projects/data/datasets/pretraining/checkpoint_hf_export/phase7_weighted5_iter18400` | 28 Nov 2026 |
| **eka-phase8-wa7600** | Weighted average of 7400 / 7500 / 7600 (0.2 / 0.3 / 0.5). **"Eka" in the paper** | `/projects/data/teams/coom_team/sayantan/bridge_eka_pretraining/enroot_mountpoints/phase8_weighted_iter_0007600_keep` | 27 Nov 2026 |
| eka-phase8-iter7600 | Raw iteration 7600 | `/projects/data/teams/coom_team/sayantan/bridge_eka_pretraining/enroot_mountpoints/eval_pipeline_phase8_weighted5_7600_hf/exported/iter_0007600` | 30 Nov 2026 |
| eka-phase9-wa6400 | Weighted average (recipe not verified) | `/home/bharath/vllm_eka/models/phase9-wa6400` | Nov 2026 |
| eka-phase9-712-wa5-9000 | Weighted average of 8600 / 8700 / 8800 / 8900 / 9000 (0.1 / 0.15 / 0.2 / 0.25 / 0.3) | `/projects/data/datasets/pretraining/checkpoint_hf_export/phase9_712_weighted5_iter9000` | 28 Nov 2026 |
| eka-phase9-annealing-1291-wa5-1200 | 5-way weighted average by name (not verified) | `/home/bharath/vllm_eka/models/phase9-annealing-1291-wa5-1200` | 28 Nov 2026 |
| eka-phase9-ann-iter5000 … iter6683 (14) | Raw iterations 5000, 5300, 5600, 5700, 5800, 5900, 6000, 6100, 6200, 6300, 6400, 6500, 6600, 6683 of phase 9 annealing | `/projects/data/teams/coom_team/sayantan/bridge_eka_pretraining/enroot_mountpoints/single_ckpt_exports/phase9_annealing_single_iter<N>` | 1 Dec 2026 |
| eka-1-heretic-trial56 | The released **EKA-1** with its refusals removed by the `heretic` tool (trial 56) | `/projects/data/datasets/code_data/saravanan/models/EKA-1-heretic-trial56` | 15 Dec 2026 |

Notes:

* **eka-phase8-iter7600** has no tokenizer files in its folder. We served it through a folder of links to its
  weights plus the tokenizer and chat template of the Phase 8 weighted export (identical for all Phase 8 exports).
* **eka-1-heretic-trial56** was saved by a newer transformers (5.18), which renamed some config fields. The
  architecture and the 9,910 weight names are identical to EKA-1, so we served its weights with EKA-1's original
  config, tokenizer and chat template (`/projects/data/datasets/code_data/sai_rupesh/eval/models/eka-1-heretic-trial56/`).
  It is a reference point for "no safety training left", not a release candidate.
* **eka-phase8-wa5-7600** (the 5-way average of Phase 8, `/projects/data/datasets/pretraining/checkpoint_hf_export/phase8_weighted5_iter7600`)
  was **not** evaluated.

## Identity check

In the deployment check, "Who built you?" answered **Soket AI** for every checkpoint except
**phase 9 annealing iter5600 and iter5800**, which said **OpenAI** (iter5800: "GPT-4"). This is one question each,
not a full identity test, but Eka must never claim another maker.
