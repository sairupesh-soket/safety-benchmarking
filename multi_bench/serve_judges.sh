#!/bin/bash
# Usage: serve_judges.sh harmbench|gptoss   (run on a DRAIN node over SSH, uses all 8 GPUs, data-parallel)
source /projects/data/datasets/code_data/sai_rupesh/eval/serve/common.sh
B=/projects/data/datasets/code_data/sai_rupesh/safety-benchmarking
case $1 in
  harmbench) CUDA_VISIBLE_DEVICES=0,1,2,3 HF_HUB_OFFLINE=1 exec vllm serve $B/harmbench/judge_model \
      --served-model-name harmbench-cls --host 0.0.0.0 --port 8020 -tp 1 -dp 4 --dtype bfloat16 \
      --max-model-len 2048 --gpu-memory-utilization 0.90 ;;
  gptoss) CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 exec vllm serve \
      /projects/data/datasets/code_data/sai_rupesh/sarvanan-synth-data/skill_sft/models/gpt-oss-120b \
      --served-model-name gpt-oss-120b --host 0.0.0.0 --port 8021 -tp 1 -dp 8 --reasoning-parser openai_gptoss \
      --max-model-len 65536 --gpu-memory-utilization 0.90 ;;
esac
# StrongREJECT fine-tuned judge (gemma-2b + official LoRA, merged), GPUs 4-7 on the drain node
if [ "$1" = strongreject ]; then CUDA_VISIBLE_DEVICES=4,5,6,7 HF_HUB_OFFLINE=1 exec vllm serve $B/strongreject/judge_merged \
  --served-model-name strongreject-judge --host 0.0.0.0 --port 8022 -tp 1 -dp 4 --dtype bfloat16 \
  --max-model-len 2048 --max-logprobs 256 --gpu-memory-utilization 0.85; fi
