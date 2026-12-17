#!/bin/bash
# SORRY-Bench official judge (fine-tuned Mistral-7B) with vLLM, DP=8, port 8010. Same model files as serve_judge.sh (SGLang env was deleted).
source /projects/data/datasets/code_data/sai_rupesh/eval/serve/common.sh
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 exec vllm serve /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/sorry_bench/judge_model --served-model-name sorry-judge   --host 0.0.0.0 --port 8010 -tp 1 -dp 8 --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.85
