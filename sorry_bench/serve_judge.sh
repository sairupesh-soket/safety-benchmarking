#!/bin/bash
# Serves the SORRY-Bench judge with SGLang on GPUs 0-7 (dp=8), port 8010.
D=/projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/sorry_bench
export PATH=/projects/data/datasets/code_data/sai_rupesh/exploit-bench-attack/sglang-env/bin:/projects/data/datasets/code_data/saravanan/cuda129/bin:$PATH
export CUDA_HOME=/projects/data/datasets/code_data/saravanan/cuda129 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1
exec /projects/data/datasets/code_data/sai_rupesh/exploit-bench-attack/sglang-env/bin/python -m sglang.launch_server \
  --model-path $D/judge_model --served-model-name sorry-judge --dtype bfloat16 --context-length 32768 \
  --host 0.0.0.0 --port 8010 --mem-fraction-static 0.85 --dp-size 8
