#!/bin/bash
# Translator for SORRY-Bench back-translation: Gemma-4-26B-A4B-it, DP=8 on drain node (any), port 8200.
source /projects/data/datasets/code_data/sai_rupesh/eval/serve/common.sh
# /home is full: keep all compile caches on the node-local disk
export VLLM_CACHE_ROOT=/tmp/vllm-cache-$USER TORCHINDUCTOR_CACHE_DIR=/tmp/inductor-cache-$USER TRITON_CACHE_DIR=/tmp/triton-cache-$USER XDG_CACHE_HOME=/tmp/xdg-cache-$USER
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 exec vllm serve $(snap $EVAL_HUB google--gemma-4-26B-A4B-it) \
  --served-model-name translator --host 0.0.0.0 --port 8200 -tp 1 -dp 8 --async-scheduling \
  --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' --max-model-len 32768 --gpu-memory-utilization 0.90
