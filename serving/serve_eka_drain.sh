#!/bin/bash
# Serve one Eka-V1 checkpoint on a whole DRAIN node (DP=8, TP=1) with Sayantan's vllm_eka plugin
# (/home/sayantan/vllm_eka, vLLM 0.31.1 + Eka-V1 model). Flags = vllm_eka/scripts/serve.sh = Bharath's 010 servers.
# Usage: serve_eka_drain.sh <checkpoint_dir> <served_name> <port>
source /home/sayantan/vllm_eka/vllm_eka/.venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1
exec vllm serve "$1" --served-model-name "$2" --trust-remote-code --dtype bfloat16 \
  --tensor-parallel-size 1 --data-parallel-size 8 --attention-backend TRITON_MLA --max-model-len 65536 \
  --gpu-memory-utilization 0.90 --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47 \
  --host 0.0.0.0 --port "$3"
