#!/bin/bash
# GLM-5.3 (FP8) as a JUDGE on 2 drain nodes over SSH (no Slurm). Same engine/model/TP8xPP2 as
# serve_glm53_sglang_2node_512k_hicache_slurm.sbatch, tuned for short judge prompts:
# 128K context, 128 concurrent requests, no HiCache.  Usage: serve_glm53_drain_ssh.sh <node_rank> <head_ip>
set -euo pipefail
BASE=/projects/data/datasets/code_data/saravanan
ME=/projects/data/datasets/code_data/sai_rupesh/exploit-bench-attack
export CUDA_HOME=$BASE/cuda129
export PATH=$ME/sglang-env/bin:$CUDA_HOME/bin:$PATH
export HF_HOME=/projects/data/hf_cache HF_HUB_OFFLINE=1
IFACE=$(ip -o -4 route show to default | awk '{print $5}' | head -1)
export GLOO_SOCKET_IFNAME=$IFACE NCCL_SOCKET_IFNAME=$IFACE
export TRITON_CACHE_DIR=/tmp/triton-cache-$USER-glm53judge; mkdir -p $TRITON_CACHE_DIR
exec python -m sglang.launch_server --model-path $ME/glm53-sglang-model --served-model-name GLM-5.3 \
  --host 0.0.0.0 --port 8000 --tp-size 8 --pp-size 2 --nnodes 2 --node-rank $1 --dist-init-addr $2:20000 \
  --kv-cache-dtype fp8_e4m3 --context-length 131072 --max-running-requests 128 --mem-fraction-static 0.85 \
  --tool-call-parser glm47 --reasoning-parser glm45 --disable-overlap-schedule --sampling-defaults model \
  --watchdog-timeout 1800 --trust-remote-code
