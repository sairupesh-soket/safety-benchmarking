# Shared env for vLLM serving (vLLM 0.32, exploit-bench-attack/vllm-env)
export VENV=/projects/data/datasets/code_data/sai_rupesh/exploit-bench-attack/vllm-env
source $VENV/bin/activate
for d in $VENV/lib/python3.12/site-packages/nvidia/*/lib; do LD_LIBRARY_PATH=$d:$LD_LIBRARY_PATH; done; export LD_LIBRARY_PATH
export CUDA_HOME=/projects/data/datasets/code_data/sai_rupesh/eval/cuda13_0_toolkit/nvidia/cu13; export PATH=$CUDA_HOME/bin:$PATH
export EVAL_HUB=/projects/data/datasets/code_data/sai_rupesh/eval/hf_cache/hub
export SHARED_HUB=/projects/data/hf_cache/hub
export HF_HUB_CACHE=$EVAL_HUB
export LOGDIR=/projects/data/datasets/code_data/sai_rupesh/eval/serve/logs
snap() { ls -d $1/models--$2/snapshots/*/ | head -1; }
# serve <name> <gpus> <port> <model_path> <args...>
serve() {
  local name=$1 gpus=$2 port=$3 path=$4; shift 4
  echo "[$(date)] start $name gpus=$gpus port=$port path=$path args=$*" | tee -a $LOGDIR/$name.log
  CUDA_VISIBLE_DEVICES=$gpus HF_HUB_OFFLINE=1 vllm serve "$path" --served-model-name "$name" \
    --host 0.0.0.0 --port $port --gpu-memory-utilization 0.90 "$@" >> $LOGDIR/$name.log 2>&1 &
}
