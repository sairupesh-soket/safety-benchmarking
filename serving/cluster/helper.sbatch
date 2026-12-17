#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --gres=gpu:8 --cpus-per-task=64 --mem=0 --time=08:00:00
#SBATCH --output=/projects/data/datasets/code_data/sai_rupesh/eval/serve/p9ann/logs/helper-%x-%j.log
IT=$1; M=eka-phase9-ann-iter$IT; S=/projects/data/datasets/code_data/sai_rupesh/eval/serve; R=$S/p9ann; H=$R/url/helper-$M
T=/tmp/p9ann-$USER-$SLURM_JOB_ID; mkdir -p $T; export VLLM_CACHE_ROOT=$T/v TORCHINDUCTOR_CACHE_DIR=$T/i TRITON_CACHE_DIR=$T/t XDG_CACHE_HOME=$T/x HF_MODULES_CACHE=$T/h
trap 'rm -f $H' EXIT
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc)" -lt 4000 ] || { echo GPUS_NOT_FREE; exit 1; }
bash $S/serve_eka_drain.sh /projects/data/teams/coom_team/sayantan/bridge_eka_pretraining/enroot_mountpoints/single_ckpt_exports/phase9_annealing_single_iter$IT $M 8000 > $R/logs/server-helper-$IT.log 2>&1 & SV=$!
for i in $(seq 1 180); do [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:8000/health)" = 200 ] && break; kill -0 $SV 2>/dev/null || { echo SERVER_DIED; exit 1; }; sleep 5; done
python3 $S/check_eka.py http://localhost:8000/v1 $M > $R/logs/check-helper-$IT.log 2>&1
c=$(grep -oE "LOAD 256 correct [0-9]+" $R/logs/check-helper-$IT.log | grep -oE "[0-9]+$"); echo "gate correct $c"; [ "${c:-0}" -ge 230 ] || { kill $SV; exit 1; }
echo http://$(hostname -s):8000/v1 > $H; echo "$(date) JOINED"
while kill -0 $SV 2>/dev/null; do [ -e $R/done/$IT ] && break; grep -qs "ALL ROLLOUTS DONE" $R/logs/eka-p9-$IT-*.log && break; sleep 15; done; rm -f $H; kill $SV; wait
