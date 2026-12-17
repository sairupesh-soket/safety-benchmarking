#!/bin/bash
#SBATCH --nodes=2 --ntasks-per-node=1 --gres=gpu:8 --cpus-per-task=64 --mem=0 --time=08:00:00
#SBATCH --output=/projects/data/datasets/code_data/sai_rupesh/eval/serve/p9ann/logs/glm-%x-%j.log
IT=$1; R=/projects/data/datasets/code_data/sai_rupesh/eval/serve/p9ann; E=/projects/data/datasets/code_data/sai_rupesh/exploit-bench-attack
IP=$(ip -o -4 addr show bond0 | awk '{print $4}' | cut -d/ -f1); echo "$(date) $SLURM_JOB_NODELIST head $IP"; export IP E
srun --kill-on-bad-exit=1 bash -c 'exec bash $E/serve_glm53_drain_ssh.sh $SLURM_NODEID $IP' & SV=$!
for i in $(seq 1 360); do
  [ "$(curl -s -m 60 http://$IP:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.3","messages":[{"role":"user","content":"What is 37*41? Only the number."}],"max_tokens":800,"temperature":0}' | grep -c 1517)" -ge 1 ] && { echo http://$IP:8000 > $R/url/glm$IT; echo "$(date) READY"; break; }
  kill -0 $SV 2>/dev/null || { echo "$(date) GLM DIED"; exit 1; }; sleep 10; done
while kill -0 $SV 2>/dev/null; do { [ -e $R/done/or-$IT ] || [ -e $R/done/$IT ]; } && { echo "$(date) finished, releasing"; kill $SV; break; }; sleep 20; done; wait
