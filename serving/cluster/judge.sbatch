#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --gres=gpu:8 --cpus-per-task=64 --mem=0 --time=08:00:00
#SBATCH --output=/projects/data/datasets/code_data/sai_rupesh/eval/serve/p9ann/logs/judge-%x-%j.log
# $1 = sorry0|sorry1|tr0|tr1|hbsr
S=/projects/data/datasets/code_data/sai_rupesh/eval/serve; R=$S/p9ann; B=/projects/data/datasets/code_data/sai_rupesh/safety-benchmarking
T=/tmp/p9ann-$USER-$SLURM_JOB_ID; mkdir -p $T; export VLLM_CACHE_ROOT=$T/v TORCHINDUCTOR_CACHE_DIR=$T/i TRITON_CACHE_DIR=$T/t XDG_CACHE_HOME=$T/x
sed "s#/tmp/\([a-z]*\)-cache-\$USER#$T/\1#g" $S/serve_translator.sh > $T/tr.sh
h=$(hostname -s); P=()
case $1 in
 sorry*) bash $B/sorry_bench/serve_judge.sh & P+=($!); W="8010:$1";;
 tr*) bash $T/tr.sh & P+=($!); W="8200:$1";;
 hbsr) bash $B/multi_bench/serve_judges.sh harmbench & P+=($!); bash $B/multi_bench/serve_judges.sh strongreject & P+=($!); W="8020:hb 8022:sr";; esac
for x in $W; do for i in $(seq 1 240); do [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:${x%%:*}/v1/models)" = 200 ] && { echo http://$h:${x%%:*} > $R/url/${x#*:}; echo "READY $x"; break; }; sleep 5; done; done
while :; do [ $(ls $R/done | grep -cE '^[0-9]+$') -ge 14 ] && break; for p in "${P[@]}"; do kill -0 $p 2>/dev/null || { echo "DIED $p"; exit 1; }; done; sleep 20; done; kill "${P[@]}"; wait
