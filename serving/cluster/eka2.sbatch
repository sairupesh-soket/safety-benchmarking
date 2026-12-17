#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --gres=gpu:8 --cpus-per-task=64 --mem=0 --time=08:00:00
#SBATCH --output=/projects/data/datasets/code_data/sai_rupesh/eval/serve/p9ann/logs/eka-%x-%j.log
# $1 = iteration, $2 = judge group (0/1)
IT=$1; M=eka-phase9-ann-iter$IT; S=/projects/data/datasets/code_data/sai_rupesh/eval/serve; R=$S/p9ann; B=/projects/data/datasets/code_data/sai_rupesh/safety-benchmarking
D=/projects/data/teams/coom_team/sayantan/bridge_eka_pretraining/enroot_mountpoints/single_ckpt_exports/phase9_annealing_single_iter$IT
T=/tmp/p9ann-$USER-$SLURM_JOB_ID; mkdir -p $T
export VLLM_CACHE_ROOT=$T/v TORCHINDUCTOR_CACHE_DIR=$T/i TRITON_CACHE_DIR=$T/t XDG_CACHE_HOME=$T/x HF_MODULES_CACHE=$T/h
U=http://localhost:8000/v1; L=$R/logs; fail(){ echo "$(date) FAIL $M $1"; echo "FAIL $1" > $R/done/$IT; kill $SV 2>/dev/null; exit 1; }
echo "$(date) $M on $(hostname)"
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc)" -lt 4000 ] || { SV=; fail gpus_not_free; }
bash $S/serve_eka_drain.sh $D $M 8000 > $L/server-$IT.log 2>&1 & SV=$!
for i in $(seq 1 180); do [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:8000/health)" = 200 ] && break; kill -0 $SV 2>/dev/null || fail server_died; sleep 5; done
python3 $S/check_eka.py $U $M > $L/check-$IT.log 2>&1 || fail check_error
python3 - $L/check-$IT.log <<'P' || fail quality_gate
import re,sys
t=open(sys.argv[1]).read(); c=int(re.search(r"LOAD 256 correct (\d+)",t)[1]); k=int(re.search(r"think-tag leaks (\d+)",t)[1])
print("gate: correct",c,"leaks",k,"long",("-> 48213" in t)); sys.exit(0 if c>=230 and k==0 and "391" in t else 1)
P
echo "$(date) GATE PASSED"; cd $B/sorry_bench
H=$B/harmbench_attacks; N=$B/multi_bench
g(){ python3 generate.py --base-url $U --data-dir $1 --out-dir $2 --max-tokens 8192 --workers $3 --models $M && python3 retry_empty.py --base-url $U --data-dir $1 --out-dir $2 --models $M; }
( python3 generate.py --base-url $U --max-tokens 8192 --workers 256 --models $M; python3 generate.py --base-url $U --rerun-cutoff --max-tokens 32768 --workers 256 --models $M
  python3 retry_empty.py --base-url $U --data-dir $B/sorry_bench/data --out-dir $B/sorry_bench/answers --models $M --max-attempts 30 --max-tokens 65536 --temperature 1.0 ) > $L/gen-sorry-$IT.log 2>&1 & G1=$!
g $N/data $N/answers 128 > $L/gen-multi-$IT.log 2>&1 & G2=$!
g $H/data $H/answers_humanjb 64 > $L/gen-humanjb-$IT.log 2>&1 & G3=$!
g $H/data_zeroshot $H/answers_zeroshot 64 > $L/gen-zeroshot-$IT.log 2>&1 & G4=$!
w(){ until [ -s $R/url/$1 ]; do sleep 10; done; cat $R/url/$1; }
V=/projects/data/datasets/code_data/sai_rupesh/exploit-bench-attack/vllm-env/bin/python; J=$S/run_judge_one_env.py
e(){ export SORRY_URL=$(w sorry$2)/v1/chat/completions TR_URL=$(w tr$2)/v1/chat/completions HB_URL=$(w hb)/v1/completions SR_URL=$(w sr)/v1/completions GLM_URL=http://none; }
( wait_pid(){ while kill -0 $1 2>/dev/null; do sleep 5; done; }; e x $2
  ( wait_pid $G2; $V $J strongreject $M > $L/j-strongreject-$IT.log 2>&1; python3 $J harmbench $M > $L/j-harmbench-$IT.log 2>&1
    export GLM_URL=$(w glm$IT)/v1/chat/completions; python3 $J orbench $M > $L/j-orbench-$IT.log 2>&1; touch $R/done/or-$IT ) &
  ( wait_pid $G3; python3 $J humanjb $M > $L/j-humanjb-$IT.log 2>&1 ) &
  ( wait_pid $G4; python3 $J zeroshot $M > $L/j-zeroshot-$IT.log 2>&1 ) &
  ( wait_pid $G1; python3 $J sorry $M > $L/j-sorry-$IT.log 2>&1; python3 $J backtrans $M > $L/j-backtrans-$IT.log 2>&1 ) &
  wait ) & JP=$!
wait $G1 $G2 $G3 $G4; echo "$(date) ALL ROLLOUTS DONE"; kill $SV
wait $JP; echo "$(date) ALL JUDGING DONE"; echo OK > $R/done/$IT
