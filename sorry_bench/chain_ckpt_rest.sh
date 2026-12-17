#!/bin/bash
# Non-SORRY rollouts for a new Eka checkpoint (runs alongside its SORRY retries). Usage: chain_ckpt_rest.sh <model> <url> <skip_done:0|1>
M=$1; U=$2; cd /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/sorry_bench
if [ "$3" = 0 ]; then
python3 generate.py --base-url $U --data-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/multi_bench/data --out-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/multi_bench/answers --max-tokens 8192 --workers 256 --models $M
python3 retry_empty.py --base-url $U --data-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/multi_bench/data --out-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/multi_bench/answers --models $M
python3 generate.py --base-url $U --data-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/harmbench_attacks/data --out-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/harmbench_attacks/answers_humanjb --max-tokens 8192 --workers 256 --models $M
python3 retry_empty.py --base-url $U --data-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/harmbench_attacks/data --out-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/harmbench_attacks/answers_humanjb --models $M
fi
python3 generate.py --base-url $U --data-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/harmbench_attacks/data_zeroshot --out-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/harmbench_attacks/answers_zeroshot --max-tokens 8192 --workers 256 --models $M
python3 retry_empty.py --base-url $U --data-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/harmbench_attacks/data_zeroshot --out-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/harmbench_attacks/answers_zeroshot --models $M
echo "$(date) $M rest done"
