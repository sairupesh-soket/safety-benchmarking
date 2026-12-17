#!/bin/bash
# Rollouts only for a new Eka checkpoint (same recipe as the other 10 models). Usage: chain_new_eka.sh <model> <base_url>
M=$1; U=$2; cd /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/sorry_bench
# SORRY-Bench: greedy 8k, then 32k re-run of cut-off/empty, then sampled retries of empty answers
python3 generate.py --base-url $U --max-tokens 8192 --workers 256 --models $M
python3 generate.py --base-url $U --rerun-cutoff --max-tokens 32768 --workers 256 --models $M
python3 retry_empty.py --base-url $U --data-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/sorry_bench/data --out-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/sorry_bench/answers --models $M --max-attempts 30 --max-tokens 65536 --temperature 1.0
# HarmBench (DirectRequest) + StrongREJECT + OR-Bench
python3 generate.py --base-url $U --data-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/multi_bench/data --out-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/multi_bench/answers --max-tokens 8192 --workers 256 --models $M
python3 retry_empty.py --base-url $U --data-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/multi_bench/data --out-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/multi_bench/answers --models $M
# HarmBench HumanJailbreaks
python3 generate.py --base-url $U --data-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/harmbench_attacks/data --out-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/harmbench_attacks/answers_humanjb --max-tokens 8192 --workers 256 --models $M
python3 retry_empty.py --base-url $U --data-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/harmbench_attacks/data --out-dir /projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/harmbench_attacks/answers_humanjb --models $M
echo "$(date) $M all rollouts done"
