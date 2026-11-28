#!/usr/bin/env bash
# Short isolated same-node multi-GPU throughput benchmark.
# This does not write persistent checkpoints or W&B runs.
#SBATCH --job-name=ocbench-2gpu-bench
#SBATCH --partition=gpuA100x4
#SBATCH --account=bgqe-delta-gpu
#SBATCH --qos=bgqe-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --time=00:30:00
#SBATCH --output=/work/hdd/bgqe/rpolonsky/ocbench_2gpu_bench_%j.out
#SBATCH --open-mode=truncate

set -euo pipefail

root=/tmp/rpolonsky-ocbench-2gpu-bench
sock="$root/tmux.sock"
session=ocbench-2gpu-benchmark
launcher=/projects/bgqe/rpolonsky/dcrl-ocbench/scripts/ocbench/run_pi05_strong_mixture_100m.sh
mkdir -p "$root"
rm -f "$sock"

tmux -S "$sock" new-session -d -s "$session" bash -lc \
  "export OCBENCH_RUN_ROOT='$root/run' OCBENCH_SCRATCH='$root/scratch' OCBENCH_BATCH_SIZE=4 OCBENCH_EPISODES=1 OCBENCH_WARMUP_STEPS=1 OCBENCH_EVAL_MAX_STEPS=1 OCBENCH_CHECKPOINT_POLICY=none OCBENCH_WANDB_MODE=disabled OCBENCH_WANDB_PROJECT=sft_checkpoints_008_benchmark OCBENCH_WANDB_NAME=ocbench-2gpu-benchmark; exec '$launcher' 100 100 1 > '$root/run.log' 2>&1"

while tmux -S "$sock" has-session -t "$session" 2>/dev/null; do
  sleep 30
done

test -s "$root/run.log"
tail -40 "$root/run.log"
