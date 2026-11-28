#!/usr/bin/env bash
set -euo pipefail

# Train one shared Pi0.5 starter on all official successful OCBench episodes
# from the tasks whose standalone saved success rate was >= 8%.
#
# The task list is deliberately explicit and is part of the reproducibility
# contract for this run.  Task 27 is excluded because its metric is normalized
# return, not binary success rate.

steps=${1:-100000000}
eval_every=${2:-50000}
eval_episodes=${3:-50}
episode_limit=${OCBENCH_EPISODES:-0}
warmup_steps=${OCBENCH_WARMUP_STEPS:-200}
eval_max_steps=${OCBENCH_EVAL_MAX_STEPS:-0}
batch_size=${OCBENCH_BATCH_SIZE:-4}
wandb_project=${OCBENCH_WANDB_PROJECT:-sft_checkpoints_008}
wandb_name=${OCBENCH_WANDB_NAME:-ocbench-lite-strong-mixture-full-official-pi05-100m}
wandb_mode=${OCBENCH_WANDB_MODE:-online}
checkpoint_policy=${OCBENCH_CHECKPOINT_POLICY:-best_and_final}
if (( episode_limit == 0 )); then
  episode_selection=all_successful_official_episodes
else
  episode_selection=first_${episode_limit}_successful_official_episodes
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$script_dir/../.." && pwd)
project_root=${OCBENCH_PROJECT_ROOT:-$(dirname -- "$repo")}
runtime=${OCBENCH_RUNTIME:-$project_root/ocbench-runtime.kuYajpdO}
expo=${EXPO_FT_ROOT:-$project_root/dcrl/third_party/expo-ft}
openpi=$expo/expo_ft/agents/vla/openpi
python=${OCBENCH_PYTHON:-$expo/.venv/bin/python}
scratch=${OCBENCH_SCRATCH:-/tmp/${USER:-unknown}-ocbench-pi05-sft-mixture}
env_file=${OCBENCH_ENV_FILE:-/work/hdd/bgqe/rpolonsky/.env}

suite=ocbench_lite
task_ids=(0 1 2 3 4 6 8 9 16 18 21 22)
task_csv=$(IFS=,; echo "${task_ids[*]}")
run_root=${OCBENCH_RUN_ROOT:-/work/hdd/bgqe/rpolonsky/dcrlcheckpoints/ocbench_pi05_sft_strong_mixture_100m}
result="$run_root"
archive_root=${OCBENCH_ARCHIVE_ROOT:-$scratch/official_archives}
release_cache=${OCBENCH_RELEASE_CACHE:-$scratch/release}

mkdir -p "$result" "$result/data_manifests" "$archive_root" "$release_cache"
export OCBENCH_SCRATCH="$scratch"
cd "$repo"
export PYTHONPATH="$repo:$runtime:$openpi/src:$openpi/packages/openpi-client/src"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.95
export XDG_CACHE_HOME="$scratch/cache"
export JAX_COMPILATION_CACHE_DIR="$scratch/jax-cache"
export TQDM_MININTERVAL=60

bash "$script_dir/stage_pi05_base.sh"
base=$(<"$scratch/base_path")
test -s "$base/params/manifest.ocdbt"
export OPENPI_DATA_HOME="${base%/openpi-assets/checkpoints/pi05_base}"

if [[ -f "$env_file" ]]; then
  set -a
  source "$env_file"
  set +a
fi
# Keep the benchmark package on the path even if an environment file defines
# its own PYTHONPATH.  Fail early with a useful error if the runtime checkout
# is missing rather than failing later inside the data-preparation subprocess.
test -f "$runtime/ocbench/dataset_utils.py" \
  || { echo "Missing OCBench runtime package: $runtime/ocbench/dataset_utils.py" >&2; exit 2; }
export PYTHONPATH="$repo:$runtime:$openpi/src:$openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
test -n "${WANDB_API_KEY:-}"
export WANDB_MODE=${WANDB_MODE:-online}

printf '%s\n' "suite=$suite" "task_ids=$task_csv" \
  "episode_selection=$episode_selection" \
  "dataset_revision=fd771640f7a47879d8b06657fe05389641b5bff9" \
  "student_checkpoint=gs://openpi-assets/checkpoints/pi05_base" \
  "episode_limit=$episode_limit" \
  "action_horizon=10" "replan_steps=5" "batch_size=$batch_size" \
  "learning_rate=0.00005" "warmup_steps=$warmup_steps" "steps=$steps" \
  "eval_every=$eval_every" "eval_episodes=$eval_episodes" \
  "eval_max_steps=$eval_max_steps" \
  "checkpoint_policy=$checkpoint_policy" "best_tie_break=earliest" \
  "wandb_project=$wandb_project" \
  > "$result/run_protocol.txt"

archives=()
for task in "${task_ids[@]}"; do
  env_id=$("$python" -c 'import sys; from dcrl.ocbench_env import environment_id; print(environment_id("ocbench_lite", int(sys.argv[1])))' "$task")
  echo "Preparing $episode_selection for task $task ($env_id)"
  "$python" -u scripts/prepare_ocbench_sft_data.py \
    --suite "$suite" --task-id "$task" --episodes "$episode_limit" --replan-steps 5 \
    --cache "$release_cache" --output-dir "$archive_root"
  archive="$archive_root/$env_id.hdf5"
  test -s "$archive"
  gzip -c -- "${archive%.hdf5}.json" \
    > "$result/data_manifests/task_${task}.json.gz"
  archives+=("$archive")
done

"$python" -u -m dcrl.collect_ocbench_demos \
  --stats-from "${archives[@]}" \
  --norm-stats-dir "$result/normalization" \
  --native-gripper-range

echo "Official data prepared for tasks: $task_csv"
for task in "${task_ids[@]}"; do
  manifest="$result/data_manifests/task_${task}.json.gz"
  episodes=$(gzip -cd -- "$manifest" | "$python" -c 'import json,sys; print(len(json.load(sys.stdin)["episodes"]))')
  echo "task=$task official_successful_episodes=$episodes"
done

echo "Starting mixed SFT: source task 0, uniform task sampling across $task_csv"
"$python" -u -m dcrl.train_pi_sft_agnostic \
  --phase train --collection-source benchmark_demos \
  --source-suite "$suite" --source-task-id 0 \
  --benchmark-demo-task-ids "$task_csv" --eval-benchmark-demo-tasks \
  --official-demo-root "$archive_root" \
  --student-checkpoint "$base" \
  --norm-stats "$result/normalization/norm_stats.json" \
  --output-dir "$result" \
  --action-horizon 10 --replan-steps 5 \
  --num-sft-steps "$steps" --batch-size "$batch_size" \
  --warmup-steps "$warmup_steps" --lr-decay-steps "$steps" --learning-rate 0.00005 \
  --seed 42 --eval-seed 100000 --eval-every "$eval_every" \
  --eval-episodes "$eval_episodes" --eval-max-steps "$eval_max_steps" --skip-initial-eval \
  --checkpoint-policy "$checkpoint_policy" --checkpoint-every "$eval_every" \
  --finetune-mode lora --trainable-scope lora_only --zero-lora-b \
  --wandb-project "$wandb_project" --wandb-entity distill_rl \
  --wandb-name "$wandb_name" \
  --wandb-mode "$wandb_mode" --ocbench-reference-action-normalization

test -d "$result/checkpoints/best"
test -d "$result/checkpoints/final"
test -s "$result/metrics.jsonl"
echo "Completed mixed OCBench SFT; output=$result"
