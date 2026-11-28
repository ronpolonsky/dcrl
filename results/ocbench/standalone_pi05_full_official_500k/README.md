# Standalone Pi0.5 OCBench results

This directory preserves the standalone Pi0.5 SFT evaluation record used for
the OCBench task filtering analysis.

The raw per-step evaluation files were copied from:

`/projects/bgqe/rpolonsky/ocbench_pi05_sft_tuning_20261118/full_official_standalone_long_500k`

Included data:

- `raw/task_*/evals/*.json`: all 194 available evaluation JSONs for tasks 0–27;
- `raw/task_*/sft_config.json`: the recorded configuration for each task;
- `all_eval_results.csv` and `all_eval_results.jsonl`: one normalized row per task/step;
- `best_by_task.csv`: best available metric per task, choosing the earliest step on ties;
- `threshold_analysis.md`: best-result tables and the task lists for best success rate ≥8% and ≥10%;
- `experiment_protocol.md`: the protocol recorded with the experiment.

Task 27 reports `normalized_return`, not binary success rate, and is therefore
reported separately and excluded from the success-rate threshold filters.
Tasks 25 and 26 have six available evaluation steps; the other tasks have
seven. No model checkpoints, W&B runs, or large training logs are included in
this Git result archive.
