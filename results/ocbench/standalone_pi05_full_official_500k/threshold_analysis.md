# OCBench standalone Pi0.5 evaluation summary

Raw per-step evaluation JSONs are included alongside this summary. For equal scores, the earliest step is selected as best.

- Source experiment: `/projects/bgqe/rpolonsky/ocbench_pi05_sft_tuning_20261118/full_official_standalone_long_500k`
- Evaluation records: **194**
- Tasks: **28** (0–27, with any missing records preserved as missing)
- Task 27 uses `normalized_return`, not binary success rate; it is excluded from the threshold lists.

## Best result per task

| Task | Best metric | Best step | Metric type | Eval records |
|---:|---:|---:|---|---:|
| 0 | 64.00 | 350000 | success_rate_percent | 7 |
| 1 | 24.00 | 350000 | success_rate_percent | 7 |
| 2 | 38.00 | 300000 | success_rate_percent | 7 |
| 3 | 12.00 | 350000 | success_rate_percent | 7 |
| 4 | 24.00 | 300000 | success_rate_percent | 7 |
| 5 | 6.00 | 350000 | success_rate_percent | 7 |
| 6 | 8.00 | 350000 | success_rate_percent | 7 |
| 7 | 2.00 | 250000 | success_rate_percent | 7 |
| 8 | 70.00 | 350000 | success_rate_percent | 7 |
| 9 | 10.00 | 300000 | success_rate_percent | 7 |
| 10 | 6.00 | 300000 | success_rate_percent | 7 |
| 11 | 6.00 | 350000 | success_rate_percent | 7 |
| 12 | 2.00 | 250000 | success_rate_percent | 7 |
| 13 | 0.00 | 50000 | success_rate_percent | 7 |
| 14 | 0.00 | 50000 | success_rate_percent | 7 |
| 15 | 6.00 | 350000 | success_rate_percent | 7 |
| 16 | 14.00 | 350000 | success_rate_percent | 7 |
| 17 | 4.00 | 250000 | success_rate_percent | 7 |
| 18 | 10.00 | 350000 | success_rate_percent | 7 |
| 19 | 0.00 | 50000 | success_rate_percent | 7 |
| 20 | 0.00 | 50000 | success_rate_percent | 7 |
| 21 | 20.00 | 350000 | success_rate_percent | 7 |
| 22 | 8.00 | 350000 | success_rate_percent | 7 |
| 23 | 0.00 | 50000 | success_rate_percent | 7 |
| 24 | 2.00 | 250000 | success_rate_percent | 7 |
| 25 | 0.00 | 50000 | success_rate_percent | 6 |
| 26 | 0.00 | 50000 | success_rate_percent | 6 |
| 27 | 28.80 | 200000 | normalized_return | 7 |

## Tasks with best success rate ≥8%

| Task | Best success rate | Step |
|---:|---:|---:|
| 0 | 64.00% | 350000 |
| 1 | 24.00% | 350000 |
| 2 | 38.00% | 300000 |
| 3 | 12.00% | 350000 |
| 4 | 24.00% | 300000 |
| 6 | 8.00% | 350000 |
| 8 | 70.00% | 350000 |
| 9 | 10.00% | 300000 |
| 16 | 14.00% | 350000 |
| 18 | 10.00% | 350000 |
| 21 | 20.00% | 350000 |
| 22 | 8.00% | 350000 |

Threshold is applied to the best available binary success-rate evaluation, with `best >= 8%`.

## Tasks with best success rate ≥10%

| Task | Best success rate | Step |
|---:|---:|---:|
| 0 | 64.00% | 350000 |
| 1 | 24.00% | 350000 |
| 2 | 38.00% | 300000 |
| 3 | 12.00% | 350000 |
| 4 | 24.00% | 300000 |
| 8 | 70.00% | 350000 |
| 9 | 10.00% | 300000 |
| 16 | 14.00% | 350000 |
| 18 | 10.00% | 350000 |
| 21 | 20.00% | 350000 |

Threshold is applied to the best available binary success-rate evaluation, with `best >= 10%`.

## All evaluation steps

See `all_eval_results.csv` and `all_eval_results.jsonl`; each row is one task/step evaluation.
