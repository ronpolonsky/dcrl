#!/usr/bin/env python3
"""Summarize per-step standalone OCBench evaluation JSON files.

The raw evaluation files remain the source of truth.  This produces compact,
reviewable tables for all available steps and for threshold filtering by best
binary success rate.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_root", type=Path, help="Directory containing task_*/evals/*.json")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--source-label",
        default=None,
        help="Provenance label written to the Markdown summary (defaults to input_root).",
    )
    return parser.parse_args()


def task_id(path: Path) -> int:
    return int(path.parent.parent.name.removeprefix("task_"))


def eval_rows(input_root: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(input_root.glob("task_*/evals/*.json")):
        payload = json.loads(path.read_text())
        task = task_id(path)
        success = payload.get("eval/success_rate")
        normalized = payload.get("eval/normalized_return")
        if success is not None:
            metric_name = "success_rate_percent"
            metric_value = float(success) * 100.0
            success_percent = metric_value
        elif normalized is not None:
            metric_name = "normalized_return"
            metric_value = float(normalized)
            success_percent = None
        else:
            raise ValueError(f"No supported metric in {path}")
        rows.append(
            {
                "task": task,
                "step": int(payload["step"]),
                "metric_name": metric_name,
                "metric_value": metric_value,
                "success_rate_percent": success_percent,
                "normalized_return": normalized,
                "mean_steps": payload.get("eval/mean_steps"),
                "source_file": str(path.relative_to(input_root)),
            }
        )
    return sorted(rows, key=lambda row: (row["task"], row["step"]))


def best_rows(rows: list[dict]) -> list[dict]:
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["task"], []).append(row)
    best: list[dict] = []
    for task, task_rows in sorted(grouped.items()):
        winner = max(task_rows, key=lambda row: (row["metric_value"], -row["step"]))
        best.append({**winner, "num_evals": len(task_rows)})
    return best


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fieldnames} for row in rows)


def fmt(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def write_markdown(
    path: Path,
    rows: list[dict],
    best: list[dict],
    source_label: str,
) -> None:
    binary_best = [row for row in best if row["metric_name"] == "success_rate_percent"]
    at8 = [row for row in binary_best if row["metric_value"] >= 8.0]
    at10 = [row for row in binary_best if row["metric_value"] >= 10.0]

    lines = [
        "# OCBench standalone Pi0.5 evaluation summary",
        "",
        "Raw per-step evaluation JSONs are included alongside this summary. "
        "For equal scores, the earliest step is selected as best.",
        "",
        f"- Source experiment: `{source_label}`",
        f"- Evaluation records: **{len(rows)}**",
        f"- Tasks: **{len(best)}** (0–27, with any missing records preserved as missing)",
        "- Task 27 uses `normalized_return`, not binary success rate; it is excluded from the threshold lists.",
        "",
        "## Best result per task",
        "",
        "| Task | Best metric | Best step | Metric type | Eval records |",
        "|---:|---:|---:|---|---:|",
    ]
    for row in best:
        lines.append(
            f"| {row['task']} | {fmt(row['metric_value'])} | {row['step']} | "
            f"{row['metric_name']} | {row['num_evals']} |"
        )

    def threshold_section(title: str, threshold: float, selected: list[dict]) -> None:
        lines.extend(["", f"## {title}", ""])
        if selected:
            lines.append("| Task | Best success rate | Step |")
            lines.append("|---:|---:|---:|")
            for row in selected:
                lines.append(f"| {row['task']} | {row['metric_value']:.2f}% | {row['step']} |")
        else:
            lines.append("No tasks meet this threshold.")
        lines.append("")
        lines.append(
            "Threshold is applied to the best available binary success-rate evaluation, "
            f"with `best >= {threshold:.0f}%`."
        )

    threshold_section("Tasks with best success rate ≥8%", 8.0, at8)
    threshold_section("Tasks with best success rate ≥10%", 10.0, at10)

    lines.extend(
        [
            "",
            "## All evaluation steps",
            "",
            "See `all_eval_results.csv` and `all_eval_results.jsonl`; each row is one task/step evaluation.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main() -> None:
    args = parse_args()
    rows = eval_rows(args.input_root)
    if not rows:
        raise SystemExit(f"No evaluation JSON files found below {args.input_root}")
    best = best_rows(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "task",
        "step",
        "metric_name",
        "metric_value",
        "success_rate_percent",
        "normalized_return",
        "mean_steps",
        "source_file",
    ]
    write_csv(args.output_dir / "all_eval_results.csv", rows, fields)
    write_csv(
        args.output_dir / "best_by_task.csv",
        best,
        fields + ["num_evals"],
    )
    with (args.output_dir / "all_eval_results.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    write_markdown(
        args.output_dir / "threshold_analysis.md",
        rows,
        best,
        args.source_label or str(args.input_root),
    )


if __name__ == "__main__":
    main()
