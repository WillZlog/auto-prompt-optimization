#!/usr/bin/env python3

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import TextIO


METHODS = ("original", "human", "one_shot", "ape", "opro")
FIELDS = (
    "method",
    "optimization_calls",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "optimization_tokens",
    "optimization_cost_usd",
    "test_accuracy",
    "gain_vs_original_pp",
    "accuracy_gain_per_dollar",
)
EXPORTS_DIR = Path(__file__).resolve().parents[1] / "results" / "exports"
PRICING_CONFIG = Path(__file__).resolve().parents[1] / "config" / "analysis_config.json"


def _number(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    return int(float(value)) if value else 0


def _is_optimization_call(row: dict[str, str]) -> bool:
    method = row["method"].lower()
    purpose = row["purpose"].lower()
    if method in {"original", "human"}:
        return False
    if method == "one_shot":
        return purpose == "generate_one_shot_candidate"
    if method in {"ape", "opro"}:
        return purpose in {
            f"generate_{method}_candidate",
            "target_dev_evaluation",
        }
    return False


def _row_cost(row: dict[str, str], prices: dict[str, dict[str, float]]) -> float:
    model = row.get("actual_model", "")
    if model not in prices:
        raise ValueError(f"No recorded price schedule for actual model {model!r}")
    model_prices = prices[model]
    input_tokens = _number(row, "input_tokens")
    cached_tokens = _number(row, "cached_input_tokens")
    output_tokens = _number(row, "output_tokens")
    return (
        max(input_tokens - cached_tokens, 0) / 1_000_000 * model_prices["input"]
        + cached_tokens / 1_000_000 * model_prices["cached_input"]
        + output_tokens / 1_000_000 * model_prices["output"]
    )


def _shared_task_accuracies(path: Path) -> dict[str, float]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    test_rows = [row for row in rows if row["split"] == "test"]
    tasks_by_target: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in test_rows:
        tasks_by_target[row["target_key"]].add((row["benchmark"], row["task"]))
    if len(tasks_by_target) < 2:
        raise ValueError("At least two target models are required for shared-task accuracy")
    shared_tasks = set.intersection(*tasks_by_target.values())
    if not shared_tasks:
        raise ValueError("No test tasks are shared by all target models")

    totals: dict[str, list[int]] = {method: [0, 0] for method in METHODS}
    for row in test_rows:
        if (row["benchmark"], row["task"]) not in shared_tasks:
            continue
        method = row["method"]
        if method not in totals:
            continue
        totals[method][0] += _number(row, "correct")
        totals[method][1] += _number(row, "completed")
    missing = [method for method, (_, completed) in totals.items() if not completed]
    if missing:
        raise ValueError(f"No completed shared-task test results for methods: {missing}")
    return {
        method: round(100 * correct / completed, 2)
        for method, (correct, completed) in totals.items()
    }


def analyze(
    exports_dir: Path,
    pricing_config: Path = PRICING_CONFIG,
) -> list[dict[str, int | float | str | None]]:
    with pricing_config.open(encoding="utf-8") as handle:
        prices = json.load(handle)["models"]
    with (exports_dir / "api_calls_analysis.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        calls = list(csv.DictReader(handle))
    successful = [row for row in calls if _number(row, "success") == 1]
    totals: dict[str, dict[str, int | float]] = {
        method: {
            "optimization_calls": 0,
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "output_tokens": 0,
            "optimization_tokens": 0,
            "optimization_cost_usd": 0.0,
        }
        for method in METHODS
    }
    for row in successful:
        method = row["method"].lower()
        if method not in totals or not _is_optimization_call(row):
            continue
        summary = totals[method]
        summary["optimization_calls"] += 1
        for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
            summary[key] += _number(row, key)
        summary["optimization_tokens"] += _number(row, "total_tokens")
        summary["optimization_cost_usd"] += _row_cost(row, prices)

    accuracies = _shared_task_accuracies(exports_dir / "results_by_task.csv")
    baseline = accuracies["original"]
    output: list[dict[str, int | float | str | None]] = []
    for method in METHODS:
        summary = totals[method]
        accuracy = accuracies[method]
        gain = None if method == "original" else round(accuracy - baseline, 2)
        cost = float(summary["optimization_cost_usd"])
        output.append(
            {
                **summary,
                "method": method,
                "test_accuracy": accuracy,
                "gain_vs_original_pp": gain,
                "accuracy_gain_per_dollar": (
                    gain / cost if gain is not None and cost > 0 else None
                ),
            }
        )
    return output


def write_rows(rows: list[dict[str, int | float | str | None]], output: TextIO) -> None:
    writer = csv.DictWriter(output, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exports-dir", type=Path, default=EXPORTS_DIR)
    parser.add_argument("--pricing-config", type=Path, default=PRICING_CONFIG)
    parser.add_argument("--output", type=Path, help="Write CSV to a new file instead of stdout")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error(f"Refusing to overwrite existing file: {args.output}")
    rows = analyze(args.exports_dir, args.pricing_config)
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            write_rows(rows, handle)
    else:
        write_rows(rows, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
