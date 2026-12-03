#!/usr/bin/env python3

import argparse
import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import TextIO


METHODS = ("original", "human", "one_shot", "ape", "opro")
RESULTS_PATH = Path(__file__).resolve().parents[1] / "results" / "exports" / "results_by_task.csv"
ALPHA = 0.05


def load_paired_correct_counts(
    path: Path, mode: str
) -> tuple[dict[str, list[int]], dict[str, int]]:
    if mode not in {"model-task", "task-average"}:
        raise ValueError(f"Unsupported analysis mode: {mode}")

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    test_rows = [row for row in rows if row["split"] == "test"]
    targets = sorted({row["target_key"] for row in test_rows})
    if len(targets) != 2:
        raise ValueError(f"Expected two target models, found {len(targets)}")

    tasks_by_target: dict[str, set[tuple[str, str]]] = defaultdict(set)
    observations: dict[tuple[str, str, str, str], tuple[int, int]] = {}
    for row in test_rows:
        method = row["method"]
        if method not in METHODS:
            continue
        task = (row["benchmark"], row["task"])
        target = row["target_key"]
        key = (method, target, *task)
        if key in observations:
            raise ValueError(f"Duplicate task-level test result for {key}")
        correct = int(row["correct"])
        completed = int(row["completed"])
        excluded = int(row["excluded"])
        if completed != 70 or excluded != 0:
            raise ValueError(
                f"Expected 70 completed, non-excluded test examples for {key}; "
                f"found completed={completed}, excluded={excluded}"
            )
        observations[key] = (correct, completed)
        tasks_by_target[target].add(task)

    shared_tasks = set.intersection(*(tasks_by_target[target] for target in targets))
    if len(shared_tasks) != 19:
        raise ValueError(f"Expected 19 shared tasks, found {len(shared_tasks)}")

    result: dict[str, list[int]] = {method: [] for method in METHODS}
    if mode == "model-task":
        paired_keys = [
            (target, *task)
            for task in sorted(shared_tasks)
            for target in targets
        ]
        for method in METHODS:
            for target, benchmark, task_name in paired_keys:
                key = (method, target, benchmark, task_name)
                if key not in observations:
                    raise ValueError(f"Missing test result for {key}")
                result[method].append(observations[key][0])
    else:
        for method in METHODS:
            for benchmark, task_name in sorted(shared_tasks):
                counts = []
                for target in targets:
                    key = (method, target, benchmark, task_name)
                    if key not in observations:
                        raise ValueError(f"Missing test result for {key}")
                    counts.append(observations[key])
                if sum(completed for _, completed in counts) != 140:
                    raise ValueError(
                        f"Expected 140 total examples for {benchmark}:{task_name}"
                    )
                result[method].append(sum(correct for correct, _ in counts))

    metadata = {
        "target_models": len(targets),
        "shared_tasks": len(shared_tasks),
        "observations_per_method": len(result[METHODS[0]]),
    }
    return result, metadata


def signed_rank_test(left: list[int], right: list[int]) -> dict[str, int | float]:
    if len(left) != len(right):
        raise ValueError("Paired samples must have equal lengths")
    differences = [a - b for a, b in zip(left, right)]
    nonzero = [(abs(value), value > 0) for value in differences if value]
    if not nonzero:
        return {
            "n": 0,
            "zero_differences": len(differences),
            "tied_rank_groups": 0,
            "statistic_w": 0.0,
            "p_value": 1.0,
        }

    nonzero.sort(key=lambda pair: pair[0])
    rank_units: list[tuple[int, bool]] = []
    tied_rank_groups = 0
    index = 0
    while index < len(nonzero):
        end = index + 1
        while end < len(nonzero) and nonzero[end][0] == nonzero[index][0]:
            end += 1
        if end - index > 1:
            tied_rank_groups += 1
        doubled_average_rank = (index + 1) + end
        for _, positive in nonzero[index:end]:
            rank_units.append((doubled_average_rank, positive))
        index = end

    positive_rank_sum_twice = sum(rank for rank, positive in rank_units if positive)
    total_rank_sum_twice = sum(rank for rank, _ in rank_units)
    observed_distance = abs(2 * positive_rank_sum_twice - total_rank_sum_twice)

    subset_counts = {0: 1}
    for rank, _ in rank_units:
        updated = subset_counts.copy()
        for subtotal, count in subset_counts.items():
            updated[subtotal + rank] = updated.get(subtotal + rank, 0) + count
        subset_counts = updated

    extreme_assignments = sum(
        count
        for subtotal, count in subset_counts.items()
        if abs(2 * subtotal - total_rank_sum_twice) >= observed_distance
    )
    p_value = extreme_assignments / (1 << len(nonzero))
    positive_rank_sum = positive_rank_sum_twice / 2
    negative_rank_sum = (total_rank_sum_twice - positive_rank_sum_twice) / 2
    return {
        "n": len(nonzero),
        "zero_differences": len(differences) - len(nonzero),
        "tied_rank_groups": tied_rank_groups,
        "statistic_w": min(positive_rank_sum, negative_rank_sum),
        "p_value": p_value,
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda index: (p_values[index], index))
    adjusted = [0.0] * len(p_values)
    running_max = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        running_max = max(running_max, min(1.0, (count - rank) * p_values[index]))
        adjusted[index] = running_max
    return adjusted


def run_analysis(path: Path, mode: str) -> dict[str, object]:
    samples, metadata = load_paired_correct_counts(path, mode)
    comparisons: list[dict[str, object]] = []
    for method_a, method_b in itertools.combinations(METHODS, 2):
        test = signed_rank_test(samples[method_a], samples[method_b])
        comparisons.append(
            {"method_a": method_a, "method_b": method_b, **test}
        )

    adjusted = holm_bonferroni(
        [float(comparison["p_value"]) for comparison in comparisons]
    )
    for comparison, corrected in zip(comparisons, adjusted):
        comparison["holm_adjusted_p_value"] = corrected
        comparison["reject_at_0_05"] = corrected <= ALPHA

    return {
        "mode": mode,
        "paired_observation_definition": (
            "one integer correct-answer count per target model and shared task"
            if mode == "model-task"
            else "sum of the two target models' integer correct-answer counts per shared task"
        ),
        "test": "two-sided exact Wilcoxon signed-rank; zero differences omitted; tied absolute differences receive average ranks",
        "multiple_testing": "Holm-Bonferroni across the ten method pairs",
        "alpha": ALPHA,
        **metadata,
        "comparisons": comparisons,
    }


def write_json(result: dict[str, object], output: TextIO) -> None:
    json.dump(result, output, indent=2, sort_keys=True)
    output.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("model-task", "task-average"),
        default="model-task",
    )
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error(f"Refusing to overwrite existing file: {args.output}")
    result = run_analysis(args.results, args.mode)
    if args.output:
        with args.output.open("w", encoding="utf-8") as handle:
            write_json(result, handle)
    else:
        write_json(result, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
