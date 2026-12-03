import csv
import tempfile
import unittest
from pathlib import Path

from analysis.analyze_results import _shared_task_accuracies


class SharedTaskAnalysisTests(unittest.TestCase):
    def test_accuracy_uses_only_tasks_shared_by_all_targets(self) -> None:
        methods = ("original", "human", "one_shot", "ape", "opro")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "results_by_task.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=(
                        "target_key",
                        "method",
                        "split",
                        "benchmark",
                        "task",
                        "correct",
                        "completed",
                    ),
                )
                writer.writeheader()
                for target, tasks in (
                    ("anthropic", ("shared",)),
                    ("openai", ("shared", "target_only")),
                ):
                    for method in methods:
                        for task in tasks:
                            writer.writerow(
                                {
                                    "target_key": target,
                                    "method": method,
                                    "split": "test",
                                    "benchmark": "bbh",
                                    "task": task,
                                    "correct": 1 if task == "shared" else 0,
                                    "completed": 1,
                                }
                            )

            accuracies = _shared_task_accuracies(path)

        self.assertEqual(accuracies, {method: 100.0 for method in methods})


if __name__ == "__main__":
    unittest.main()
