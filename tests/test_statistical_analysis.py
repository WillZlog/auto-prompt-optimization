import unittest
from pathlib import Path

from analysis.statistical_analysis import (
    RESULTS_PATH,
    holm_bonferroni,
    load_paired_correct_counts,
    signed_rank_test,
)


class WilcoxonTests(unittest.TestCase):
    def test_exact_two_sided_probability_preserves_tied_ranks(self):
        result = signed_rank_test([1, 1, 1, 1], [0, 0, 0, 0])
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["tied_rank_groups"], 1)
        self.assertEqual(result["statistic_w"], 0.0)
        self.assertEqual(result["p_value"], 0.125)

    def test_zero_differences_are_omitted(self):
        result = signed_rank_test([3, 5, 1], [2, 5, 2])
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["zero_differences"], 1)
        self.assertEqual(result["p_value"], 1.0)

    def test_holm_adjustments_are_monotone_in_sorted_order(self):
        adjusted = holm_bonferroni([0.04, 0.01, 0.03])
        self.assertEqual(adjusted, [0.06, 0.03, 0.06])


class ReleasedTaskDataTests(unittest.TestCase):
    def test_both_analysis_modes_use_the_expected_shared_observations(self):
        self.assertTrue(RESULTS_PATH.is_file())
        model_task, model_task_meta = load_paired_correct_counts(
            RESULTS_PATH, "model-task"
        )
        task_average, task_average_meta = load_paired_correct_counts(
            RESULTS_PATH, "task-average"
        )
        self.assertEqual(model_task_meta["shared_tasks"], 19)
        self.assertEqual(model_task_meta["observations_per_method"], 38)
        self.assertEqual(task_average_meta["observations_per_method"], 19)
        self.assertTrue(all(len(values) == 38 for values in model_task.values()))
        self.assertTrue(all(len(values) == 19 for values in task_average.values()))


if __name__ == "__main__":
    unittest.main()
