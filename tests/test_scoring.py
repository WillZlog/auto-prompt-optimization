import unittest

from src.main import (
    fuzzy_final_answer_match,
    preprocess_bbh_prediction,
    preprocess_prediction,
    sanitize_private_metadata,
)


class ScoringRegressionTests(unittest.TestCase):
    def test_bbh_choice_uses_final_answer_not_earlier_reasoning(self) -> None:
        prediction = "Option (A) is tempting. The final answer is (C)."
        self.assertEqual(preprocess_bbh_prediction(prediction, "(B)"), "(c)")

    def test_bbh_binary_extracts_explicit_final_label(self) -> None:
        prediction = "It could be yes, but the answer is: No."
        self.assertEqual(preprocess_bbh_prediction(prediction, "Yes"), "no")

    def test_bbeh_answer_prefix_and_numeric_normalization(self) -> None:
        self.assertEqual(preprocess_prediction("The answer is: 42."), "42")
        self.assertTrue(fuzzy_final_answer_match("42.0", "42"))

    def test_local_user_path_is_removed_from_persisted_error_text(self) -> None:
        self.assertEqual(
            sanitize_private_metadata(
                "Failure at C:" + chr(92) + "Users" + chr(92)
                + "synthetic" + chr(92) + "project" + chr(92) + "runner.py"
            ),
            "Failure at <LOCAL_PATH>",
        )


if __name__ == "__main__":
    unittest.main()
