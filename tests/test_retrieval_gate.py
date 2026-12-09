
import unittest

from app.retrieval_gate import (
    evaluate_retrieval_gate,
    DENSE_THRESHOLD,
    LEXICAL_THRESHOLD,
)


class RetrievalGateTests(unittest.TestCase):

    def test_both_scores_pass(self):
        result = evaluate_retrieval_gate([
            {"dense_score": 0.7699, "lexical_score": 0.1520}
        ])

        self.assertTrue(result["passed"])
        self.assertEqual(result["reason"], "accepted")

    def test_dense_score_fails(self):
        result = evaluate_retrieval_gate([
            {"dense_score": 0.50, "lexical_score": 0.20}
        ])

        self.assertFalse(result["passed"])

    def test_lexical_score_fails(self):
        result = evaluate_retrieval_gate([
            {"dense_score": 0.80, "lexical_score": 0.0645}
        ])

        self.assertFalse(result["passed"])

    def test_both_scores_fail(self):
        result = evaluate_retrieval_gate([
            {"dense_score": 0.40, "lexical_score": 0.05}
        ])

        self.assertFalse(result["passed"])

    def test_boundary_values_pass(self):
        result = evaluate_retrieval_gate([
            {
                "dense_score": DENSE_THRESHOLD,
                "lexical_score": LEXICAL_THRESHOLD,
            }
        ])

        self.assertTrue(result["passed"])

    def test_empty_chunks_rejected(self):
        result = evaluate_retrieval_gate([])

        self.assertFalse(result["passed"])
        self.assertEqual(
            result["reason"], "no_retrieved_chunks"
        )

    def test_missing_scores_rejected(self):
        result = evaluate_retrieval_gate([
            {"dense_score": 0.80}
        ])

        self.assertFalse(result["passed"])
        self.assertEqual(
            result["reason"], "missing_or_invalid_scores"
        )

    def test_invalid_scores_rejected(self):
        result = evaluate_retrieval_gate([
            {
                "dense_score": float("nan"),
                "lexical_score": 0.20
            }
        ])

        self.assertFalse(result["passed"])

    def test_only_top_ranked_chunk_is_checked(self):
        result = evaluate_retrieval_gate([
            {"dense_score": 0.50, "lexical_score": 0.05},
            {"dense_score": 0.90, "lexical_score": 0.30},
        ])

        self.assertFalse(result["passed"])

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_retrieval_gate(
                [{"dense_score": 0.8, "lexical_score": 0.2}],
                dense_threshold=2.0,
            )

    def test_out_of_range_dense_score_rejected(self):
        result = evaluate_retrieval_gate([
            {
                "dense_score": 1.50,
                "lexical_score": 0.20
            }
        ])

        self.assertFalse(result["passed"])
        self.assertEqual(
            result["reason"],
            "missing_or_invalid_scores"
        )

    def test_out_of_range_lexical_score_rejected(self):
        result = evaluate_retrieval_gate([
            {
                "dense_score": 0.80,
                "lexical_score": 1.50
            }
        ])

        self.assertFalse(result["passed"])
        self.assertEqual(
            result["reason"],
            "missing_or_invalid_scores"
        )


if __name__ == "__main__":
    unittest.main()
