import unittest

from app.retrieval_gate import (
    evaluate_retrieval_gate,
    DENSE_THRESHOLD,
)


class RetrievalGateTests(unittest.TestCase):

    def test_strong_dense_score_passes(self):
        result = evaluate_retrieval_gate([
            {
                "dense_score": 0.80,
                "lexical_score": 0.20,
            }
        ])

        self.assertTrue(result["passed"])
        self.assertEqual(result["reason"], "accepted")

    def test_weak_dense_score_fails(self):
        result = evaluate_retrieval_gate([
            {
                "dense_score": 0.50,
                "lexical_score": 0.30,
            }
        ])

        self.assertFalse(result["passed"])
        self.assertEqual(
            result["reason"],
            "below_dense_threshold",
        )

    def test_low_lexical_score_does_not_block(self):
        result = evaluate_retrieval_gate([
            {
                "dense_score": 0.80,
                "lexical_score": 0.01,
            }
        ])

        self.assertTrue(result["passed"])

    def test_missing_lexical_score_does_not_block(self):
        result = evaluate_retrieval_gate([
            {
                "dense_score": 0.80,
            }
        ])

        self.assertTrue(result["passed"])
        self.assertIsNone(result["lexical_score"])

    def test_invalid_lexical_score_does_not_block(self):
        result = evaluate_retrieval_gate([
            {
                "dense_score": 0.80,
                "lexical_score": 1.50,
            }
        ])

        self.assertTrue(result["passed"])
        self.assertIsNone(result["lexical_score"])

    def test_boundary_threshold_passes(self):
        result = evaluate_retrieval_gate([
            {
                "dense_score": DENSE_THRESHOLD,
                "lexical_score": 0.10,
            }
        ])

        self.assertTrue(result["passed"])

    def test_empty_chunks_rejected(self):
        result = evaluate_retrieval_gate([])

        self.assertFalse(result["passed"])
        self.assertEqual(
            result["reason"],
            "no_retrieved_chunks",
        )

    def test_missing_dense_score_rejected(self):
        result = evaluate_retrieval_gate([
            {
                "lexical_score": 0.50,
            }
        ])

        self.assertFalse(result["passed"])
        self.assertEqual(
            result["reason"],
            "missing_or_invalid_dense_score",
        )

    def test_invalid_dense_score_rejected(self):
        result = evaluate_retrieval_gate([
            {
                "dense_score": float("nan"),
                "lexical_score": 0.20,
            }
        ])

        self.assertFalse(result["passed"])

    def test_only_top_ranked_chunk_is_checked(self):
        result = evaluate_retrieval_gate([
            {
                "dense_score": 0.50,
                "lexical_score": 0.05,
            },
            {
                "dense_score": 0.90,
                "lexical_score": 0.30,
            },
        ])

        self.assertFalse(result["passed"])

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_retrieval_gate(
                [{"dense_score": 0.80}],
                dense_threshold=2.0,
            )

    def test_out_of_range_dense_score_rejected(self):
        result = evaluate_retrieval_gate([
            {
                "dense_score": 1.50,
                "lexical_score": 0.20,
            }
        ])

        self.assertFalse(result["passed"])
        self.assertEqual(
            result["reason"],
            "missing_or_invalid_dense_score",
        )


if __name__ == "__main__":
    unittest.main()
