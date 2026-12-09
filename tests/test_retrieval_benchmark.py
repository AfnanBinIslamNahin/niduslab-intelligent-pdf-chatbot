
import unittest
import math

from scripts.evaluate_retrieval_benchmark import (
    matches_expected_source,
    calculate_retrieval_metrics,
    calculate_classification_metrics,
)


class RetrievalBenchmarkTests(unittest.TestCase):

    def test_expected_source_match(self):
        hit = {
            "page": 47,
            "kind": "table",
            "section": "A.1 Algorithm Selection Guide",
            "label": "Table A.1.1",
        }

        expected = {
            "page": 47,
            "kind": "table",
            "section_prefix": "A.1",
            "label": "Table A.1.1",
        }

        self.assertTrue(
            matches_expected_source(hit, expected)
        )

    def test_wrong_page_rejected(self):
        hit = {
            "page": 10,
            "kind": "prose",
            "section": "1.1 Test",
            "label": "",
        }

        expected = {
            "page": 5,
            "kind": "prose",
            "section_prefix": "1.1",
        }

        self.assertFalse(
            matches_expected_source(hit, expected)
        )

    def test_wrong_section_rejected(self):
        hit = {
            "page": 5,
            "kind": "prose",
            "section": "1.2 Features",
            "label": "",
        }

        expected = {
            "page": 5,
            "kind": "prose",
            "section_prefix": "1.1",
        }

        self.assertFalse(
            matches_expected_source(hit, expected)
        )

    def test_retrieval_metrics(self):
        result = calculate_retrieval_metrics(
            [1, 2, None],
            k_values=(1, 3),
        )

        # Six-decimal tolerance handles rounded metric outputs.
        self.assertAlmostEqual(
            result["recall@1"],
            1 / 3,
            places=6,
        )

        self.assertAlmostEqual(
            result["recall@3"],
            2 / 3,
            places=6,
        )

        self.assertAlmostEqual(
            result["precision@3"],
            2 / 9,
            places=6,
        )

        self.assertAlmostEqual(
            result["mrr@3"],
            0.5,
            places=6,
        )

        self.assertAlmostEqual(
            result["ndcg@3"],
            (1 + 1 / math.log2(3)) / 3,
            places=6,
        )

    def test_classification_metrics(self):
        result = calculate_classification_metrics(
            [True, True, False, False],
            [True, False, True, False],
        )

        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["tn"], 1)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["fn"], 1)

        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["f1"], 0.5)

    def test_invalid_classification_inputs(self):
        with self.assertRaises(ValueError):
            calculate_classification_metrics(
                [True, False],
                [True],
            )

    def test_empty_ranks_rejected(self):
        with self.assertRaises(ValueError):
            calculate_retrieval_metrics([])


if __name__ == "__main__":
    unittest.main()
