import unittest

from scripts.calibrate_retrieval import (
    candidate_thresholds,
    classification_metrics,
    matches_expected,
    select_threshold,
    validate_dataset,
)


class RetrievalCalibrationTests(unittest.TestCase):
    def test_expected_source_match(self):
        hit = {
            "page": 47,
            "kind": "table",
            "label": "Table A.1.1",
            "section": "A.1 Algorithm Selection Guide",
            "parent_id": "table_A.1.1",
        }
        self.assertTrue(matches_expected(hit, {
            "page": 47, "kind": "table", "label": "Table A.1.1"
        }))
        self.assertFalse(matches_expected(hit, {
            "page": 18, "kind": "table", "label": "Table 3.5.1"
        }))

    def test_section_prefix_match(self):
        hit = {"page": 45, "kind": "prose", "section": "9.3 Dimensionality Reduction"}
        self.assertTrue(matches_expected(hit, {
            "page": 45, "kind": "prose", "section_prefix": "9.3"
        }))

    def test_threshold_separates_classes(self):
        result = select_threshold(
            [True, True, True, False, False, False],
            [0.82, 0.88, 0.91, 0.31, 0.42, 0.50],
            max_fpr=0.10,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["recall"], 1.0)
        self.assertEqual(result["false_positive_rate"], 0.0)

    def test_no_safe_nontrivial_threshold(self):
        result = select_threshold(
            [True, True, False, False],
            [0.60, 0.70, 0.65, 0.75],
            max_fpr=0.0,
        )
        self.assertIsNone(result)

    def test_metrics(self):
        result = classification_metrics(
            [True, True, False, False],
            [0.9, 0.2, 0.8, 0.1],
            0.5,
        )
        self.assertEqual((result["tp"], result["fp"], result["tn"], result["fn"]), (1, 1, 1, 1))
        self.assertEqual(result["balanced_accuracy"], 0.5)

    def test_candidate_thresholds_are_sorted(self):
        values = candidate_thresholds([0.2, 0.8, 0.5])
        self.assertEqual(values, sorted(values))
        self.assertEqual(len(values), 4)

    def test_dataset_requires_both_classes_in_each_split(self):
        invalid = {
            "queries": [
                {"id": "p1", "split": "calibration", "answerable": True,
                 "question": "Question?", "expected_source": {"page": 5, "kind": "prose"}},
                {"id": "p2", "split": "holdout", "answerable": True,
                 "question": "Question?", "expected_source": {"page": 5, "kind": "prose"}},
            ]
        }
        with self.assertRaises(ValueError):
            validate_dataset(invalid)


if __name__ == "__main__":
    unittest.main()
