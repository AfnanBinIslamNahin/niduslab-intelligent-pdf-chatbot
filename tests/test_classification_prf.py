import unittest

from app.calculator import calculate, CalculationError


class ClassificationPRFTests(unittest.TestCase):

    def test_three_input_metrics(self):
        answer = calculate(
            "classification_prf",
            [[80.0], [40.0], [20.0]]
        )

        self.assertIn("66.67%", answer)
        self.assertIn("80.00%", answer)
        self.assertIn("72.73%", answer)

    def test_missing_input_rejected(self):
        with self.assertRaises(CalculationError):
            calculate(
                "classification_prf",
                [[80.0], [40.0]]
            )

    def test_negative_count_rejected(self):
        with self.assertRaises(CalculationError):
            calculate(
                "classification_prf",
                [[80.0], [-40.0], [20.0]]
            )

    def test_zero_denominator(self):
        answer = calculate(
            "classification_prf",
            [[0.0], [0.0], [0.0]]
        )

        self.assertEqual(answer.count("undefined"), 3)


if __name__ == "__main__":
    unittest.main()
