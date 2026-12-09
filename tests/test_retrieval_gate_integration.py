import json
import unittest

from app.answer_generator import answer_question, REFUSAL


def make_chunk(dense, lexical=None):
    return {
        "id": "test_formula_001",
        "parent_id": "test_formula",
        "kind": "formula",
        "section": "Test section",
        "page": 16,
        "label": "",
        "text": "sigmoid(z) = 1 / (1 + exp(-z))",
        "dense_score": dense,
        "lexical_score": lexical,
    }


class RetrievalGateIntegrationTests(unittest.TestCase):

    def test_weak_retrieval_skips_gemini(self):
        called = {"value": False}

        def fake_generate(prompt):
            called["value"] = True
            return json.dumps({
                "status": "insufficient",
                "answer": "",
                "source_ids": [],
            })

        result = answer_question(
            "Question outside the book?",
            retrieve_fn=lambda q, top_k: [
                make_chunk(0.50, 0.05)
            ],
            generate_fn=fake_generate,
        )

        self.assertFalse(called["value"])
        self.assertEqual(
            result,
            {"answer": REFUSAL, "sources": []},
        )

    def test_strong_retrieval_calls_gemini(self):
        called = {"value": False}

        def fake_generate(prompt):
            called["value"] = True

            self.assertIn("sigmoid", prompt)

            return json.dumps({
                "status": "insufficient",
                "answer": "",
                "source_ids": [],
            })

        result = answer_question(
            "Question supported by the book?",
            retrieve_fn=lambda q, top_k: [
                make_chunk(0.80, 0.20)
            ],
            generate_fn=fake_generate,
        )

        self.assertTrue(called["value"])
        self.assertEqual(
            result,
            {"answer": REFUSAL, "sources": []},
        )

    def test_strong_dense_with_weak_lexical_calls_gemini(self):
        called = {"value": False}

        def fake_generate(prompt):
            called["value"] = True

            return json.dumps({
                "status": "insufficient",
                "answer": "",
                "source_ids": [],
            })

        result = answer_question(
            "Question supported by the book?",
            retrieve_fn=lambda q, top_k: [
                make_chunk(0.80, 0.01)
            ],
            generate_fn=fake_generate,
        )

        self.assertTrue(called["value"])
        self.assertEqual(
            result,
            {"answer": REFUSAL, "sources": []},
        )


if __name__ == "__main__":
    unittest.main()
