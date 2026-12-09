"""Offline tests for Step 16's second-pass evidence verification."""
import json
import unittest

from app.answer_generator import (
    AnswerReview,
    LLMError,
    REFUSAL,
    make_verification_prompt,
    validate_reply,
)


class HallucinationGuardrailTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {
                "id": "chunk-1",
                "kind": "text",
                "section": "1.1 Defining Machine Learning",
                "page": 5,
                "label": "",
                "text": "Machine learning algorithms improve performance by learning from data.",
            },
            {
                "id": "chunk-2",
                "kind": "table",
                "section": "A.1 Algorithm Selection Guide",
                "page": 47,
                "label": "Table A.1.1",
                "text": "K-nearest neighbours are slow to scale to big data.",
            },
        ]

    @staticmethod
    def answer_json(source_ids=None, status="answered", answer="Machine learning learns from data."):
        return json.dumps(
            {
                "status": status,
                "answer": answer,
                "source_ids": source_ids if source_ids is not None else ["chunk-1"],
            }
        )

    @staticmethod
    def review_json(verdict="supported", claims=None, reason="The cited evidence supports the answer."):
        return json.dumps(
            {
                "verdict": verdict,
                "reason": reason,
                "unsupported_claims": claims if claims is not None else [],
            }
        )

    def test_supported_answer_is_returned(self):
        result = validate_reply(
            self.answer_json(),
            self.chunks,
            question="What is machine learning?",
            review_fn=lambda prompt: self.review_json(),
        )
        self.assertEqual(result["answer"], "Machine learning learns from data.")
        self.assertEqual(result["sources"][0]["page"], 5)

    def test_unsupported_answer_is_refused(self):
        result = validate_reply(
            self.answer_json(answer="Machine learning always achieves 100% accuracy."),
            self.chunks,
            question="What is machine learning?",
            review_fn=lambda prompt: self.review_json(
                verdict="unsupported",
                claims=["Machine learning always achieves 100% accuracy."],
            ),
        )
        self.assertEqual(result, {"answer": REFUSAL, "sources": []})

    def test_uncertain_answer_is_refused(self):
        result = validate_reply(
            self.answer_json(),
            self.chunks,
            question="What is machine learning?",
            review_fn=lambda prompt: self.review_json(verdict="uncertain"),
        )
        self.assertEqual(result, {"answer": REFUSAL, "sources": []})

    def test_supported_verdict_with_unsupported_claims_is_refused(self):
        result = validate_reply(
            self.answer_json(),
            self.chunks,
            question="What is machine learning?",
            review_fn=lambda prompt: self.review_json(
                verdict="supported", claims=["An unsupported extra claim"]
            ),
        )
        self.assertEqual(result, {"answer": REFUSAL, "sources": []})

    def test_verifier_receives_only_cited_chunks(self):
        captured = {}

        def review(prompt):
            captured["prompt"] = prompt
            return self.review_json()

        validate_reply(
            self.answer_json(source_ids=["chunk-1"]),
            self.chunks,
            question="What is machine learning?",
            review_fn=review,
        )
        self.assertIn('"id": "chunk-1"', captured["prompt"])
        self.assertNotIn('"id": "chunk-2"', captured["prompt"])

    def test_insufficient_answer_skips_verifier(self):
        def should_not_run(prompt):
            raise AssertionError("Verifier should not run for an insufficient answer")

        result = validate_reply(
            self.answer_json(source_ids=[], status="insufficient", answer=""),
            self.chunks,
            question="What is the capital of Japan?",
            review_fn=should_not_run,
        )
        self.assertEqual(result, {"answer": REFUSAL, "sources": []})

    def test_invalid_review_fails_closed(self):
        with self.assertRaises(LLMError):
            validate_reply(
                self.answer_json(),
                self.chunks,
                question="What is machine learning?",
                review_fn=lambda prompt: "not-json",
            )

    def test_unknown_source_id_is_rejected_before_verification(self):
        def should_not_run(prompt):
            raise AssertionError("Verifier should not run for an unknown source")

        with self.assertRaises(LLMError):
            validate_reply(
                self.answer_json(source_ids=["not-a-real-chunk"]),
                self.chunks,
                question="What is machine learning?",
                review_fn=should_not_run,
            )

    def test_verification_prompt_contains_question_answer_and_cited_evidence(self):
        prompt = make_verification_prompt(
            "What is machine learning?",
            "Machine learning learns from data.",
            [self.chunks[0]],
        )
        self.assertIn("What is machine learning?", prompt)
        self.assertIn("Machine learning learns from data.", prompt)
        self.assertIn("Machine learning algorithms improve performance", prompt)
        self.assertNotIn("K-nearest neighbours", prompt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
