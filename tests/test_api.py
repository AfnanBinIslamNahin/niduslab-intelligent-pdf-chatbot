"""Step 18: FastAPI error handling tests."""

import unittest

from unittest.mock import patch

from fastapi import HTTPException
from pydantic import ValidationError

from app.main import (
    AskRequest,
    ask_endpoint,
)

from app.answer_generator import LLMError


VALID_RESPONSE = {
    "answer": "K-nearest neighbours and kernel SVM.",
    "sources": [
        {
            "section": "A.1 Algorithm Selection Guide",
            "page": 47,
            "type": "table",
            "label": "Table A.1.1"
        }
    ]
}


class APIValidationTests(unittest.TestCase):

    def test_valid_question(self):

        request = AskRequest(
            question="  What is machine learning?  "
        )

        self.assertEqual(
            request.question,
            "What is machine learning?"
        )

    def test_empty_question_rejected(self):

        with self.assertRaises(ValidationError):

            AskRequest(
                question="   "
            )

    def test_question_too_long_rejected(self):

        with self.assertRaises(ValidationError):

            AskRequest(
                question="A" * 2001
            )

    def test_extra_fields_rejected(self):

        with self.assertRaises(ValidationError):

            AskRequest(
                question="What is ML?",
                extra_field="invalid"
            )


class APIEndpointTests(unittest.TestCase):

    def setUp(self):

        self.request = AskRequest(
            question="Which algorithms are slow to scale?"
        )

    @patch(
        "app.main.generate_answer",
        return_value=VALID_RESPONSE
    )
    def test_successful_question(self, mock_answer):

        result = ask_endpoint(self.request)

        self.assertEqual(
            result.answer,
            "K-nearest neighbours and kernel SVM."
        )

        self.assertEqual(
            result.sources[0].page,
            47
        )

        mock_answer.assert_called_once()

    @patch(
        "app.main.generate_answer",
        side_effect=LLMError("API failure")
    )
    def test_llm_failure(self, mock_answer):

        with self.assertRaises(HTTPException) as context:

            ask_endpoint(self.request)

        self.assertEqual(
            context.exception.status_code,
            502
        )

    @patch(
        "app.main.generate_answer",
        side_effect=FileNotFoundError()
    )
    def test_missing_resource(self, mock_answer):

        with self.assertRaises(HTTPException) as context:

            ask_endpoint(self.request)

        self.assertEqual(
            context.exception.status_code,
            503
        )

    @patch(
        "app.main.generate_answer",
        side_effect=TimeoutError()
    )
    def test_timeout(self, mock_answer):

        with self.assertRaises(HTTPException) as context:

            ask_endpoint(self.request)

        self.assertEqual(
            context.exception.status_code,
            504
        )

    @patch(
        "app.main.generate_answer",
        side_effect=ConnectionError()
    )
    def test_connection_failure(self, mock_answer):

        with self.assertRaises(HTTPException) as context:

            ask_endpoint(self.request)

        self.assertEqual(
            context.exception.status_code,
            503
        )

    @patch(
        "app.main.generate_answer",
        side_effect=RuntimeError()
    )
    def test_unexpected_error(self, mock_answer):

        with self.assertRaises(HTTPException) as context:

            ask_endpoint(self.request)

        self.assertEqual(
            context.exception.status_code,
            500
        )

    @patch(
        "app.main.generate_answer",
        return_value={
            "answer": 123,
            "sources": []
        }
    )
    def test_invalid_generated_response(self, mock_answer):

        with self.assertRaises(HTTPException) as context:

            ask_endpoint(self.request)

        self.assertEqual(
            context.exception.status_code,
            500
        )


if __name__ == "__main__":

    unittest.main()
