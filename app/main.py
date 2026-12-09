"""
NidusLab Intelligent PDF Chatbot
FastAPI application with error handling.
"""

import logging
from pathlib import Path

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.answer_generator import (
    answer_question as generate_answer,
    LLMError,
)


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# REQUEST MODEL
# --------------------------------------------------

class AskRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):

        value = value.strip()

        if not value:
            raise ValueError(
                "Question must not be empty."
            )

        return value


# --------------------------------------------------
# RESPONSE MODELS
# --------------------------------------------------

class Source(BaseModel):

    section: str
    page: int

    type: Literal[
        "text",
        "table",
        "figure",
        "formula"
    ]

    label: str


class AskResponse(BaseModel):

    answer: str
    sources: list[Source]


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(

    title="NidusLab Intelligent PDF Chatbot",

    description=(
        "An evidence-grounded chatbot that answers "
        "questions using Machine_Learning_Essentials.pdf."
    ),

    version="1.0.0"
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app.mount(
    "/static",
    StaticFiles(directory=FRONTEND_DIR),
    name="static"
)



# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def root():

    return {
        "project": "NidusLab Intelligent PDF Chatbot",
        "status": "running",
        "documentation": "/docs",
        "main_endpoint": "POST /ask"
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/ui", include_in_schema=False)
def web_interface():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


# --------------------------------------------------
# MAIN QUESTION ANSWERING ENDPOINT
# --------------------------------------------------

@app.post(
    "/ask",
    response_model=AskResponse
)
def ask_endpoint(request: AskRequest):

    logger.info("Received an API question.")

    # Step 1: Execute the existing RAG pipeline.

    try:

        result = generate_answer(
            request.question
        )

    except ValueError:

        logger.warning(
            "Invalid question received by answer pipeline."
        )

        raise HTTPException(
            status_code=422,
            detail="Invalid question."
        )

    except LLMError:

        logger.exception(
            "Language model service failed."
        )

        raise HTTPException(
            status_code=502,
            detail="Language model service is temporarily unavailable."
        )

    except FileNotFoundError:

        logger.exception(
            "Required project resource is missing."
        )

        raise HTTPException(
            status_code=503,
            detail="A required project resource is unavailable."
        )

    except TimeoutError:

        logger.exception(
            "Request processing timed out."
        )

        raise HTTPException(
            status_code=504,
            detail="Request processing timed out."
        )

    except ConnectionError:

        logger.exception(
            "External service connection failed."
        )

        raise HTTPException(
            status_code=503,
            detail="An external service is temporarily unavailable."
        )

    except Exception:

        logger.exception(
            "Unexpected application error."
        )

        raise HTTPException(
            status_code=500,
            detail="Internal server error."
        )

    # Step 2: Validate the generated API response.

    try:

        return AskResponse.model_validate(result)

    except Exception:

        logger.exception(
            "Invalid response returned by answer generator."
        )

        raise HTTPException(
            status_code=500,
            detail="The answer service returned an invalid response."
        )


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    import uvicorn

    from app.config import APP_HOST, APP_PORT

    uvicorn.run(
        "app.main:app",
        host=APP_HOST,
        port=APP_PORT,
        reload=True
    )
