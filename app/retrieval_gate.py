
"""Step 17: Calibrated hybrid retrieval rejection gate."""

from math import isfinite
from numbers import Real


DENSE_THRESHOLD = 0.6218225359916687
LEXICAL_THRESHOLD = 0.09738069783293771


def _validate_threshold(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"Invalid {name} threshold.")

    return float(value)


def _read_score(chunk, key, minimum, maximum):
    """Read and validate a retrieval score within its valid range."""

    if not isinstance(chunk, dict):
        return None

    value = chunk.get(key)

    if isinstance(value, bool) or not isinstance(value, Real):
        return None

    value = float(value)

    if not isfinite(value):
        return None

    # Allow tiny floating-point rounding errors.
    tolerance = 1e-6

    if value < minimum - tolerance or value > maximum + tolerance:
        return None

    # Clamp tiny floating-point overflow to the valid boundary.
    return min(max(value, minimum), maximum)


def evaluate_retrieval_gate(
    chunks,
    *,
    dense_threshold=DENSE_THRESHOLD,
    lexical_threshold=LEXICAL_THRESHOLD,
):
    """Evaluate the top hybrid-ranked chunk using calibrated score cutoffs."""

    dense_threshold = _validate_threshold(
        dense_threshold, "dense"
    )

    lexical_threshold = _validate_threshold(
        lexical_threshold, "lexical"
    )

    result = {
        "passed": False,
        "reason": "",
        "dense_score": None,
        "lexical_score": None,
        "dense_threshold": dense_threshold,
        "lexical_threshold": lexical_threshold,
    }

    if not isinstance(chunks, (list, tuple)) or not chunks:
        result["reason"] = "no_retrieved_chunks"
        return result

    # Calibration evaluates the top hybrid-ranked chunk.
    top_chunk = chunks[0]

    # Dense cosine similarity range: -1 to 1.
    dense = _read_score(
        top_chunk,
        "dense_score",
        minimum=-1.0,
        maximum=1.0
    )

    # TF-IDF cosine similarity range: 0 to 1.
    lexical = _read_score(
        top_chunk,
        "lexical_score",
        minimum=0.0,
        maximum=1.0
    )

    result["dense_score"] = dense
    result["lexical_score"] = lexical

    # Fail closed if either score is missing or invalid.
    if dense is None or lexical is None:
        result["reason"] = "missing_or_invalid_scores"
        return result

    dense_pass = dense >= dense_threshold
    lexical_pass = lexical >= lexical_threshold

    # Both conditions must pass.
    result["passed"] = dense_pass and lexical_pass

    result["reason"] = (
        "accepted"
        if result["passed"]
        else "below_threshold"
    )

    return result
