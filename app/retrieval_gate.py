"""Step 17: Calibrated dense-only retrieval rejection gate."""

from math import isfinite
from numbers import Real


# Selected from the expanded calibration dataset.
DENSE_THRESHOLD = 0.6825714111328125


def _validate_threshold(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError("Invalid dense threshold.")

    return float(value)


def _read_score(chunk, key, minimum, maximum):
    """Read a finite score within its valid range."""

    if not isinstance(chunk, dict):
        return None

    value = chunk.get(key)

    if isinstance(value, bool) or not isinstance(value, Real):
        return None

    value = float(value)

    if not isfinite(value):
        return None

    tolerance = 1e-6

    if value < minimum - tolerance or value > maximum + tolerance:
        return None

    return min(max(value, minimum), maximum)


def evaluate_retrieval_gate(
    chunks,
    *,
    dense_threshold=DENSE_THRESHOLD,
):
    """
    Evaluate the top hybrid-ranked chunk.

    Dense score determines whether retrieval is accepted.
    Lexical score is retained for diagnostics only.
    """

    dense_threshold = _validate_threshold(dense_threshold)

    result = {
        "passed": False,
        "reason": "",
        "dense_score": None,
        "lexical_score": None,
        "dense_threshold": dense_threshold,
        "decision_method": "dense_only",
    }

    if not isinstance(chunks, (list, tuple)) or not chunks:
        result["reason"] = "no_retrieved_chunks"
        return result

    top_chunk = chunks[0]

    # Dense cosine similarity: -1 to 1.
    dense = _read_score(
        top_chunk,
        "dense_score",
        -1.0,
        1.0,
    )

    # Lexical cosine similarity: 0 to 1.
    lexical = _read_score(
        top_chunk,
        "lexical_score",
        0.0,
        1.0,
    )

    result["dense_score"] = dense
    result["lexical_score"] = lexical

    # Dense score is mandatory.
    if dense is None:
        result["reason"] = "missing_or_invalid_dense_score"
        return result

    # Lexical score does not control the decision.
    result["passed"] = dense >= dense_threshold

    result["reason"] = (
        "accepted"
        if result["passed"]
        else "below_dense_threshold"
    )

    return result
