"""Step 18.2: Independent retrieval benchmark evaluation."""

import csv
import json
import math
from pathlib import Path

from app.retriever import retrieve
from app.retrieval_gate import (
    evaluate_retrieval_gate,
    DENSE_THRESHOLD,
)

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "data/processed/retrieval_evaluation_queries.json"
REPORT_PATH = ROOT / "data/processed/retrieval_evaluation_report.json"
CSV_PATH = ROOT / "data/processed/retrieval_evaluation_results.csv"

TOP_K = 6
K_VALUES = (1, 3, 6)


def matches_expected_source(hit, expected):
    if not isinstance(hit, dict):
        return False

    if hit.get("page") != expected.get("page"):
        return False

    if hit.get("kind") != expected.get("kind"):
        return False

    prefix = expected.get("section_prefix")

    if prefix:
        section = str(hit.get("section", ""))

        if not (
            section == prefix
            or section.startswith(prefix + " ")
        ):
            return False

    label = expected.get("label")

    if label is not None and hit.get("label") != label:
        return False

    parent_id = expected.get("parent_id")

    if parent_id is not None and hit.get("parent_id") != parent_id:
        return False

    return True


def calculate_retrieval_metrics(ranks, k_values=K_VALUES):
    if not ranks:
        raise ValueError("At least one rank is required.")

    results = {}
    total = len(ranks)

    for k in k_values:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("K must be a positive integer.")

        hits = [
            rank is not None and 1 <= rank <= k
            for rank in ranks
        ]

        precision = sum(
            (1 / k) if hit else 0
            for hit in hits
        ) / total

        recall = sum(hits) / total

        mrr = sum(
            (1 / rank) if hit else 0
            for rank, hit in zip(ranks, hits)
        ) / total

        ndcg = sum(
            (1 / math.log2(rank + 1)) if hit else 0
            for rank, hit in zip(ranks, hits)
        ) / total

        results[f"precision@{k}"] = round(precision, 6)
        results[f"recall@{k}"] = round(recall, 6)
        results[f"hit_rate@{k}"] = round(recall, 6)
        results[f"mrr@{k}"] = round(mrr, 6)
        results[f"ndcg@{k}"] = round(ndcg, 6)

    return results


def calculate_classification_metrics(actual, predicted):
    if not actual or len(actual) != len(predicted):
        raise ValueError(
            "Actual and predicted labels must have equal nonzero length."
        )

    tp = sum(a and p for a, p in zip(actual, predicted))
    tn = sum(not a and not p for a, p in zip(actual, predicted))
    fp = sum(not a and p for a, p in zip(actual, predicted))
    fn = sum(a and not p for a, p in zip(actual, predicted))

    accuracy = (tp + tn) / len(actual)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    specificity = tn / (tn + fp) if tn + fp else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    fpr = fp / (fp + tn) if fp + tn else 0

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "specificity": round(specificity, 6),
        "f1": round(f1, 6),
        "false_positive_rate": round(fpr, 6),
    }


def safe_float(value):
    if value is None:
        return None

    try:
        result = float(value)

        return (
            round(result, 6)
            if math.isfinite(result)
            else None
        )

    except (TypeError, ValueError):
        return None


def main():
    with open(DATASET_PATH, encoding="utf-8") as f:
        dataset = json.load(f)

    queries = dataset["queries"]

    if not queries:
        raise ValueError("Evaluation dataset is empty.")

    positive_ranks = []
    actual_labels = []
    predicted_labels = []
    query_results = []

    for query in queries:
        question = query["question"]
        answerable = query["answerable"]
        expected = query.get("expected_source")

        if not isinstance(answerable, bool):
            raise ValueError(
                f"Invalid answerable label: {query['id']}"
            )

        hits = retrieve(question, top_k=TOP_K)

        if answerable:
            if not isinstance(expected, dict):
                raise ValueError(
                    f"Missing expected source: {query['id']}"
                )

            rank = next(
                (
                    i
                    for i, hit in enumerate(hits, start=1)
                    if matches_expected_source(hit, expected)
                ),
                None,
            )

            positive_ranks.append(rank)

        else:
            if expected is not None:
                raise ValueError(
                    f"Negative query has expected source: {query['id']}"
                )

            rank = None

        gate = evaluate_retrieval_gate(hits)

        actual_labels.append(answerable)
        predicted_labels.append(bool(gate["passed"]))

        top = hits[0] if hits else {}

        row = {
            "id": query["id"],
            "answerable": answerable,
            "relevant_rank": rank,
            "gate_passed": gate["passed"],
            "gate_reason": gate["reason"],
            "dense_score": safe_float(gate["dense_score"]),
            "lexical_score": safe_float(gate["lexical_score"]),
            "top1_page": top.get("page"),
            "top1_kind": top.get("kind"),
            "top1_section": top.get("section"),
        }

        query_results.append(row)

        print(
            f"{query['id']:12} "
            f"Answerable={str(answerable):5} "
            f"Rank={str(rank):4} "
            f"Gate={gate['reason']}"
        )

    positive_queries = sum(actual_labels)
    negative_queries = len(actual_labels) - positive_queries

    if positive_queries == 0 or negative_queries == 0:
        raise ValueError(
            "Benchmark requires both answerable and unanswerable queries."
        )

    retrieval_metrics = calculate_retrieval_metrics(
        positive_ranks
    )

    gate_metrics = calculate_classification_metrics(
        actual_labels,
        predicted_labels,
    )

    report = {
        "dataset_name": dataset["dataset_name"],
        "total_queries": len(queries),
        "answerable_queries": positive_queries,
        "unanswerable_queries": negative_queries,
        "top_k": TOP_K,

        "retrieval_metrics_answerable_only": retrieval_metrics,

        "answerability_gate_metrics": gate_metrics,

        "gate_thresholds": {
            "method": "dense_only",
            "dense": DENSE_THRESHOLD,
            "decision_rule": (
                "Accept when top hybrid-ranked dense_score "
                "is greater than or equal to the dense threshold."
            ),
            "lexical_score_role": "diagnostic_only",
        },

        "notes": [
            "Retrieval metrics use answerable queries only.",
            "Answerability metrics use all benchmark queries.",
            "The benchmark was not used to calibrate thresholds.",
            "The dense threshold was selected using calibration data.",
            "Lexical scores are recorded but do not control acceptance.",
        ],

        "query_results": query_results,
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
        )

    csv_fields = [
        "id",
        "answerable",
        "relevant_rank",
        "gate_passed",
        "gate_reason",
        "dense_score",
        "lexical_score",
        "top1_page",
        "top1_kind",
        "top1_section",
    ]

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=csv_fields,
        )

        writer.writeheader()
        writer.writerows(query_results)

    print("\n========== RETRIEVAL METRICS ==========")

    for name, value in retrieval_metrics.items():
        print(f"{name:15}: {value:.2%}")

    print("\n========== ANSWERABILITY GATE ==========")

    for name, value in gate_metrics.items():
        print(f"{name:25}: {value}")

    print("\n========== GATE CONFIGURATION ==========")
    print("Method:", "Dense-only")
    print("Dense threshold:", DENSE_THRESHOLD)
    print("Lexical threshold:", "Not used")

    print("\n========== REPORT FILES ==========")
    print("JSON:", REPORT_PATH)
    print("CSV :", CSV_PATH)

    print("\nSTEP 18.2 COMPLETED")


if __name__ == "__main__":
    main()
