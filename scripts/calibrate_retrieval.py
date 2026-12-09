"""Step 16.2: Pilot calibration of a retrieval rejection threshold.

This script evaluates retrieval scores only. It does not call Gemini and does not
interpret a similarity score as a probability or answer confidence.
"""
import argparse
import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def validate_dataset(data):
    if not isinstance(data, dict) or not isinstance(data.get("queries"), list):
        raise ValueError("Dataset must contain a 'queries' list.")
    seen = set()
    counts = {"calibration": {True: 0, False: 0}, "holdout": {True: 0, False: 0}}
    for item in data["queries"]:
        if not isinstance(item, dict):
            raise ValueError("Each query must be an object.")
        query_id = item.get("id")
        split = item.get("split")
        answerable = item.get("answerable")
        question = item.get("question")
        if not isinstance(query_id, str) or not query_id or query_id in seen:
            raise ValueError(f"Invalid or duplicate query id: {query_id!r}")
        seen.add(query_id)
        if split not in counts or type(answerable) is not bool:
            raise ValueError(f"Invalid split/answerable label for {query_id}.")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Empty question for {query_id}.")
        expected = item.get("expected_source")
        if answerable and not isinstance(expected, dict):
            raise ValueError(f"Answerable query {query_id} needs expected_source metadata.")
        if not answerable and expected is not None:
            raise ValueError(f"Unanswerable query {query_id} must have expected_source=null.")
        counts[split][answerable] += 1

    for split, labels in counts.items():
        if not labels[True] or not labels[False]:
            raise ValueError(f"{split} split must include both answerable and unanswerable queries.")
    return counts


def matches_expected(hit, expected):
    if expected is None:
        return False
    for field in ("page", "kind", "label", "parent_id"):
        if field in expected and hit.get(field) != expected[field]:
            return False
    if "section_prefix" in expected:
        if not str(hit.get("section", "")).startswith(expected["section_prefix"]):
            return False
    return True


def classification_metrics(labels, scores, threshold):
    predictions = [score >= threshold for score in scores]
    tp = sum(y and p for y, p in zip(labels, predictions))
    fp = sum((not y) and p for y, p in zip(labels, predictions))
    tn = sum((not y) and (not p) for y, p in zip(labels, predictions))
    fn = sum(y and (not p) for y, p in zip(labels, predictions))
    tpr = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    return {
        "threshold": float(threshold),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "recall": tpr,
        "false_positive_rate": fpr,
        "specificity": specificity,
        "precision": precision,
        "balanced_accuracy": (tpr + specificity) / 2.0,
    }


def candidate_thresholds(scores):
    unique = sorted(set(float(x) for x in scores))
    if not unique:
        return []
    eps = 1e-9
    candidates = [unique[0] - eps]
    candidates.extend((a + b) / 2.0 for a, b in zip(unique, unique[1:]))
    candidates.append(unique[-1] + eps)
    return candidates


def select_threshold(labels, scores, max_fpr=0.10):
    """Choose a dense-score cutoff using calibration split only.

    The selection prioritizes recall subject to the configured false-positive
    rate constraint. If no non-trivial cutoff satisfies the constraint, return
    None rather than pretending a reliable gate was found.
    """
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels and scores must be non-empty and have equal length.")
    if not any(labels) or all(labels):
        raise ValueError("Threshold calibration requires both classes.")
    if not 0.0 <= max_fpr < 1.0:
        raise ValueError("max_fpr must be in [0, 1).")

    viable = []
    for threshold in candidate_thresholds(scores):
        metrics = classification_metrics(labels, scores, threshold)
        if metrics["false_positive_rate"] <= max_fpr and metrics["recall"] > 0:
            viable.append(metrics)
    if not viable:
        return None
    # Maximise recall first, then specificity and precision. Prefer the higher
    # cutoff if all observed predictions are otherwise identical.
    return max(
        viable,
        key=lambda m: (
            m["recall"], m["specificity"], m["precision"], m["threshold"]
        ),
    )


def evaluate_queries(data, retrieve_fn, top_k):
    rows = []
    for item in data["queries"]:
        hits = retrieve_fn(item["question"], top_k=top_k)
        if not isinstance(hits, list):
            raise ValueError(f"Retriever returned a non-list for {item['id']}.")
        top = hits[0] if hits else {}
        expected = item["expected_source"]
        expected_rank = next(
            (int(hit.get("rank", index + 1))
             for index, hit in enumerate(hits)
             if matches_expected(hit, expected)),
            None,
        ) if expected is not None else None

        rows.append({
            "id": item["id"],
            "split": item["split"],
            "answerable": item["answerable"],
            "question": item["question"],
            "top1_page": top.get("page"),
            "top1_kind": top.get("kind"),
            "top1_section": top.get("section"),
            "top1_dense_score": float(top.get("dense_score", 0.0)),
            "top1_lexical_score": float(top.get("lexical_score", 0.0)),
            "top1_hybrid_score": float(top.get("hybrid_score", 0.0)),
            "expected_source_rank": expected_rank,
            "expected_source_found_at_k": expected_rank is not None,
        })
        print(
            f"[{item['split']:<11}] {item['id']:<13} "
            f"answerable={str(item['answerable']):<5} "
            f"dense={rows[-1]['top1_dense_score']:.4f} "
            f"lexical={rows[-1]['top1_lexical_score']:.4f} "
            f"expected_rank={expected_rank}"
        )
    return rows


def split_metrics(rows, split, threshold):
    selected = [r for r in rows if r["split"] == split]
    labels = [r["answerable"] for r in selected]
    scores = [r["top1_dense_score"] for r in selected]
    result = {
        "count": len(selected),
        "answerable_count": sum(labels),
        "unanswerable_count": len(labels) - sum(labels),
        "expected_source_hit_rate_at_k": (
            sum(r["expected_source_found_at_k"] for r in selected if r["answerable"])
            / max(1, sum(labels))
        ),
    }
    if threshold is not None:
        result["gate_metrics"] = classification_metrics(labels, scores, threshold)
    else:
        result["gate_metrics"] = None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROCESSED_DIR / "retrieval_calibration_queries.json",
    )
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-fpr", type=float, default=0.10)
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")
    data = json.loads(args.dataset.read_text(encoding="utf-8"))
    counts = validate_dataset(data)
    print("NIDUSLAB RETRIEVAL CALIBRATION")
    print(f"Dataset: {args.dataset}")
    print(f"Top-k: {args.top_k} | Maximum calibration FPR: {args.max_fpr:.0%}")
    print("Scores are retrieval signals, not probabilities or answer confidence.\n")

    # Import the project retriever only when running the actual calibration.
    # This keeps metric-selection helpers independently unit-testable.
    from app.retriever import retrieve

    rows = evaluate_queries(data, retrieve, args.top_k)
    calibration = [r for r in rows if r["split"] == "calibration"]
    labels = [r["answerable"] for r in calibration]
    scores = [r["top1_dense_score"] for r in calibration]
    chosen = select_threshold(labels, scores, max_fpr=args.max_fpr)
    threshold = chosen["threshold"] if chosen else None

    report = {
        "dataset_name": data.get("dataset_name"),
        "reference": data.get("reference"),
        "top_k": args.top_k,
        "score_used_for_gate": "dense_score of the top hybrid-ranked retrieved chunk",
        "score_interpretation": "cosine similarity retrieval signal; not a probability",
        "threshold_selection": {
            "method": "maximise calibration recall subject to maximum false-positive rate",
            "max_false_positive_rate": args.max_fpr,
            "threshold": threshold,
            "calibration_metrics": chosen,
            "status": "candidate_found" if chosen else "no_reliable_threshold_found",
        },
        "splits": {
            "calibration": split_metrics(rows, "calibration", threshold),
            "holdout": split_metrics(rows, "holdout", threshold),
        },
        "dataset_counts": {
            split: {
                "answerable": labels_count[True],
                "unanswerable": labels_count[False],
            }
            for split, labels_count in counts.items()
        },
        "limitations": [
            "This is a small, manually labelled pilot dataset.",
            "A retrieval similarity threshold is not a calibrated probability.",
            "The holdout split must not be used to tune the threshold.",
            "Expand and independently review the query set before production use.",
            "The gate should not be integrated into answer generation unless holdout results are acceptable.",
        ],
        "rows": rows,
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = PROCESSED_DIR / "retrieval_calibration_results.csv"
    json_path = PROCESSED_DIR / "retrieval_calibration_report.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nCALIBRATION SUMMARY")
    print("Calibration:", report["splits"]["calibration"])
    print("Holdout:", report["splits"]["holdout"])
    if threshold is None:
        print("No safe non-trivial threshold met the configured FPR constraint.")
        print("Do not add an automatic dense-score rejection gate yet.")
    else:
        print(f"Candidate dense-score threshold: {threshold:.6f}")
        print("This is a pilot cutoff, not a confidence percentage.")
    print("CSV:", csv_path)
    print("JSON:", json_path)


if __name__ == "__main__":
    main()
