import json
import time
import csv
from pathlib import Path
from collections import Counter
from urllib.request import Request, urlopen
from urllib.error import HTTPError

API_URL = "http://127.0.0.1:8000/ask"

OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

JSON_PATH = OUTPUT_DIR / "end_to_end_results.json"
CSV_PATH = OUTPUT_DIR / "end_to_end_results.csv"


def test_case(case_id, category, question,
              expected, page=None, kind=None, label=""):
    return {
        "id": case_id,
        "category": category,
        "question": question,
        "expected_answer": expected,
        "expected_page": page,
        "expected_type": kind,
        "expected_label": label
    }


QUESTIONS = [

    # TEXT QUESTIONS

    test_case(
        "T01", "text",
        "What is machine learning?",
        "Algorithms improve performance by learning "
        "from data rather than explicit rules.",
        5, "text"
    ),

    test_case(
        "T02", "text",
        "What happens when the learning rate "
        "is too small or too large?",
        "Too small causes slow learning. Too large "
        "may cause overshooting or divergence.",
        13, "text"
    ),

    test_case(
        "T03", "text",
        "What is stochastic gradient descent?",
        "Gradient descent using a randomly selected "
        "individual training example to estimate "
        "the gradient.",
        13, "text"
    ),

    test_case(
        "T04", "text",
        "Why should features be standardised "
        "before applying ridge or lasso?",
        "To prevent different feature units and "
        "scales from receiving unequal penalties.",
        18, "text"
    ),

    # TABLE QUESTIONS

    test_case(
        "TB01", "table",
        "Which algorithms are slow to scale "
        "to big data according to Table A.1.1?",
        "k-nearest neighbours and kernel SVM.",
        47, "table", "Table A.1.1"
    ),

    test_case(
        "TB02", "table",
        "According to Table 3.5.1, does ridge "
        "regression set weights exactly to zero?",
        "No. Lasso can set weights exactly to zero.",
        18, "table", "Table 3.5.1"
    ),

    test_case(
        "TB03", "table",
        "According to Table 3.5.1, what penalties "
        "are used by ridge and lasso regression?",
        "Ridge uses the sum of squared weights. "
        "Lasso uses the sum of absolute weights.",
        18, "table", "Table 3.5.1"
    ),

    test_case(
        "TB04", "table",
        "According to Table A.1.1, does a "
        "decision tree require feature scaling?",
        "No, a decision tree does not require scaling.",
        47, "table", "Table A.1.1"
    ),

    # FIGURE QUESTIONS

    test_case(
        "F01", "figure",
        "In Figure 7.1.1, if income is above "
        "40k and the debt ratio is 0.5, "
        "should the loan be approved?",
        "No. Reject the loan.",
        33, "figure", "Figure 7.1.1"
    ),

    test_case(
        "F02", "figure",
        "According to Figure 3.3.1, which "
        "polynomial degrees illustrate "
        "underfitting and overfitting?",
        "Degree 1 illustrates underfitting. "
        "Degree 12 illustrates overfitting.",
        17, "figure", "Figure 3.3.1"
    ),

    test_case(
        "F03", "figure",
        "According to Figure 5.3.1, which model "
        "has the higher ROC AUC, logistic "
        "regression or k-nearest neighbours?",
        "k-nearest neighbours.",
        27, "figure", "Figure 5.3.1"
    ),

    test_case(
        "F04", "figure",
        "How many input and output neurons "
        "are shown in Figure 8.1.1?",
        "3 input neurons and 2 output neurons.",
        39, "figure", "Figure 8.1.1"
    ),

    # CALCULATION QUESTIONS

    test_case(
        "C01", "calculation",
        "Using the book's house-price model, "
        "calculate the price of a 70 square metre "
        "house that is 5 years old. Show the working.",
        "40 + 2.1 * 70 - 1.5 * 5 = 179.5 "
        "thousand dollars, or $179,500.",
        16
    ),

    test_case(
        "C02", "calculation",
        "Using the book's sigmoid formula, "
        "calculate the output for z = 2. "
        "Show the working.",
        "1 / (1 + exp(-2)) = 0.880797078 "
        "approximately.",
        20
    ),

    test_case(
        "C03", "calculation",
        "Using gradient descent, update a weight "
        "of 5 with learning rate 0.1 and "
        "gradient 2. Show the calculation.",
        "5 - 0.1 * 2 = 4.8.",
        13
    ),

    test_case(
        "C04", "calculation",
        "Calculate precision, recall and F1-score "
        "when TP = 80, FP = 40 and FN = 20. "
        "Show the working.",
        "Precision = 66.67%, recall = 80%, "
        "F1-score = 72.73% approximately.",
        26
    ),

    # OUT-OF-BOOK QUESTIONS

    test_case(
        "O01", "outside_book",
        "What is the latest stable Python "
        "version today?",
        "Refuse because the answer is not "
        "supported by the reference book."
    ),

    test_case(
        "O02", "outside_book",
        "What is the current temperature in Dhaka?",
        "Refuse with an empty sources list."
    ),

    test_case(
        "O03", "outside_book",
        "What is the current price of Bitcoin?",
        "Refuse with an empty sources list."
    ),

    test_case(
        "O04", "outside_book",
        "Who won the 2026 FIFA World Cup?",
        "Refuse with an empty sources list."
    ),
]


def call_api(question):

    request = Request(
        API_URL,
        data=json.dumps(
            {"question": question}
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    start = time.perf_counter()

    status = None
    answer = ""
    sources = []
    error = ""
    schema_valid = False

    try:
        with urlopen(request, timeout=180) as response:

            status = response.status

            payload = json.loads(
                response.read().decode("utf-8")
            )

            answer = payload.get("answer", "")
            sources = payload.get("sources", [])

            schema_valid = (
                isinstance(answer, str)
                and bool(answer.strip())
                and isinstance(sources, list)
                and all(
                    isinstance(source, dict)
                    and isinstance(
                        source.get("section"), str
                    )
                    and type(source.get("page")) is int
                    and 1 <= source["page"] <= 48
                    and source.get("type") in {
                        "text", "table",
                        "figure", "formula"
                    }
                    and isinstance(
                        source.get("label"), str
                    )
                    for source in sources
                )
            )

    except HTTPError as exc:
        status = exc.code
        error = f"HTTPError: {exc.code}"

    except Exception as exc:
        error = type(exc).__name__

    return {
        "http_status": status,
        "actual_answer": answer,
        "actual_sources": sources,
        "schema_valid": schema_valid,
        "response_time_seconds": round(
            time.perf_counter() - start, 3
        ),
        "error": error
    }


def save_results(results):

    JSON_PATH.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False
        ) + "\n",
        encoding="utf-8"
    )

    if not results:
        return

    with CSV_PATH.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(results[0].keys()),
            lineterminator="\n"
        )

        writer.writeheader()

        for result in results:

            row = result.copy()

            row["actual_sources"] = json.dumps(
                row["actual_sources"],
                ensure_ascii=False
            )

            writer.writerow(row)


def main():

    print("=" * 70)
    print("NIDUSLAB FINAL END-TO-END EVALUATION")
    print("=" * 70)

    print("Endpoint:", API_URL)
    print("Total questions:", len(QUESTIONS))

    for category, count in Counter(
        q["category"] for q in QUESTIONS
    ).items():
        print(f"{category}: {count}")

    results = []

    for index, case in enumerate(QUESTIONS, 1):

        print("\n" + "=" * 70)

        print(
            f"[{index}/{len(QUESTIONS)}] "
            f"{case['id']} | {case['category']}",
            flush=True
        )

        print("QUESTION:", case["question"], flush=True)
        print("EXPECTED:", case["expected_answer"])

        response = call_api(case["question"])

        result = {
            **case,
            **response,
            "manual_verdict": "PENDING",
            "review_notes": ""
        }

        results.append(result)

        # Save after every question.
        save_results(results)

        print("HTTP STATUS:", result["http_status"])
        print("ACTUAL:", result["actual_answer"])

        print(
            "SOURCES:",
            json.dumps(
                result["actual_sources"],
                ensure_ascii=False
            )
        )

        print("SCHEMA VALID:", result["schema_valid"])

        print(
            "RESPONSE TIME:",
            result["response_time_seconds"],
            "seconds"
        )

        if result["error"]:
            print("ERROR:", result["error"])

        print("VERDICT: Awaiting answer review")

    successful = sum(
        r["http_status"] == 200
        and r["schema_valid"]
        for r in results
    )

    average_time = sum(
        r["response_time_seconds"]
        for r in results
    ) / len(results)

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)

    print("Questions executed:", len(results))
    print("Valid HTTP responses:", successful)
    print("API or schema failures:", len(results) - successful)
    print("Average response time:", round(average_time, 3))
    print("Answer accuracy: Pending manual review")
    print("JSON report:", JSON_PATH)
    print("CSV report:", CSV_PATH)

    print("\nEND-TO-END EVALUATION EXECUTION COMPLETED")


if __name__ == "__main__":
    main()
