
"""
Task D4 — Grounded Answers and Similarity-Threshold Guardrail.

Run from repository root:
    python scripts/partD_rag_answer.py
"""

import json
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
from app import rag
import csv
from app import retrieval as R


GOLDEN_PATH = ROOT / "data" / "golden_set.json"
OOS_PATH = ROOT / "data" / "oos_questions.json"

THRESHOLDS = [
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50
]


def load_evaluation_data():

    golden = json.loads(
        GOLDEN_PATH.read_text(encoding="utf-8-sig")
    )

    oos = json.loads(
        OOS_PATH.read_text(encoding="utf-8-sig")
    )

    assert len(golden) == 16
    assert len(oos) == 8

    categories = Counter(
        item["category"] for item in oos
    )

    assert categories["near_domain"] >= 3
    assert categories["far_domain"] >= 3

    return golden, oos


def calculate_similarities(items):

    results = []

    for index, item in enumerate(items, start=1):

        question = item["question"]

        similarity = R.top_dense_similarity(question)

        results.append({
            "question": question,
            "similarity": float(similarity)
        })

        print(
            f"{index:02d}. "
            f"Similarity={similarity:.6f} | "
            f"{question}"
        )

    return results


def sweep_thresholds(golden_scores, oos_scores):

    results = []

    for threshold in THRESHOLDS:

        golden_answered = sum(
            item["similarity"] >= threshold
            for item in golden_scores
        )

        oos_refused = sum(
            item["similarity"] < threshold
            for item in oos_scores
        )

        golden_rate = (
            golden_answered / len(golden_scores)
        )

        oos_rate = (
            oos_refused / len(oos_scores)
        )

        combined_rate = (
            golden_answered + oos_refused
        ) / (
            len(golden_scores) + len(oos_scores)
        )

        results.append({
            "threshold": threshold,
            "golden_answered": golden_answered,
            "golden_answer_rate": golden_rate,
            "oos_refused": oos_refused,
            "oos_refusal_rate": oos_rate,
            "combined_rate": combined_rate
        })

    return results


def evaluate_answers(golden, oos, threshold):

    assert threshold == rag.SIMILARITY_THRESHOLD

    results = []

    groups = [
        ("golden", golden),
        ("oos", oos)
    ]

    for group, items in groups:

        for index, item in enumerate(items, start=1):

            question = item["question"]

            result = rag.answer_with_details(
                question,
                threshold=threshold
            )

            expected_id = item.get("expected_doc_id", "")

            retrieved_ids = result["retrieved_doc_ids"]

            hit_at_3 = (
                int(expected_id in retrieved_ids)
                if group == "golden"
                else None
            )

            row = {
                "group": group,
                "category": item.get("category", ""),
                "question": question,
                "expected_doc_id": expected_id,
                "similarity": result["similarity"],
                "threshold": threshold,
                "threshold_refused": result["threshold_refused"],
                "generation_called": result["generation_called"],
                "retrieved_doc_ids": " > ".join(retrieved_ids),
                "hit_at_3": hit_at_3,
                "context": result["context"],
                "answer": result["answer"]
            }

            results.append(row)

            print("\n" + "-" * 65)
            print(f"{group.upper()} {index}/{len(items)}")
            print("Question:", question)
            print("Expected policy:", expected_id)
            print("Retrieved policies:", retrieved_ids)
            print("Similarity:", round(result["similarity"], 6))
            print("Threshold refused:", result["threshold_refused"])
            print("Generation called:", result["generation_called"])
            print("Hit@3:", hit_at_3)
            print("Answer:", result["answer"])

            if result["threshold_refused"]:

                assert result["generation_called"] is False
                assert result["answer"] == rag.REFUSAL_TEXT

    assert len(results) == 24

    output_path = (
        ROOT / "reports" / "partD_generated_answers.csv"
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    golden_rows = [
        row for row in results
        if row["group"] == "golden"
    ]

    oos_rows = [
        row for row in results
        if row["group"] == "oos"
    ]

    print("\n" + "=" * 65)
    print("FINAL RAG EVALUATION SUMMARY")
    print("=" * 65)

    print("Golden questions:", len(golden_rows))
    print("OOS questions:", len(oos_rows))

    print(
        "Golden retrieval hits:",
        sum(row["hit_at_3"] for row in golden_rows),
        "/ 16"
    )

    print(
        "Golden threshold refusals:",
        sum(row["threshold_refused"] for row in golden_rows)
    )

    print(
        "OOS threshold refusals:",
        sum(row["threshold_refused"] for row in oos_rows),
        "/ 8"
    )

    print(
        "Total generation calls:",
        sum(row["generation_called"] for row in results)
    )

    print("Results saved:", output_path)
    print("FULL RAG EVALUATION COMPLETE")

def main():

    print("=" * 65)
    print("TASK D4 — SIMILARITY-THRESHOLD SWEEP")
    print("=" * 65)

    golden, oos = load_evaluation_data()

    print("\nGolden questions:", len(golden))
    print("OOS questions:", len(oos))

    print("\nGOLDEN QUESTION SIMILARITIES")

    golden_scores = calculate_similarities(golden)

    print("\nOUT-OF-SCOPE QUESTION SIMILARITIES")

    oos_scores = calculate_similarities(oos)

    results = sweep_thresholds(
        golden_scores,
        oos_scores
    )

    print("\nTHRESHOLD SWEEP RESULTS")

    print(
        f"{'Threshold':>10} "
        f"{'Golden':>10} "
        f"{'OOS':>10} "
        f"{'Golden %':>10} "
        f"{'OOS %':>10} "
        f"{'Combined %':>12}"
    )

    print("-" * 67)

    for row in results:

        print(
            f"{row['threshold']:>10.2f} "
            f'{row["golden_answered"]:>7}/16 '
            f'{row["oos_refused"]:>8}/8 '
            f'{row["golden_answer_rate"]:>10.2%} '
            f'{row["oos_refusal_rate"]:>10.2%} '
            f'{row["combined_rate"]:>12.2%}'
        )

    # Highest combined rate.
    # On ties, select the lower threshold.

    best = max(
        results,
        key=lambda row: (
            row["combined_rate"],
            -row["threshold"]
        )
    )

    print("\nBEST THRESHOLD")

    print("Threshold:", best["threshold"])

    print(
        "Golden accepted:",
        best["golden_answered"],
        "/ 16"
    )

    print(
        "OOS refused:",
        best["oos_refused"],
        "/ 8"
    )

    print(
        "Combined correct-behaviour rate:",
        f'{best["combined_rate"]:.4f}'
    )

    assert len(results) == 6

    print("\nTHRESHOLD SWEEP VALIDATION PASSED")
    evaluate_answers(
        golden,
        oos,
        best["threshold"]
    )

if __name__ == "__main__":
    main()
