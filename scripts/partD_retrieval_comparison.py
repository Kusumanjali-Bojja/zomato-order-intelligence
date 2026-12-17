import sys
from pathlib import Path
import json
import re
import csv
import numpy as np

from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
import chromadb


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import retrieval as R

GOLDEN_PATH = PROJECT_ROOT / "data" / "golden_set.json"
CHROMA_PATH = PROJECT_ROOT / "chroma_store"

REPORT_PATH = PROJECT_ROOT / "reports" / "partD_support_assistant.md"
CSV_PATH = PROJECT_ROOT / "reports" / "partD_retrieval_comparison.csv"
JSON_PATH = PROJECT_ROOT / "reports" / "partD_retrieval_metrics.json"

COLLECTION_NAME = "zomato_help_center"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RRF_K = 60
RRF_TOP_N = 10


# --------------------------------------------------
# 2. LOAD GOLDEN SET
# --------------------------------------------------

print("\nLOADING GOLDEN SET")

with open(GOLDEN_PATH, "r", encoding="utf-8") as file:
    golden_set = json.load(file)

assert len(golden_set) == 16

questions = [item["question"] for item in golden_set]
expected_ids = [item["expected_doc_id"] for item in golden_set]

print("Golden questions:", len(golden_set))


# --------------------------------------------------
# 3-7. REUSE SHARED RETRIEVAL IMPLEMENTATION
# --------------------------------------------------

print("\nLOADING EXISTING CHROMA INDEX")

collection, doc_ids, documents, embeddings = R.load_index()

print("Indexed policies:", len(doc_ids))

EMBEDDING_MODEL_NAME = R.EMBEDDING_MODEL_NAME
CROSS_ENCODER_NAME = R.CROSS_ENCODER_NAME
RRF_K = R.RRF_K
RRF_TOP_N = R.RRF_TOP_N

# --------------------------------------------------
# 8. EVALUATE RANKINGS
# --------------------------------------------------

METHODS = R.METHODS

results = []
metrics = {}


def evaluate_rankings(method_name, rankings):

    hits_at_3 = []
    reciprocal_ranks = []

    for index, ranking in enumerate(rankings):

        expected = expected_ids[index]

        if expected in ranking[:3]:
            hits_at_3.append(1)
        else:
            hits_at_3.append(0)

        if expected in ranking:
            rank = ranking.index(expected) + 1
            reciprocal_ranks.append(1 / rank)
        else:
            rank = None
            reciprocal_ranks.append(0)

        results.append({
            "question": questions[index],
            "expected_doc_id": expected,
            "method": method_name,
            "ranked_doc_ids": " > ".join(ranking),
            "correct_rank": rank if rank is not None else "MISS",
            "hit_at_3": int(expected in ranking[:3])
        })

    return {
        "Hit@3": float(np.mean(hits_at_3)),
        "MRR": float(np.mean(reciprocal_ranks))
    }



print("\nRUNNING RETRIEVAL COMPARISON")

for method_name, retriever in METHODS.items():

    print("\nEvaluating:", method_name)

    rankings = []

    for question in questions:

        ranking = retriever(question)

        assert len(ranking) <= RRF_TOP_N
        assert len(ranking) == len(set(ranking))
        assert all(doc_id in doc_ids for doc_id in ranking)

        rankings.append(ranking)

    assert len(rankings) == len(questions)

    metrics[method_name] = evaluate_rankings(
        method_name,
        rankings
    )

    print("Questions evaluated:", len(rankings))
    print("Hit@3:", metrics[method_name]["Hit@3"])
    print("MRR:", metrics[method_name]["MRR"])

assert len(metrics) == 4
assert len(results) == 64

print("\nTotal methods evaluated:", len(metrics))
print("Total result records:", len(results))
print("EVALUATION VALIDATION: PASSED")


# --------------------------------------------------
# 9. SAVE PER-QUESTION RESULTS
# --------------------------------------------------

CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "question",
            "expected_doc_id",
            "method",
            "ranked_doc_ids",
            "correct_rank",
            "hit_at_3"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


# --------------------------------------------------
# 10. SAVE METRICS JSON
# --------------------------------------------------

with open(JSON_PATH, "w", encoding="utf-8") as file:

    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# 11. GENERATE MARKDOWN REPORT
# --------------------------------------------------

rank_lookup = {
    (row["question"], row["method"]): row["correct_rank"]
    for row in results
}

assert len(results) == 64
assert len(rank_lookup) == 64

table_rows = []

for question, expected in zip(questions, expected_ids):

    safe_question = question.replace("|", "\\|")

    table_rows.append(
        f"| {safe_question} | "
        f"{expected} | "
        f"{rank_lookup[(question, 'Dense')]} | "
        f"{rank_lookup[(question, 'BM25')]} | "
        f"{rank_lookup[(question, 'Hybrid_RRF')]} | "
        f"{rank_lookup[(question, 'Hybrid_CrossEncoder')]} |"
    )

assert len(table_rows) == 16

metric_rows = []

for method_name, score in metrics.items():

    metric_rows.append(
        f"| {method_name} | "
        f"{score['Hit@3']:.3f} | "
        f"{score['MRR']:.3f} |"
    )

# Extract actual ranks for failure analysis

delivery_question = next(
    question
    for question, expected in zip(questions, expected_ids)
    if expected == "ZPOL-DL-02"
)

policy_id_question = next(
    question
    for question, expected in zip(questions, expected_ids)
    if expected == "ZPOL-GC-04"
)

delivery_ranks = {
    method: rank_lookup[(delivery_question, method)]
    for method in METHODS
}

policy_id_ranks = {
    method: rank_lookup[(policy_id_question, method)]
    for method in METHODS
}

best_method = max(
    metrics,
    key=lambda method: (
        metrics[method]["Hit@3"],
        metrics[method]["MRR"]
    )
)
task_d3_report = f"""

## Task D3 — Retrieval Comparison

### Evaluation Setup

- Golden questions: {len(golden_set)}
- Indexed policies: {len(documents)}
- Dense embedding model: `{EMBEDDING_MODEL_NAME}`
- BM25 tokenizer: lowercase alphanumeric regex tokens
- Hybrid method: Reciprocal Rank Fusion
- RRF constant k: {RRF_K}
- RRF candidate depth: top 10 per retriever
- Cross-encoder: `{CROSS_ENCODER_NAME}`
- Cross-encoder candidates: Hybrid RRF top 10
- Metrics: Hit@3 and Mean Reciprocal Rank (MRR)

### Aggregate Retrieval Metrics

| Method | Hit@3 | MRR |
|---|---:|---:|
{chr(10).join(metric_rows)}

### Per-Question Ranking Results

All methods are evaluated at a maximum retrieval depth of 10.
MISS indicates that the expected policy was not retrieved
within the top 10 and contributes zero to MRR.

| Question | Expected Policy | Dense | BM25 | Hybrid RRF | Hybrid CrossEncoder |
|---|---|---:|---:|---:|---:|
{chr(10).join(table_rows)}


### Failure Analysis 1 — Customer Language and Vocabulary Mismatch

Question: "{delivery_question}"

Expected policy: `ZPOL-DL-02`

- Dense rank: {delivery_ranks["Dense"]}
- BM25 rank: {delivery_ranks["BM25"]}
- Hybrid RRF rank: {delivery_ranks["Hybrid_RRF"]}
- Hybrid CrossEncoder rank: {delivery_ranks["Hybrid_CrossEncoder"]}

Customer descriptions may differ from the vocabulary
used in policy documents. This can reduce retrieval
effectiveness.

**Proposed improvement:** Evaluate representative
customer paraphrases and targeted query expansion.

**Remaining limitation:** Unseen or ambiguous customer
descriptions may still produce incorrect rankings.

### Failure Analysis 2 — Exact Policy-ID Lookup

Question: "{policy_id_question}"

Expected policy: `ZPOL-GC-04`

- Dense rank: {policy_id_ranks["Dense"]}
- BM25 rank: {policy_id_ranks["BM25"]}
- Hybrid RRF rank: {policy_id_ranks["Hybrid_RRF"]}
- Hybrid CrossEncoder rank: {policy_id_ranks["Hybrid_CrossEncoder"]}

Exact policy identifiers may be difficult for semantic
embeddings to prioritize. Lexical retrieval can help
when the question contains the exact identifier.

**Proposed improvement:** Detect valid policy identifiers
and perform an exact lookup before semantic retrieval.

**Remaining limitation:** Incorrect or incomplete policy
identifiers may still require clarification.

### Conclusion

Four retrieval strategies were evaluated on the same
16 golden questions using a consistent top-10 cutoff.

The best-performing retriever is **{best_method}**,
with Hit@3 of {metrics[best_method]["Hit@3"]:.4f}
and MRR of {metrics[best_method]["MRR"]:.4f}.

This retriever will be used for grounded answer
generation in Task D4.

The evaluation is limited to 16 golden questions and
does not establish performance on unseen customer queries.

### Task D3 Artifacts

- `scripts/partD_retrieval_comparison.py`
- `reports/partD_retrieval_comparison.csv`
- `reports/partD_retrieval_metrics.json`
- `reports/partD_support_assistant.md`
"""


# Preserve all other Part D report sections

if REPORT_PATH.exists():
    existing_report = REPORT_PATH.read_text(
        encoding="utf-8"
    )
else:
    existing_report = "# Part D — Support Assistant\n"

task_marker = "## Task D3 — Retrieval Comparison"

new_section = task_d3_report.strip()

if task_marker in existing_report:

    start = existing_report.index(task_marker)

    remaining_report = existing_report[
        start + len(task_marker):
    ]

    next_section = re.search(
        r"^## ",
        remaining_report,
        flags=re.MULTILINE
    )

    if next_section:
        end = (
            start
            + len(task_marker)
            + next_section.start()
        )
    else:
        end = len(existing_report)

    existing_report = (
        existing_report[:start].rstrip()
        + "\n\n"
        + new_section
        + "\n\n"
        + existing_report[end:].lstrip()
    )

else:

    existing_report = (
        existing_report.rstrip()
        + "\n\n"
        + new_section
        + "\n"
    )

REPORT_PATH.write_text(
    existing_report.rstrip() + "\n",
    encoding="utf-8"
)

# --------------------------------------------------
# 12. FINAL SUMMARY
# --------------------------------------------------

print("\nRETRIEVAL COMPARISON COMPLETE")

print("\nAGGREGATE METRICS")

for method_name, score in metrics.items():

    print(
        f"{method_name:20s} "
        f"Hit@3={score['Hit@3']:.3f} "
        f"MRR={score['MRR']:.3f}"
    )

print("\nCSV SAVED:", CSV_PATH)
print("JSON SAVED:", JSON_PATH)
print("REPORT UPDATED:", REPORT_PATH)
