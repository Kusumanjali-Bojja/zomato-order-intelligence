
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

GOLDEN_PATH = PROJECT_ROOT / "data" / "golden_set.json"
CHROMA_PATH = PROJECT_ROOT / "models" / "support_chroma"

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
# 3. LOAD EXISTING CHROMA INDEX
# --------------------------------------------------

print("\nLOADING CHROMA INDEX")

client = chromadb.PersistentClient(path=str(CHROMA_PATH))

collection = client.get_collection(name=COLLECTION_NAME)


stored = collection.get(
    include=["documents", "embeddings", "metadatas"]
)

# Chroma IDs are chunk IDs, e.g. ZPOL-RF-02_chunk_0.
# Golden-set expected IDs are policy IDs, e.g. ZPOL-RF-02.
# Map retrieval results back to the original policy IDs.
doc_ids = [metadata["doc_id"] for metadata in stored["metadatas"]]

documents = stored["documents"]
metadatas = stored["metadatas"]
embeddings = np.array(stored["embeddings"])

assert len(doc_ids) == 18
assert len(set(doc_ids)) == 18

print("Mapped policy IDs:", doc_ids)


# --------------------------------------------------
# 4. DENSE RETRIEVER
# --------------------------------------------------

print("\nLOADING EMBEDDING MODEL")

embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)


def dense_retrieve(question):

    query_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    scores = embeddings @ query_embedding

    ranked_indices = np.argsort(scores)[::-1]

    return [
        doc_ids[index]
        for index in ranked_indices
    ]


# --------------------------------------------------
# 5. BM25 RETRIEVER
# --------------------------------------------------

print("\nBUILDING BM25 INDEX")


def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


tokenized_docs = [tokenize(doc) for doc in documents]

bm25 = BM25Okapi(tokenized_docs)


def bm25_retrieve(question):

    tokens = tokenize(question)

    scores = bm25.get_scores(tokens)

    ranked_indices = np.argsort(scores)[::-1]

    return [
        doc_ids[index]
        for index in ranked_indices
    ]


# --------------------------------------------------
# 6. HYBRID RECIPROCAL RANK FUSION
# --------------------------------------------------

def rrf_retrieve(question):

    dense_ranking = dense_retrieve(question)
    bm25_ranking = bm25_retrieve(question)

    rrf_scores = {}

    for ranking in [dense_ranking[:10], bm25_ranking[:10]]:

        for rank, doc_id in enumerate(ranking, start=1):

            rrf_scores[doc_id] = (
                rrf_scores.get(doc_id, 0)
                + 1 / (RRF_K + rank)
            )

    ranked_ids = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    return ranked_ids[:RRF_TOP_N]


# --------------------------------------------------
# 7. CROSS-ENCODER RERANKING
# --------------------------------------------------

print("\nLOADING CROSS-ENCODER")

cross_encoder = CrossEncoder(
    CROSS_ENCODER_NAME,
    max_length=512
)


def cross_encoder_retrieve(question):

    candidates = rrf_retrieve(question)

    candidate_docs = {
        doc_id: documents[doc_ids.index(doc_id)]
        for doc_id in candidates
    }

    pairs = [
        (question, candidate_docs[doc_id])
        for doc_id in candidates
    ]

    scores = cross_encoder.predict(pairs)

    ranked_candidates = sorted(
        zip(candidates, scores),
        key=lambda item: item[1],
        reverse=True
    )

    return [
        doc_id
        for doc_id, score in ranked_candidates
    ]


# --------------------------------------------------
# 8. EVALUATE RANKINGS
# --------------------------------------------------

METHODS = {
    "Dense": dense_retrieve,
    "BM25": bm25_retrieve,
    "Hybrid_RRF": rrf_retrieve,
    "Hybrid_CrossEncoder": cross_encoder_retrieve
}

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

        rankings.append(ranking)

    metrics[method_name] = evaluate_rankings(
        method_name,
        rankings
    )

    print("Hit@3:", metrics[method_name]["Hit@3"])
    print("MRR:", metrics[method_name]["MRR"])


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

table_rows = []

for row in results:

    table_rows.append(
        f"| {row['method']} | "
        f"{row['expected_doc_id']} | "
        f"{row['ranked_doc_ids']} | "
        f"{row['correct_rank']} | "
        f"{row['hit_at_3']} |"
    )

metric_rows = []

for method_name, score in metrics.items():

    metric_rows.append(
        f"| {method_name} | "
        f"{score['Hit@3']:.3f} | "
        f"{score['MRR']:.3f} |"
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

| Method | Expected Policy | Ranked Policy IDs | Correct Rank | Hit@3 |
|---|---|---|---|---:|
{chr(10).join(table_rows)}


### Failure Analysis 1 — Customer Language and Vocabulary Mismatch

The query "The delivery partner is not picking up calls" expects policy
`ZPOL-DL-02`. However, Dense retrieval ranked it 5th, BM25 ranked it
11th, Hybrid RRF ranked it 9th, and Hybrid CrossEncoder ranked it 6th.

This demonstrates that a customer may describe a delivery-support issue
using everyday language that differs from the wording used in the policy.
Combining semantic and lexical retrieval did not fully resolve this
mismatch in this example.

**Proposed improvement:** Add representative customer paraphrases to
retrieval evaluation and use policy-category metadata or targeted query
expansion to improve delivery-support matching.

**Remaining limitation:** Unseen paraphrases and ambiguous customer
descriptions may still rank the correct policy below the top results.

### Failure Analysis 2 — Exact Policy-ID Lookup

The query "What does ZPOL-GC-04 say?" expects policy `ZPOL-GC-04`,
but Dense retrieval ranked the correct policy 10th. This is an exact
identifier lookup rather than a natural-language semantic question.

The result shows that embedding similarity alone may not prioritize
an exact policy code, because the code carries little natural-language
meaning.

**Proposed improvement:** Add an exact policy-ID detection and lookup
step before semantic retrieval. If a valid ID is present, retrieve the
matching policy directly; otherwise use the normal retrieval pipeline.

**Remaining limitation:** Typographical errors, incomplete IDs, and
identifiers absent from the policy index still require fallback retrieval
or clarification.

### Conclusion

Four retrieval strategies were evaluated using the same 16 golden questions and 18 indexed policies. Hit@3 and MRR measure top-three relevance and ranking quality.

The aggregate results show the relative performance of dense semantic search, BM25, Hybrid RRF, and cross-encoder reranking. The per-question table supports inspection of individual retrieval successes and failures.

### Task D3 Artifacts

- `scripts/partD_retrieval_comparison.py`
- `reports/partD_retrieval_comparison.csv`
- `reports/partD_retrieval_metrics.json`
- `reports/partD_support_assistant.md`
"""


# Preserve Tasks D1 and D2
if REPORT_PATH.exists():

    existing_report = REPORT_PATH.read_text(encoding="utf-8")

else:

    existing_report = "# Part D — Support Assistant\n"


task_marker = "## Task D3 — Retrieval Comparison"

if task_marker in existing_report:

    existing_report = existing_report.split(task_marker)[0].rstrip()


existing_report += "\n\n" + task_d3_report.strip() + "\n"

REPORT_PATH.write_text(
    existing_report,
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
