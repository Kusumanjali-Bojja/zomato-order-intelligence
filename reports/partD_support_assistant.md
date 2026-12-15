# Part D — Support Assistant

## Task 1 — Prompt-engineered Ticket Triage

### Objective

Classify customer support tickets into six predefined categories
using a local instruction-following language model.
Compare zero-shot and few-shot prompting without additional model training.

### Dataset and Experimental Setup

- Dataset: `data/tickets.csv`
- Total tickets: 600
- Evaluation sample: 100
- Sampling seed: 42
- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- Device: cpu
- Decoding: deterministic greedy decoding (`do_sample=False`)
- Output format: JSON containing exactly one `category` key
- Categories: account, delivery_delay, food_quality, payment_failure, refund, wrong_item
- Few-shot examples checked for exact text overlap with evaluation tickets.
- Both prompt strategies use the same evaluation sample.

### Overall Results

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Valid-output accuracy | 48.00% | 95.00% |
| Overall accuracy (invalid counted incorrect) | 48.00% | 95.00% |
| Invalid outputs | 0 | 0 |
| Invalid output rate | 0.00% | 0.00% |

Few-shot accuracy improvement: 47.00 percentage points.

### Per-class Metrics

#### Zero Shot

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| account | 1.00 | 0.38 | 0.56 | 13 |
| delivery_delay | 1.00 | 0.28 | 0.43 | 18 |
| food_quality | 0.00 | 0.00 | 0.00 | 15 |
| payment_failure | 1.00 | 0.35 | 0.52 | 23 |
| refund | 1.00 | 0.92 | 0.96 | 13 |
| wrong_item | 0.26 | 1.00 | 0.41 | 18 |
| macro avg | 0.71 | 0.49 | 0.48 | 100 |
| weighted avg | 0.72 | 0.48 | 0.47 | 100 |

#### Few Shot

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| account | 0.80 | 0.92 | 0.86 | 13 |
| delivery_delay | 1.00 | 0.78 | 0.88 | 18 |
| food_quality | 1.00 | 1.00 | 1.00 | 15 |
| payment_failure | 0.92 | 1.00 | 0.96 | 23 |
| refund | 1.00 | 1.00 | 1.00 | 13 |
| wrong_item | 1.00 | 1.00 | 1.00 | 18 |
| macro avg | 0.95 | 0.95 | 0.95 | 100 |
| weighted avg | 0.96 | 0.95 | 0.95 | 100 |

### Confusion Matrices

Rows represent actual categories; columns represent predicted categories.

#### Zero Shot

| Actual / Predicted | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
|---|---:|---:|---:|---:|---:|---:|
| account | 5 | 0 | 0 | 0 | 0 | 8 |
| delivery_delay | 0 | 5 | 0 | 0 | 0 | 13 |
| food_quality | 0 | 0 | 0 | 0 | 0 | 15 |
| payment_failure | 0 | 0 | 0 | 8 | 0 | 15 |
| refund | 0 | 0 | 0 | 0 | 12 | 1 |
| wrong_item | 0 | 0 | 0 | 0 | 0 | 18 |

#### Few Shot

| Actual / Predicted | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
|---|---:|---:|---:|---:|---:|---:|
| account | 12 | 0 | 0 | 1 | 0 | 0 |
| delivery_delay | 3 | 14 | 0 | 1 | 0 | 0 |
| food_quality | 0 | 0 | 15 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| refund | 0 | 0 | 0 | 0 | 13 | 0 |
| wrong_item | 0 | 0 | 0 | 0 | 0 | 18 |

### Error Analysis

#### Zero Shot

Most frequent category confusions:

- 15 `payment_failure` tickets predicted as `wrong_item`.
- 15 `food_quality` tickets predicted as `wrong_item`.
- 13 `delivery_delay` tickets predicted as `wrong_item`.
- 8 `account` tickets predicted as `wrong_item`.
- 1 `refund` tickets predicted as `wrong_item`.

#### Few Shot

Most frequent category confusions:

- 3 `delivery_delay` tickets predicted as `account`.
- 1 `delivery_delay` tickets predicted as `payment_failure`.
- 1 `account` tickets predicted as `payment_failure`.

### Comparison and Conclusion

Zero-shot accuracy was 48.00%, while few-shot accuracy was 95.00%.
Few-shot prompting improved accuracy by 47.00 percentage points.

Zero-shot produced 0 invalid outputs, compared with 0 for few-shot.

Few-shot prompting supplies representative examples to guide the model
in distinguishing the six support-ticket categories.
The preferred prompt strategy is selected based on evaluation accuracy
and output validity.

This evaluation uses a 100-ticket sample from a synthetic dataset.
Performance should be validated on additional unseen and real-world
support tickets before deployment.

### Artifacts

- `prompts/triage_zero_shot.txt`
- `prompts/triage_few_shot.txt`
- `scripts/partD_ticket_triage.py`
- `reports\partD_triage_results.csv`
- `reports\partD_support_assistant.md`

### Status

Task 1 — Prompt-engineered Ticket Triage: Completed.


## Task D2 — Help Center Retrieval Index

### Dataset

- Source file: `data/help_center.json`
- Total policy documents: 18
- Unique policy IDs: 18
- Maximum original policy text length: 130
- Maximum indexed text length: 142

### Chunking

- Splitter: RecursiveCharacterTextSplitter
- Chunk size: 300
- Chunk overlap: 0
- Total indexed chunks: 18

All 18 policy documents fit into a single chunk each because their indexed text is shorter than the configured chunk size.

### Embedding Model

- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Embedding dimension: 384
- Normalization: L2 unit normalization
- Maximum deviation from unit norm: 0.0000001192

### Vector Database

- Database: ChromaDB
- Version: 1.5.9
- Collection: `zomato_help_center`
- Similarity metric: Cosine distance
- Persistent location: `models/support_chroma/`
- Stored chunks: 18

### Validation Results

| Validation | Result | Status |
|---|---|---|
| Source document count | 18 | PASS |
| Unique policy IDs | 18 | PASS |
| Indexed chunk count | 18 | PASS |
| Embedding dimension | 384 | PASS |
| Unit normalization | 1.19e-07 max deviation | PASS |
| Chroma stored count | 18 | PASS |
| Persistent database | Configured | PASS |

### Semantic Retrieval Smoke Test

- Query: `How long does a refund take if an order is cancelled before acceptance?`
- Expected policy: `ZPOL-RF-02`
- Retrieved Rank 1: `ZPOL-RF-02`
- Rank 1 cosine distance: 0.3396
- Correct policy retrieved at Rank 1: YES

### Conclusion

The Help Center retrieval index was successfully constructed and persisted.
All core document, embedding, normalization, and storage validations passed.
The initial semantic retrieval test successfully returned the expected refund policy
at Rank 1. The index is ready for comparative retrieval evaluation in Task D3.

### Task D2 Artifacts

- `scripts/partD_build_index.py`
- `models/support_chroma/`
- `reports/partD_index_validation.json`
- `reports/partD_support_assistant.md`

## Task D3 — Retrieval Comparison

### Evaluation Setup

- Golden questions: 16
- Indexed policies: 18
- Dense embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- BM25 tokenizer: lowercase alphanumeric regex tokens
- Hybrid method: Reciprocal Rank Fusion
- RRF constant k: 60
- RRF candidate depth: top 10 per retriever
- Cross-encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Cross-encoder candidates: Hybrid RRF top 10
- Metrics: Hit@3 and Mean Reciprocal Rank (MRR)

### Aggregate Retrieval Metrics

| Method | Hit@3 | MRR |
|---|---:|---:|
| Dense | 0.812 | 0.810 |
| BM25 | 0.750 | 0.638 |
| Hybrid_RRF | 0.812 | 0.726 |
| Hybrid_CrossEncoder | 0.875 | 0.863 |

### Per-Question Ranking Results

| Method | Expected Policy | Ranked Policy IDs | Correct Rank | Hit@3 |
|---|---|---|---|---:|
| Dense | ZPOL-RF-01 | ZPOL-RP-09 > ZPOL-RF-01 > ZPOL-PR-02 > ZPOL-RF-03 > ZPOL-PY-02 > ZPOL-RF-02 > ZPOL-QL-02 > ZPOL-DL-02 > ZPOL-RP-07 > ZPOL-SF-01 > ZPOL-QL-01 > ZPOL-PR-01 > ZPOL-AC-01 > ZPOL-SF-02 > ZPOL-DL-01 > ZPOL-PY-01 > ZPOL-GC-04 > ZPOL-AC-02 | 2 | 1 |
| Dense | ZPOL-RF-02 | ZPOL-RF-02 > ZPOL-RF-03 > ZPOL-PY-01 > ZPOL-RF-01 > ZPOL-RP-07 > ZPOL-RP-09 > ZPOL-AC-01 > ZPOL-PY-02 > ZPOL-DL-01 > ZPOL-DL-02 > ZPOL-GC-04 > ZPOL-SF-02 > ZPOL-QL-01 > ZPOL-PR-02 > ZPOL-PR-01 > ZPOL-QL-02 > ZPOL-SF-01 > ZPOL-AC-02 | 1 | 1 |
| Dense | ZPOL-RF-03 | ZPOL-RF-03 > ZPOL-RP-07 > ZPOL-RF-02 > ZPOL-RP-09 > ZPOL-QL-01 > ZPOL-QL-02 > ZPOL-RF-01 > ZPOL-PR-02 > ZPOL-SF-02 > ZPOL-DL-02 > ZPOL-PY-01 > ZPOL-PY-02 > ZPOL-PR-01 > ZPOL-DL-01 > ZPOL-AC-01 > ZPOL-SF-01 > ZPOL-AC-02 > ZPOL-GC-04 | 1 | 1 |
| Dense | ZPOL-DL-01 | ZPOL-QL-01 > ZPOL-RF-03 > ZPOL-RF-01 > ZPOL-RF-02 > ZPOL-RP-09 > ZPOL-DL-01 > ZPOL-PR-02 > ZPOL-RP-07 > ZPOL-PY-02 > ZPOL-QL-02 > ZPOL-SF-02 > ZPOL-DL-02 > ZPOL-PY-01 > ZPOL-GC-04 > ZPOL-PR-01 > ZPOL-SF-01 > ZPOL-AC-01 > ZPOL-AC-02 | 6 | 0 |
| Dense | ZPOL-DL-02 | ZPOL-SF-01 > ZPOL-PY-02 > ZPOL-SF-02 > ZPOL-QL-01 > ZPOL-DL-02 > ZPOL-RP-07 > ZPOL-AC-02 > ZPOL-QL-02 > ZPOL-RP-09 > ZPOL-DL-01 > ZPOL-PR-02 > ZPOL-RF-01 > ZPOL-RF-02 > ZPOL-RF-03 > ZPOL-PY-01 > ZPOL-PR-01 > ZPOL-AC-01 > ZPOL-GC-04 | 5 | 0 |
| Dense | ZPOL-PY-01 | ZPOL-PY-01 > ZPOL-PY-02 > ZPOL-RF-02 > ZPOL-RF-01 > ZPOL-DL-01 > ZPOL-RF-03 > ZPOL-AC-01 > ZPOL-PR-01 > ZPOL-DL-02 > ZPOL-SF-02 > ZPOL-RP-09 > ZPOL-RP-07 > ZPOL-SF-01 > ZPOL-PR-02 > ZPOL-GC-04 > ZPOL-AC-02 > ZPOL-QL-02 > ZPOL-QL-01 | 1 | 1 |
| Dense | ZPOL-PY-02 | ZPOL-PY-02 > ZPOL-PY-01 > ZPOL-RP-09 > ZPOL-PR-02 > ZPOL-PR-01 > ZPOL-GC-04 > ZPOL-RF-02 > ZPOL-DL-01 > ZPOL-SF-02 > ZPOL-RF-03 > ZPOL-RF-01 > ZPOL-DL-02 > ZPOL-RP-07 > ZPOL-QL-02 > ZPOL-SF-01 > ZPOL-QL-01 > ZPOL-AC-01 > ZPOL-AC-02 | 1 | 1 |
| Dense | ZPOL-AC-01 | ZPOL-AC-01 > ZPOL-RP-07 > ZPOL-AC-02 > ZPOL-RF-02 > ZPOL-RF-03 > ZPOL-PY-01 > ZPOL-RF-01 > ZPOL-SF-01 > ZPOL-GC-04 > ZPOL-PY-02 > ZPOL-SF-02 > ZPOL-DL-01 > ZPOL-PR-01 > ZPOL-DL-02 > ZPOL-PR-02 > ZPOL-RP-09 > ZPOL-QL-02 > ZPOL-QL-01 | 1 | 1 |
| Dense | ZPOL-AC-02 | ZPOL-AC-02 > ZPOL-SF-02 > ZPOL-DL-02 > ZPOL-PR-01 > ZPOL-SF-01 > ZPOL-PY-01 > ZPOL-RP-07 > ZPOL-AC-01 > ZPOL-RF-02 > ZPOL-DL-01 > ZPOL-RF-01 > ZPOL-QL-02 > ZPOL-PY-02 > ZPOL-RF-03 > ZPOL-PR-02 > ZPOL-GC-04 > ZPOL-RP-09 > ZPOL-QL-01 | 1 | 1 |
| Dense | ZPOL-QL-01 | ZPOL-QL-01 > ZPOL-RF-03 > ZPOL-RF-01 > ZPOL-RP-07 > ZPOL-RF-02 > ZPOL-QL-02 > ZPOL-DL-02 > ZPOL-PR-01 > ZPOL-RP-09 > ZPOL-GC-04 > ZPOL-DL-01 > ZPOL-PY-02 > ZPOL-PY-01 > ZPOL-SF-01 > ZPOL-SF-02 > ZPOL-AC-01 > ZPOL-PR-02 > ZPOL-AC-02 | 1 | 1 |
| Dense | ZPOL-QL-02 | ZPOL-QL-02 > ZPOL-QL-01 > ZPOL-RF-03 > ZPOL-RF-01 > ZPOL-PR-02 > ZPOL-RP-07 > ZPOL-SF-02 > ZPOL-PY-02 > ZPOL-RP-09 > ZPOL-RF-02 > ZPOL-GC-04 > ZPOL-PR-01 > ZPOL-DL-02 > ZPOL-AC-02 > ZPOL-SF-01 > ZPOL-PY-01 > ZPOL-AC-01 > ZPOL-DL-01 | 1 | 1 |
| Dense | ZPOL-PR-01 | ZPOL-PR-01 > ZPOL-GC-04 > ZPOL-RF-02 > ZPOL-PY-02 > ZPOL-DL-01 > ZPOL-RF-03 > ZPOL-QL-02 > ZPOL-DL-02 > ZPOL-RP-09 > ZPOL-RF-01 > ZPOL-AC-02 > ZPOL-SF-02 > ZPOL-PY-01 > ZPOL-RP-07 > ZPOL-QL-01 > ZPOL-PR-02 > ZPOL-AC-01 > ZPOL-SF-01 | 1 | 1 |
| Dense | ZPOL-GC-04 | ZPOL-DL-01 > ZPOL-SF-02 > ZPOL-PR-01 > ZPOL-RF-03 > ZPOL-AC-02 > ZPOL-RF-01 > ZPOL-DL-02 > ZPOL-RF-02 > ZPOL-AC-01 > ZPOL-GC-04 > ZPOL-PY-01 > ZPOL-RP-07 > ZPOL-PY-02 > ZPOL-SF-01 > ZPOL-QL-01 > ZPOL-PR-02 > ZPOL-RP-09 > ZPOL-QL-02 | 10 | 0 |
| Dense | ZPOL-RP-07 | ZPOL-RP-07 > ZPOL-AC-01 > ZPOL-RF-03 > ZPOL-RF-02 > ZPOL-RF-01 > ZPOL-DL-01 > ZPOL-PY-01 > ZPOL-DL-02 > ZPOL-PR-01 > ZPOL-AC-02 > ZPOL-RP-09 > ZPOL-QL-01 > ZPOL-SF-02 > ZPOL-QL-02 > ZPOL-PY-02 > ZPOL-GC-04 > ZPOL-PR-02 > ZPOL-SF-01 | 1 | 1 |
| Dense | ZPOL-RP-09 | ZPOL-RP-09 > ZPOL-RP-07 > ZPOL-PY-01 > ZPOL-RF-02 > ZPOL-DL-02 > ZPOL-SF-02 > ZPOL-DL-01 > ZPOL-RF-01 > ZPOL-PR-02 > ZPOL-PY-02 > ZPOL-RF-03 > ZPOL-QL-01 > ZPOL-PR-01 > ZPOL-GC-04 > ZPOL-AC-01 > ZPOL-QL-02 > ZPOL-SF-01 > ZPOL-AC-02 | 1 | 1 |
| Dense | ZPOL-PR-02 | ZPOL-PR-02 > ZPOL-PY-02 > ZPOL-RP-09 > ZPOL-QL-01 > ZPOL-DL-01 > ZPOL-SF-02 > ZPOL-SF-01 > ZPOL-RF-02 > ZPOL-QL-02 > ZPOL-DL-02 > ZPOL-RF-01 > ZPOL-RF-03 > ZPOL-PY-01 > ZPOL-PR-01 > ZPOL-GC-04 > ZPOL-RP-07 > ZPOL-AC-01 > ZPOL-AC-02 | 1 | 1 |
| BM25 | ZPOL-RF-01 | ZPOL-RP-09 > ZPOL-PR-02 > ZPOL-QL-02 > ZPOL-PR-01 > ZPOL-SF-02 > ZPOL-GC-04 > ZPOL-DL-02 > ZPOL-RF-01 > ZPOL-SF-01 > ZPOL-AC-02 > ZPOL-PY-02 > ZPOL-PY-01 > ZPOL-DL-01 > ZPOL-RF-02 > ZPOL-RP-07 > ZPOL-QL-01 > ZPOL-RF-03 > ZPOL-AC-01 | 8 | 0 |
| BM25 | ZPOL-RF-02 | ZPOL-PY-01 > ZPOL-RF-03 > ZPOL-RF-02 > ZPOL-PR-01 > ZPOL-DL-02 > ZPOL-RP-09 > ZPOL-RP-07 > ZPOL-GC-04 > ZPOL-SF-01 > ZPOL-SF-02 > ZPOL-AC-02 > ZPOL-QL-01 > ZPOL-QL-02 > ZPOL-PR-02 > ZPOL-AC-01 > ZPOL-PY-02 > ZPOL-DL-01 > ZPOL-RF-01 | 3 | 1 |
| BM25 | ZPOL-RF-03 | ZPOL-RF-03 > ZPOL-PR-02 > ZPOL-RF-02 > ZPOL-SF-01 > ZPOL-AC-02 > ZPOL-DL-02 > ZPOL-GC-04 > ZPOL-RP-09 > ZPOL-RP-07 > ZPOL-QL-02 > ZPOL-PY-01 > ZPOL-RF-01 > ZPOL-DL-01 > ZPOL-SF-02 > ZPOL-QL-01 > ZPOL-PR-01 > ZPOL-AC-01 > ZPOL-PY-02 | 1 | 1 |
| BM25 | ZPOL-DL-01 | ZPOL-DL-01 > ZPOL-PR-02 > ZPOL-QL-01 > ZPOL-RF-03 > ZPOL-DL-02 > ZPOL-RP-09 > ZPOL-RP-07 > ZPOL-SF-01 > ZPOL-SF-02 > ZPOL-GC-04 > ZPOL-AC-02 > ZPOL-QL-02 > ZPOL-PR-01 > ZPOL-AC-01 > ZPOL-PY-01 > ZPOL-PY-02 > ZPOL-RF-02 > ZPOL-RF-01 | 1 | 1 |
| BM25 | ZPOL-DL-02 | ZPOL-PY-02 > ZPOL-PY-01 > ZPOL-PR-01 > ZPOL-SF-01 > ZPOL-RF-01 > ZPOL-DL-01 > ZPOL-PR-02 > ZPOL-QL-01 > ZPOL-RF-02 > ZPOL-AC-02 > ZPOL-DL-02 > ZPOL-QL-02 > ZPOL-RP-09 > ZPOL-RP-07 > ZPOL-SF-02 > ZPOL-GC-04 > ZPOL-RF-03 > ZPOL-AC-01 | 11 | 0 |
| BM25 | ZPOL-PY-01 | ZPOL-PY-01 > ZPOL-RF-01 > ZPOL-RF-02 > ZPOL-SF-01 > ZPOL-QL-02 > ZPOL-RP-09 > ZPOL-DL-02 > ZPOL-RF-03 > ZPOL-PR-01 > ZPOL-DL-01 > ZPOL-AC-02 > ZPOL-RP-07 > ZPOL-PR-02 > ZPOL-SF-02 > ZPOL-QL-01 > ZPOL-GC-04 > ZPOL-PY-02 > ZPOL-AC-01 | 1 | 1 |
| BM25 | ZPOL-PY-02 | ZPOL-PR-01 > ZPOL-PY-02 > ZPOL-GC-04 > ZPOL-QL-02 > ZPOL-DL-02 > ZPOL-RF-03 > ZPOL-SF-02 > ZPOL-PY-01 > ZPOL-RF-02 > ZPOL-RP-09 > ZPOL-RF-01 > ZPOL-RP-07 > ZPOL-QL-01 > ZPOL-SF-01 > ZPOL-DL-01 > ZPOL-PR-02 > ZPOL-AC-02 > ZPOL-AC-01 | 2 | 1 |
| BM25 | ZPOL-AC-01 | ZPOL-RP-09 > ZPOL-RP-07 > ZPOL-GC-04 > ZPOL-SF-02 > ZPOL-SF-01 > ZPOL-PR-02 > ZPOL-PR-01 > ZPOL-QL-02 > ZPOL-QL-01 > ZPOL-AC-02 > ZPOL-AC-01 > ZPOL-PY-02 > ZPOL-PY-01 > ZPOL-DL-02 > ZPOL-DL-01 > ZPOL-RF-03 > ZPOL-RF-02 > ZPOL-RF-01 | 11 | 0 |
| BM25 | ZPOL-AC-02 | ZPOL-AC-02 > ZPOL-PR-01 > ZPOL-QL-02 > ZPOL-RF-02 > ZPOL-DL-02 > ZPOL-DL-01 > ZPOL-SF-02 > ZPOL-SF-01 > ZPOL-PY-01 > ZPOL-RF-01 > ZPOL-RP-09 > ZPOL-RP-07 > ZPOL-PR-02 > ZPOL-GC-04 > ZPOL-QL-01 > ZPOL-RF-03 > ZPOL-AC-01 > ZPOL-PY-02 | 1 | 1 |
| BM25 | ZPOL-QL-01 | ZPOL-PY-01 > ZPOL-RF-01 > ZPOL-QL-02 > ZPOL-PR-01 > ZPOL-SF-01 > ZPOL-AC-02 > ZPOL-DL-02 > ZPOL-DL-01 > ZPOL-RF-02 > ZPOL-RP-09 > ZPOL-RP-07 > ZPOL-PR-02 > ZPOL-SF-02 > ZPOL-GC-04 > ZPOL-QL-01 > ZPOL-RF-03 > ZPOL-AC-01 > ZPOL-PY-02 | 15 | 0 |
| BM25 | ZPOL-QL-02 | ZPOL-PR-01 > ZPOL-QL-02 > ZPOL-DL-02 > ZPOL-RF-02 > ZPOL-AC-02 > ZPOL-GC-04 > ZPOL-QL-01 > ZPOL-DL-01 > ZPOL-SF-02 > ZPOL-SF-01 > ZPOL-PY-01 > ZPOL-RF-01 > ZPOL-RP-09 > ZPOL-RP-07 > ZPOL-PR-02 > ZPOL-RF-03 > ZPOL-AC-01 > ZPOL-PY-02 | 2 | 1 |
| BM25 | ZPOL-PR-01 | ZPOL-PR-01 > ZPOL-AC-02 > ZPOL-QL-02 > ZPOL-DL-02 > ZPOL-RF-02 > ZPOL-GC-04 > ZPOL-QL-01 > ZPOL-RF-03 > ZPOL-PY-01 > ZPOL-SF-02 > ZPOL-DL-01 > ZPOL-RP-09 > ZPOL-RP-07 > ZPOL-PR-02 > ZPOL-SF-01 > ZPOL-PY-02 > ZPOL-AC-01 > ZPOL-RF-01 | 1 | 1 |
| BM25 | ZPOL-GC-04 | ZPOL-GC-04 > ZPOL-PY-02 > ZPOL-RP-09 > ZPOL-PR-01 > ZPOL-RP-07 > ZPOL-PR-02 > ZPOL-AC-01 > ZPOL-AC-02 > ZPOL-QL-01 > ZPOL-SF-02 > ZPOL-PY-01 > ZPOL-RF-03 > ZPOL-QL-02 > ZPOL-SF-01 > ZPOL-RF-01 > ZPOL-DL-02 > ZPOL-DL-01 > ZPOL-RF-02 | 1 | 1 |
| BM25 | ZPOL-RP-07 | ZPOL-RP-07 > ZPOL-PY-02 > ZPOL-SF-02 > ZPOL-GC-04 > ZPOL-RF-01 > ZPOL-RP-09 > ZPOL-DL-02 > ZPOL-PY-01 > ZPOL-PR-01 > ZPOL-AC-01 > ZPOL-QL-02 > ZPOL-DL-01 > ZPOL-RF-02 > ZPOL-PR-02 > ZPOL-AC-02 > ZPOL-QL-01 > ZPOL-SF-01 > ZPOL-RF-03 | 1 | 1 |
| BM25 | ZPOL-RP-09 | ZPOL-PY-02 > ZPOL-RP-09 > ZPOL-RP-07 > ZPOL-PR-02 > ZPOL-SF-02 > ZPOL-GC-04 > ZPOL-PR-01 > ZPOL-QL-02 > ZPOL-QL-01 > ZPOL-SF-01 > ZPOL-AC-02 > ZPOL-AC-01 > ZPOL-PY-01 > ZPOL-DL-02 > ZPOL-DL-01 > ZPOL-RF-03 > ZPOL-RF-02 > ZPOL-RF-01 | 2 | 1 |
| BM25 | ZPOL-PR-02 | ZPOL-PR-02 > ZPOL-PY-02 > ZPOL-PY-01 > ZPOL-GC-04 > ZPOL-RP-07 > ZPOL-RF-03 > ZPOL-QL-02 > ZPOL-RF-02 > ZPOL-DL-02 > ZPOL-QL-01 > ZPOL-SF-01 > ZPOL-DL-01 > ZPOL-RP-09 > ZPOL-PR-01 > ZPOL-RF-01 > ZPOL-SF-02 > ZPOL-AC-02 > ZPOL-AC-01 | 1 | 1 |
| Hybrid_RRF | ZPOL-RF-01 | ZPOL-RP-09 > ZPOL-PR-02 > ZPOL-RF-01 > ZPOL-QL-02 > ZPOL-DL-02 > ZPOL-SF-01 > ZPOL-RF-03 > ZPOL-PR-01 > ZPOL-PY-02 > ZPOL-SF-02 | 3 | 1 |
| Hybrid_RRF | ZPOL-RF-02 | ZPOL-RF-02 > ZPOL-PY-01 > ZPOL-RF-03 > ZPOL-RP-07 > ZPOL-RP-09 > ZPOL-DL-02 > ZPOL-RF-01 > ZPOL-PR-01 > ZPOL-AC-01 > ZPOL-PY-02 | 1 | 1 |
| Hybrid_RRF | ZPOL-RF-03 | ZPOL-RF-03 > ZPOL-RF-02 > ZPOL-PR-02 > ZPOL-RP-07 > ZPOL-RP-09 > ZPOL-QL-02 > ZPOL-DL-02 > ZPOL-SF-01 > ZPOL-QL-01 > ZPOL-AC-02 | 1 | 1 |
| Hybrid_RRF | ZPOL-DL-01 | ZPOL-QL-01 > ZPOL-RF-03 > ZPOL-DL-01 > ZPOL-PR-02 > ZPOL-RP-09 > ZPOL-RP-07 > ZPOL-RF-01 > ZPOL-RF-02 > ZPOL-DL-02 > ZPOL-SF-01 | 3 | 1 |
| Hybrid_RRF | ZPOL-DL-02 | ZPOL-PY-02 > ZPOL-SF-01 > ZPOL-QL-01 > ZPOL-DL-01 > ZPOL-AC-02 > ZPOL-PY-01 > ZPOL-SF-02 > ZPOL-PR-01 > ZPOL-DL-02 > ZPOL-RF-01 | 9 | 0 |
| Hybrid_RRF | ZPOL-PY-01 | ZPOL-PY-01 > ZPOL-RF-01 > ZPOL-RF-02 > ZPOL-RF-03 > ZPOL-DL-01 > ZPOL-DL-02 > ZPOL-PR-01 > ZPOL-PY-02 > ZPOL-SF-01 > ZPOL-QL-02 | 1 | 1 |
| Hybrid_RRF | ZPOL-PY-02 | ZPOL-PY-02 > ZPOL-PR-01 > ZPOL-GC-04 > ZPOL-PY-01 > ZPOL-RP-09 > ZPOL-RF-03 > ZPOL-RF-02 > ZPOL-SF-02 > ZPOL-PR-02 > ZPOL-QL-02 | 1 | 1 |
| Hybrid_RRF | ZPOL-AC-01 | ZPOL-RP-07 > ZPOL-GC-04 > ZPOL-AC-02 > ZPOL-SF-01 > ZPOL-AC-01 > ZPOL-RP-09 > ZPOL-RF-02 > ZPOL-SF-02 > ZPOL-RF-03 > ZPOL-PY-01 | 5 | 0 |
| Hybrid_RRF | ZPOL-AC-02 | ZPOL-AC-02 > ZPOL-PR-01 > ZPOL-DL-02 > ZPOL-SF-02 > ZPOL-RF-02 > ZPOL-SF-01 > ZPOL-PY-01 > ZPOL-DL-01 > ZPOL-QL-02 > ZPOL-RP-07 | 1 | 1 |
| Hybrid_RRF | ZPOL-QL-01 | ZPOL-RF-01 > ZPOL-QL-02 > ZPOL-PR-01 > ZPOL-RF-02 > ZPOL-DL-02 > ZPOL-RP-09 > ZPOL-QL-01 > ZPOL-PY-01 > ZPOL-RF-03 > ZPOL-RP-07 | 7 | 0 |
| Hybrid_RRF | ZPOL-QL-02 | ZPOL-QL-02 > ZPOL-QL-01 > ZPOL-RF-02 > ZPOL-SF-02 > ZPOL-PR-01 > ZPOL-RF-03 > ZPOL-DL-02 > ZPOL-RF-01 > ZPOL-PR-02 > ZPOL-AC-02 | 1 | 1 |
| Hybrid_RRF | ZPOL-PR-01 | ZPOL-PR-01 > ZPOL-GC-04 > ZPOL-RF-02 > ZPOL-QL-02 > ZPOL-DL-02 > ZPOL-RF-03 > ZPOL-AC-02 > ZPOL-PY-02 > ZPOL-DL-01 > ZPOL-QL-01 | 1 | 1 |
| Hybrid_RRF | ZPOL-GC-04 | ZPOL-PR-01 > ZPOL-GC-04 > ZPOL-SF-02 > ZPOL-AC-02 > ZPOL-AC-01 > ZPOL-DL-01 > ZPOL-PY-02 > ZPOL-RP-09 > ZPOL-RF-03 > ZPOL-RP-07 | 2 | 1 |
| Hybrid_RRF | ZPOL-RP-07 | ZPOL-RP-07 > ZPOL-RF-01 > ZPOL-AC-01 > ZPOL-PY-01 > ZPOL-DL-02 > ZPOL-PR-01 > ZPOL-PY-02 > ZPOL-RF-03 > ZPOL-SF-02 > ZPOL-RF-02 | 1 | 1 |
| Hybrid_RRF | ZPOL-RP-09 | ZPOL-RP-09 > ZPOL-RP-07 > ZPOL-PY-02 > ZPOL-SF-02 > ZPOL-PR-02 > ZPOL-PY-01 > ZPOL-RF-02 > ZPOL-DL-02 > ZPOL-GC-04 > ZPOL-DL-01 | 1 | 1 |
| Hybrid_RRF | ZPOL-PR-02 | ZPOL-PR-02 > ZPOL-PY-02 > ZPOL-QL-01 > ZPOL-QL-02 > ZPOL-RF-02 > ZPOL-DL-02 > ZPOL-RP-09 > ZPOL-PY-01 > ZPOL-GC-04 > ZPOL-DL-01 | 1 | 1 |
| Hybrid_CrossEncoder | ZPOL-RF-01 | ZPOL-RP-09 > ZPOL-RF-03 > ZPOL-PY-02 > ZPOL-DL-02 > ZPOL-PR-01 > ZPOL-PR-02 > ZPOL-RF-01 > ZPOL-SF-02 > ZPOL-QL-02 > ZPOL-SF-01 | 7 | 0 |
| Hybrid_CrossEncoder | ZPOL-RF-02 | ZPOL-RF-02 > ZPOL-PY-01 > ZPOL-RF-03 > ZPOL-RP-07 > ZPOL-AC-01 > ZPOL-RF-01 > ZPOL-DL-02 > ZPOL-PY-02 > ZPOL-RP-09 > ZPOL-PR-01 | 1 | 1 |
| Hybrid_CrossEncoder | ZPOL-RF-03 | ZPOL-RF-02 > ZPOL-RF-03 > ZPOL-RP-07 > ZPOL-RP-09 > ZPOL-QL-02 > ZPOL-PR-02 > ZPOL-QL-01 > ZPOL-DL-02 > ZPOL-AC-02 > ZPOL-SF-01 | 2 | 1 |
| Hybrid_CrossEncoder | ZPOL-DL-01 | ZPOL-DL-01 > ZPOL-QL-01 > ZPOL-RF-01 > ZPOL-RP-07 > ZPOL-RF-03 > ZPOL-RF-02 > ZPOL-DL-02 > ZPOL-RP-09 > ZPOL-PR-02 > ZPOL-SF-01 | 1 | 1 |
| Hybrid_CrossEncoder | ZPOL-DL-02 | ZPOL-PY-02 > ZPOL-SF-02 > ZPOL-SF-01 > ZPOL-DL-01 > ZPOL-QL-01 > ZPOL-DL-02 > ZPOL-RF-01 > ZPOL-PR-01 > ZPOL-AC-02 > ZPOL-PY-01 | 6 | 0 |
| Hybrid_CrossEncoder | ZPOL-PY-01 | ZPOL-PY-01 > ZPOL-PY-02 > ZPOL-RF-01 > ZPOL-RF-02 > ZPOL-PR-01 > ZPOL-RF-03 > ZPOL-DL-02 > ZPOL-SF-01 > ZPOL-DL-01 > ZPOL-QL-02 | 1 | 1 |
| Hybrid_CrossEncoder | ZPOL-PY-02 | ZPOL-PY-02 > ZPOL-PY-01 > ZPOL-RF-02 > ZPOL-GC-04 > ZPOL-RF-03 > ZPOL-RP-09 > ZPOL-PR-01 > ZPOL-PR-02 > ZPOL-SF-02 > ZPOL-QL-02 | 1 | 1 |
| Hybrid_CrossEncoder | ZPOL-AC-01 | ZPOL-AC-01 > ZPOL-PY-01 > ZPOL-RP-09 > ZPOL-RF-02 > ZPOL-SF-02 > ZPOL-RF-03 > ZPOL-RP-07 > ZPOL-AC-02 > ZPOL-SF-01 > ZPOL-GC-04 | 1 | 1 |
| Hybrid_CrossEncoder | ZPOL-AC-02 | ZPOL-AC-02 > ZPOL-PR-01 > ZPOL-DL-02 > ZPOL-PY-01 > ZPOL-DL-01 > ZPOL-QL-02 > ZPOL-RP-07 > ZPOL-SF-02 > ZPOL-RF-02 > ZPOL-SF-01 | 1 | 1 |
| Hybrid_CrossEncoder | ZPOL-QL-01 | ZPOL-QL-01 > ZPOL-RF-02 > ZPOL-RP-07 > ZPOL-PY-01 > ZPOL-RF-03 > ZPOL-RF-01 > ZPOL-DL-02 > ZPOL-RP-09 > ZPOL-QL-02 > ZPOL-PR-01 | 1 | 1 |
| Hybrid_CrossEncoder | ZPOL-QL-02 | ZPOL-QL-02 > ZPOL-QL-01 > ZPOL-RF-03 > ZPOL-SF-02 > ZPOL-AC-02 > ZPOL-DL-02 > ZPOL-RF-02 > ZPOL-PR-01 > ZPOL-PR-02 > ZPOL-RF-01 | 1 | 1 |
| Hybrid_CrossEncoder | ZPOL-PR-01 | ZPOL-PR-01 > ZPOL-PY-02 > ZPOL-RF-03 > ZPOL-RF-02 > ZPOL-DL-02 > ZPOL-AC-02 > ZPOL-GC-04 > ZPOL-DL-01 > ZPOL-QL-02 > ZPOL-QL-01 | 1 | 1 |
| Hybrid_CrossEncoder | ZPOL-GC-04 | ZPOL-GC-04 > ZPOL-RF-03 > ZPOL-AC-01 > ZPOL-DL-01 > ZPOL-PR-01 > ZPOL-AC-02 > ZPOL-SF-02 > ZPOL-PY-02 > ZPOL-RP-07 > ZPOL-RP-09 | 1 | 1 |
| Hybrid_CrossEncoder | ZPOL-RP-07 | ZPOL-RP-07 > ZPOL-RF-03 > ZPOL-PR-01 > ZPOL-RF-02 > ZPOL-RF-01 > ZPOL-SF-02 > ZPOL-PY-01 > ZPOL-DL-02 > ZPOL-PY-02 > ZPOL-AC-01 | 1 | 1 |
| Hybrid_CrossEncoder | ZPOL-RP-09 | ZPOL-RP-09 > ZPOL-RP-07 > ZPOL-SF-02 > ZPOL-RF-02 > ZPOL-DL-01 > ZPOL-PY-01 > ZPOL-DL-02 > ZPOL-PR-02 > ZPOL-GC-04 > ZPOL-PY-02 | 1 | 1 |
| Hybrid_CrossEncoder | ZPOL-PR-02 | ZPOL-PR-02 > ZPOL-PY-02 > ZPOL-RP-09 > ZPOL-RF-02 > ZPOL-DL-01 > ZPOL-PY-01 > ZPOL-QL-01 > ZPOL-QL-02 > ZPOL-DL-02 > ZPOL-GC-04 | 1 | 1 |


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
