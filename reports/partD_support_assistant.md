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
