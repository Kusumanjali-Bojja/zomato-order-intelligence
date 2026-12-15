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
