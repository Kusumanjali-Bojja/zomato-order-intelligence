# Zomato Order Intelligence Platform

End-to-end machine learning capstone project using
synthetic food-delivery and customer-support data.

## Project Objectives

- Part A: Data Foundation
- Part B: ETA Regression, Cancellation Risk and Neural Network
- Part C: Customer Segmentation, Anomaly Detection and Recommendation
- Part D: Intelligent Customer Support Assistant
- Part E: Deployment and MLOps

## Environment Setup

Current development environment: Python 3.14.2.

Install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

Validate installed dependencies:

```powershell
python -m pip check
```

Expected result: No broken requirements found.

## Dataset Generation

The project uses synthetic data generated using the
supplied deterministic generator with random seed 2026.

Run from the repository root:

```powershell
python data/generate_data.py
```

Expected output:

- Raw orders: 12,400
- Unique order IDs: 12,000
- Duplicate rows: 400
- Restaurants: 240
- Customers: 1,800
- Cancellation rate: approximately 6.53%
- Rating interactions: 19,694
- Support tickets: 600
- Help-center policies: 18
- Golden retrieval questions: 16

The generated datasets are already included in the repository.
Regeneration is not necessary for normal model evaluation.

## Data Dictionary

### orders.csv

Raw order data containing 12,400 rows and 16 columns,
including deliberately introduced data-quality problems.

| Column | Type | Description |
|---|---|---|
| order_id | Integer | Unique order identifier before duplicate injection |
| customer_id | Integer | Customer identifier; joins to customers.csv |
| restaurant_id | Integer | Restaurant identifier; joins to restaurants.csv |
| order_ts | String | Order timestamp in YYYY-MM-DD HH:MM or DD/MM/YYYY HH:MM format |
| city | String | Customer city with inconsistent case, spaces and Bangalore spelling |
| items | Integer | Number of items in the order |
| order_value_inr | Mixed | Basket value in Indian Rupees; some values contain INR prefixes and commas |
| distance_km | Float | Restaurant-to-customer distance in kilometres |
| prep_time_min | Float | Kitchen preparation time in minutes |
| rider_load | Numeric | Number of orders already assigned to the rider |
| weather | String | clear, rain, heavy_rain or NA |
| payment_mode | String | upi, card, cod or wallet |
| promo_used | Binary | Whether a promotion was used: 0 or 1 |
| delivery_time_min | Float | Delivery duration in minutes; ETA regression target |
| cancelled | Binary | Order cancellation indicator; classification target |
| refund_issued | Binary | Refund indicator recorded after the order outcome; leakage feature |

### Supporting Datasets

| File | Records | Columns and meaning |
|---|---:|---|
| restaurants.csv | 240 | restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3) |
| customers.csv | 1800 | customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share; three hidden behavioural segments |
| anomaly_truth.csv | 120 | order_id of injected anomalous orders; used only to evaluate anomaly detectors |
| interactions.csv | 19694 | user_id, restaurant_id, rating (1 to 5); separate collaborative filtering rating panel |
| tickets.csv | 600 | ticket_id, text, category; six customer-support categories |
| help_center.json | 18 | doc_id and text of synthetic help-center policy documents |
| golden_set.json | 16 | question and expected_doc_id for retrieval evaluation |

### Dataset Notes

- The rating panel contains 2,996 observed users and
  80 restaurants, with approximately 91.78% sparsity.
- Rating-panel user_id is not the customer_id in
  customers.csv.
- Injected anomalies contain unusually large baskets
  of 25 to 39 items and values from approximately
  INR 14,000 to INR 40,000.
- Support ticket categories are delivery_delay, refund,
  wrong_item, payment_failure, food_quality and account.
- Help-center policies are synthetic and do not represent
  official Zomato policies.

## Deliberately Introduced Data-Quality Issues

| Issue | Generator configuration |
|---|---|
| Exact duplicate rows | 400 |
| Mixed timestamp formats | 2400 rows |
| City formatting noise | 1800 selected rows |
| Currency text formatting | 1200 rows |
| Missing distance | 4% |
| Missing preparation time | 3% |
| Missing rider load | 3% |
| Missing weather | 240 rows |
| Zero-item orders | 25 |
| Negative-distance orders | 15 |
| Injected anomalies | 120 |

## Data Leakage Prevention

- refund_issued is recorded after the order outcome
  and must not be used as a prediction feature.
- Target variables must not be included in their own
  model feature sets.
- Imputation and preprocessing statistics must be
  learned from training data only.
- Anomaly ground truth is used for evaluation only.
- Golden retrieval questions are evaluation data.

## Reproducibility

- Data generation seed: 2026.
- Required ML experiment seed: 42.
- Dependencies are pinned in requirements.txt.
- Scripts should be executed from the repository root.
- Experiment results are recorded in Markdown reports
  and experiments/experiment_log.csv.
- Generated ChromaDB indexes and Python cache files
  are excluded from Git tracking.

## Repository Structure

| Directory | Purpose |
|---|---|
| data/ | Generator, raw datasets and processed datasets |
| src/ | Data cleaning and feature engineering |
| scripts/ | Model training and evaluation scripts |
| reports/ | Markdown reports and evaluation results |
| experiments/ | Hyperparameter experiment log |
| models/ | Saved machine learning models |
| prompts/ | Support assistant prompts |
| chroma_store/ | Locally generated retrieval index |

## Reproduction Commands

The complete ordered execution commands and expected
results will be documented as each component is verified.
